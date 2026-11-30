"""Modified TabDPT attention for fixed-shape export, preserving trained weights.

Adapted from TabDPT's Apache-2.0 attention implementation.
"""

import torch
from torch.nn import functional as F


class PackedLayer(torch.nn.Module):
    def __init__(self, layer, count, split_value=False):
        super().__init__()
        self.layer = layer
        self.count = count
        self.split_value = split_value
        self.register_buffer(
            "gate_expansion",
            torch.eye(layer.num_heads).repeat_interleave(layer.head_dim, dim=0),
        )

    def forward(self, rows, targets, context_rows=None):
        layer = self.layer
        if context_rows is not None:
            context = layer.attn_norm(context_rows)
            rows = torch.cat((context_rows, rows), dim=1)
        else:
            context = None
        normalized = layer.attn_norm(rows)
        query = layer.q_proj(normalized)
        gate = layer.q_gate(query).sigmoid()
        context = normalized[:, :self.count] if context is None else context
        key = layer.k_proj(context)
        if self.split_value:
            value = F.linear(
                context, layer.v_proj.weight[:, :layer.embed_dim], layer.v_proj.bias
            ) + F.linear(targets, layer.v_proj.weight[:, layer.embed_dim:])
        else:
            value = layer.v_proj(torch.cat((context, targets), dim=-1))
        q = query.reshape(1, -1, layer.num_heads, layer.head_dim).transpose(1, 2)
        k = key.reshape(1, self.count, layer.num_heads, layer.head_dim).transpose(1, 2)
        v = value.reshape(1, self.count, layer.num_heads, layer.head_dim).transpose(1, 2)
        q, k = layer.q_norm(q), layer.k_norm(k)
        beta = 1 + layer.kappa * torch.log(
            torch.minimum(torch.tensor(float(self.count)), layer.max_len_f) / layer.n0
        ).clamp(min=0)
        attended = F.scaled_dot_product_attention(q * beta, k, v)
        attended = attended.transpose(1, 2).reshape(1, -1, layer.embed_dim)
        attended = attended * F.linear(gate, self.gate_expansion)
        attended = layer.out_proj(attended)
        hidden = layer.ff_norm(rows + attended)
        width = layer.ff.up.out_features // 2
        bias = layer.ff.up.bias
        u = F.linear(hidden, layer.ff.up.weight[:width], None if bias is None else bias[:width])
        v = F.linear(hidden, layer.ff.up.weight[width:], None if bias is None else bias[width:])
        return attended + layer.ff.down(F.silu(u) * v)
