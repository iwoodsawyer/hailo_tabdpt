"""Native TabDPT reference used to validate the finite-input export.

Adapted from TabDPT's Apache-2.0 attention and inference implementation.
The export wrapper keeps context-dependent attention scaling in the graph.
"""

import torch
from torch.nn import functional as F
from tabdpt.model import TabDPTModel, TransformerEncoderLayer
from tabdpt.utils import normalize_data


class ExportEncoderLayer(torch.nn.Module):
    def __init__(self, layer: TransformerEncoderLayer):
        super().__init__()
        self.layer = layer

    def forward(self, x: torch.Tensor, y: torch.Tensor, eval_pos: int) -> torch.Tensor:
        layer = self.layer
        rows = x.transpose(0, 1)
        normalized = layer.attn_norm(rows)
        queries = layer.q_proj(normalized)
        gate = torch.sigmoid(layer.q_gate(queries))
        keys = layer.k_proj(normalized[:, :eval_pos])
        values = layer.v_proj(torch.cat((normalized[:, :eval_pos], y.transpose(0, 1)), dim=-1))
        batch, length, _ = queries.shape
        queries = queries.reshape(batch, length, layer.num_heads, layer.head_dim).transpose(1, 2)
        keys = keys.reshape(batch, eval_pos, layer.num_heads, layer.head_dim).transpose(1, 2)
        values = values.reshape(batch, eval_pos, layer.num_heads, layer.head_dim).transpose(1, 2)
        queries, keys = layer.q_norm(queries), layer.k_norm(keys)
        context_size = torch.scalar_tensor(eval_pos, device=queries.device, dtype=queries.dtype)
        context_size = torch.minimum(context_size, layer.max_len_f)
        scale = (1 + layer.kappa * torch.log(context_size / layer.n0).clamp(min=0)) / (layer.head_dim ** .5)
        weights = torch.softmax((queries @ keys.transpose(-2, -1)) * scale, dim=-1)
        attended = (weights @ values).transpose(1, 2) * gate.unsqueeze(-1)
        attended = layer.out_proj(attended.reshape(batch, length, layer.embed_dim))
        residual = attended + layer.ff(layer.ff_norm(rows + attended))
        return residual.transpose(0, 1)


class TabDPTExport(torch.nn.Module):
    def __init__(self, model: TabDPTModel, is_cls: bool):
        super().__init__()
        self.model = model
        self.is_cls = is_cls
        self.model.transformer_encoder = torch.nn.ModuleList(
            ExportEncoderLayer(layer) for layer in model.transformer_encoder
        )
        edges = torch.linspace(model.regression_bin_min, model.regression_bin_max,
                               model.regression_bin_count + 1)
        self.register_buffer("bin_centres", .5 * (edges[:-1] + edges[1:]))
        self.register_buffer("bin_edges", edges)

    def forward(self, context_x: torch.Tensor, context_y: torch.Tensor,
                target_x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_src = torch.cat((context_x, target_x), dim=1)
        x_src = F.pad(x_src, (0, self.model.num_features - x_src.shape[-1]))
        if self.is_cls:
            return self.model(x_src, context_y, is_cls=True)[..., :self.model.n_out]
        normalized_y, mean_y, std_y = normalize_data(context_y.transpose(0, 1), return_mean_std=True)
        logits = self.model(x_src, normalized_y.transpose(0, 1), is_cls=False)[..., self.model.n_out:]
        probabilities = torch.softmax(logits.float(), dim=-1)
        mean = (probabilities * self.bin_centres).sum(-1)
        borders = self.bin_edges * std_y.reshape(()) + mean_y.reshape(())
        return mean * std_y + mean_y, probabilities, borders
