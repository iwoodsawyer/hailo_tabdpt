function [output, saturation] = tabdpt_hailo(kind, data, count, deviceID)
%TABDPT_HAILO Run the verified Hailo-10H model using native HailoRT.
%   [OUTPUT, SATURATION] = TABDPT_HAILO(KIND, DATA, COUNT, DEVICEID) runs
%   COUNT saved fixture tasks on the explicitly selected device. KIND is
%   "digits", "energy", "airfoil", or "letters"; DATA supplies the fixture tensors and
%   any model-specific scaling metadata. OUTPUT contains probabilities for
%   classifiers or predictions in the original target units for regressors.
%
%   SATURATION.block1 and, for split models, SATURATION.block2 are matrices
%   with one column per input stream: row 1 is the estimated clipped-value
%   count and row 2 is the total count. Split HEFs exchange FLOAT32 host
%   buffers, allowing HailoRT to apply each block's own quantization.
%   The airfoil HEF is calibrated for its five-feature, zero-padded domain;
%   matching mappings and HEF hashes are checked.
root = fileparts(fileparts(mfilename("fullpath")));
inputs = {'attention_probe/input_layer1','attention_probe/input_layer2','attention_probe/input_layer3'};
values = {flatten(data.context_x,count),flatten(data.context_y,count),flatten(data.target_x,count)};
if kind == "digits"
    path = fullfile(root,"models","classifier","16_3_5","hailo10h", ...
        "tabdpt_v1_3_classifier_c2_r16_q3_f5.hef");
    outputs = {'attention_probe/slice37','attention_probe/ew_mult_softmax33'};
    [result, stats] = hailo_tabdpt_mex(char(path),char(deviceID),inputs,values,outputs);
    output = permute(reshape(result{2},2,3,count),[3 2 1]);
    saturation = struct("block1",stats);
    if any(stats(1,:) > 0)
        warning("tabdpt:HailoClipping", ...
            "Hailo input quantization clipped values; inspect summary.input_saturation.");
    end
    return
end
if kind == "energy"
    directory = fullfile(root,"models","regressor","16_3_5","hailo10h");
    prefix = "tabdpt_v1_3_regressor_r16_q3_f5";
    firstOutputs = {'attention_probe/ew_add68','attention_probe/ew_mult1', ...
        'attention_probe/avgpool1','attention_probe/mul_and_add2'};
    secondInputs = {'attention_probe/input_layer1','attention_probe/input_layer2', ...
        'attention_probe/input_layer3','attention_probe/input_layer4'};
    secondOutputs = {'attention_probe/ew_add66','attention_probe/ew_mult_softmax17', ...
        'attention_probe/ew_add1'};
    % Map training-set feature bounds and target statistics into the HEF domain.
    values{1} = scaleFeatures(values{1},data.feature_min,data.feature_scale,5);
    values{3} = scaleFeatures(values{3},data.feature_min,data.feature_scale,5);
    values{2} = single((double(values{2}) - data.target_mean) * (6 / data.target_std) + 125);
elseif kind == "letters"
    directory = fullfile(root,"models","classifier","128_4_16","hailo10h");
    prefix = "tabdpt_v1_3_classifier_c16_r128_q4_f16";
    mapping = jsondecode(fileread(fullfile(directory,prefix + "_mapping.json")));
    assert(islogical(mapping.host_preprocessing) && mapping.host_preprocessing, ...
        "tabdpt:Mapping","Letter HEF requires host preprocessing.");
    assert(numel(mapping.blocks) == 2,"tabdpt:Mapping","Expected two HEF blocks.");
    first = mapping.blocks(1); second = mapping.blocks(2);
    checkShapes(first.inputs,["context_x","context_y","target_x"], ...
        {[1 128 16],[1 128 1],[1 4 16]});
    checkShapes(first.outputs,["rows","indicators"],{[1 196 512],[1 128 16]});
    checkShapes(second.inputs,["rows","indicators"],{[1 196 512],[1 128 16]});
    checkShapes(second.outputs,["logits","probabilities"],{[1 4 16],[1 4 16]});
    assert(isequal(mappingNames(first.inputs,["context_x","context_y","target_x"]),inputs), ...
        "tabdpt:Mapping","Unexpected block 1 input mapping.");
    firstOutputs = mappingNames(first.outputs,["rows","indicators"]);
    secondInputs = mappingNames(second.inputs,["rows","indicators"]);
    secondOutputs = mappingNames(second.outputs,["logits","probabilities"]);
    for task = 1:count
        context = reshape(data.context_x(task,1,:,:),128,16);
        target = reshape(data.target_x(task,1,:,:),4,16);
        [context,target] = tabdpt_preprocess_features(context,target);
        values{1}(:,task) = reshape(context.',[],1);
        values{3}(:,task) = reshape(target.',[],1);
    end
elseif kind == "airfoil"
    directory = fullfile(root,"models","regressor","64_4_8","hailo10h");
    prefix = "tabdpt_v1_3_regressor_r64_q4_f8_airfoil";
    mapping = jsondecode(fileread(fullfile(directory,prefix + "_mapping.json")));
    assert(strcmp(mapping.model_kind,"regressor") && mapping.host_preprocessing, ...
        "tabdpt:Mapping","Unexpected regressor mapping.");
    assert(numel(mapping.blocks) == 2,"tabdpt:Mapping","Expected two HEF blocks.");
    first = mapping.blocks(1); second = mapping.blocks(2);
    checkShapes(first.inputs,["context_x","context_y","target_x"], ...
        {[1 64 8],[1 64 1],[1 4 8]});
    checkShapes(first.outputs,["rows","normalized_y","mean_y","std_y"], ...
        {[1 132 512],[1 64 1],[1 1 1],[1 1 1]});
    checkShapes(second.inputs,["rows","normalized_y","mean_y","std_y"], ...
        {[1 132 512],[1 64 1],[1 1 1],[1 1 1]});
    checkShapes(second.outputs,["predictions","probabilities","borders"], ...
        {[1 4 1],[1 4 2048],[1 1 2049]});
    assert(isequal(mappingNames(first.inputs,["context_x","context_y","target_x"]),inputs), ...
        "tabdpt:Mapping","Unexpected block 1 input mapping.");
    firstOutputs = mappingNames(first.outputs,["rows","normalized_y","mean_y","std_y"]);
    secondInputs = mappingNames(second.inputs,["rows","normalized_y","mean_y","std_y"]);
    secondOutputs = mappingNames(second.outputs,["predictions","probabilities","borders"]);
    for task = 1:count
        context = reshape(data.context_x(task,1,:,:),64,8);
        target = reshape(data.target_x(task,1,:,:),4,8);
        assert(all(context(:,6:8) == 0,"all") && all(target(:,6:8) == 0,"all"), ...
            "tabdpt:AirfoilFeatures","Airfoil HEFs require three zero-padded feature columns.");
        [context,target] = tabdpt_preprocess_features(context,target);
        values{1}(:,task) = reshape(context.',[],1);
        values{3}(:,task) = reshape(target.',[],1);
    end
else
    error("tabdpt:Example","Unsupported Hailo example %s",kind);
end
path1 = fullfile(directory,prefix + "_block_1.hef");
path2 = fullfile(directory,prefix + "_block_2.hef");
assert(isfile(path1) && isfile(path2),"tabdpt:ModelMissing","Split HEF pair is missing.");
if kind == "airfoil" || kind == "letters"
    assert(strcmp(sha256(path1),first.hef_sha256) && strcmp(sha256(path2),second.hef_sha256), ...
        "tabdpt:Mapping","HEF checksum does not match the saved stream mapping.");
end
% Forward dequantized FLOAT32 state, not raw bytes with block 1's scale.
[state, stats1] = hailo_tabdpt_mex(char(path1),char(deviceID),inputs,values,firstOutputs);
[result, stats2] = hailo_tabdpt_mex(char(path2),char(deviceID),secondInputs,state,secondOutputs);
assert(all(cellfun(@(value) all(isfinite(value),"all"),result)), ...
    "tabdpt:Output","Nonfinite Hailo output.");
queries = size(data.target_x,3);
if kind == "letters"
    output = permute(reshape(result{2},16,queries,count),[3 2 1]);
else
    output = reshape(result{1},queries,count).';
    if kind == "energy"
        output = single((double(output)-125) * (data.target_std/6) + data.target_mean);
    end
end
saturation = struct("block1",stats1,"block2",stats2);
if any(stats1(1,:) > 0) || any(stats2(1,:) > 0)
    warning("tabdpt:HailoClipping", ...
        "Hailo input quantization clipped values; inspect summary.input_saturation.");
end
end

function result = flatten(value,count)
% Each column is one task in row-major stream order.
value = value(1:count,:,:,:);
result = reshape(permute(value,[4 3 2 1]),[],count);
result = single(result);
end

function result = scaleFeatures(value, minimum, scale, features)
% Apply the reversible training-derived feature mapping per row.
result = reshape(value,features,[]);
result = single((double(result)-minimum(:))./scale(:)-0.5);
result = reshape(result,size(value));
end

function names = mappingNames(mapping, aliases)
% Keep semantic stream order independent of the JSON field order.
names = cell(1,numel(aliases));
for i = 1:numel(aliases)
    names{i} = mapping.(aliases(i)).name;
end
end

function checkShapes(mapping, aliases, shapes)
for i = 1:numel(aliases)
    assert(isequal(mapping.(aliases(i)).shape(:).',shapes{i}), ...
        "tabdpt:Mapping","Unexpected mapped shape for %s.",aliases(i));
end
end

function result = sha256(path)
% Read large HEFs incrementally rather than loading them entirely into memory.
digest = java.security.MessageDigest.getInstance("SHA-256");
file = fopen(path,"rb");
assert(file >= 0,"tabdpt:ModelMissing","Cannot open %s",path);
cleanup = onCleanup(@() fclose(file));
while true
    bytes = fread(file,1024*1024,"*uint8");
    if isempty(bytes), break; end
    digest.update(typecast(bytes,"int8"));
end
result = lower(reshape(dec2hex(typecast(digest.digest(),"uint8"),2).',1,[]));
end
