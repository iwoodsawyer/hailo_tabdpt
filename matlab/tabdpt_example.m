function [summary, data] = tabdpt_example(kind, count, backend, deviceID)
%TABDPT_EXAMPLE Load saved tasks and execute their native inference backend.
%   [SUMMARY, DATA] = TABDPT_EXAMPLE(KIND, COUNT, BACKEND, DEVICEID) is the
%   shared implementation for the four explorers. KIND is "digits",
%   "energy", "airfoil", or "letters"; COUNT selects the first 1..128
%   saved tasks. BACKEND is "cpu", "gpu", "hailo", or "auto", and DEVICEID
%   is an optional scanned Hailo-10H ID (empty for ONNX backends).
%
%   SUMMARY includes the selected backend, query-occurrence metrics, and
%   Hailo input saturation counts when applicable. DATA contains the selected
%   fixture rows, predictions, and saved CPU baseline. Query rows can recur
%   across tasks, so the aggregate metrics are not independent-sample scores.
%   Auto selection prefers Hailo, then CUDA ONNX, then CPU ONNX.
%   See TABDPT_ONNX and TABDPT_HAILO.
root = fileparts(fileparts(mfilename("fullpath")));
data = load(fullfile(root,"matlab","fixtures",kind + ".mat"));
fields = fieldnames(data);
% Fixture arrays with 128 rows are task-indexed; leave metadata unchanged.
for k = 1:numel(fields)
    if size(data.(fields{k}),1) == 128
        data.(fields{k}) = data.(fields{k})(1:count,:,:,:);
    end
end
assert(~any(backend == ["cpu","gpu"]) || deviceID == "","tabdpt:DeviceID", ...
    "DeviceID cannot be used with ONNX backends.");
assert(deviceID == "" || ~isempty(regexp(deviceID,"^[a-zA-Z0-9._:/-]+$","once")), ...
    "tabdpt:DeviceID","DeviceID must be a scanned Hailo-10H device ID.");
reason = "";
if backend == "auto" || backend == "hailo"
    hasMex = exist("hailo_tabdpt_mex","file") == 3;
    if ~hasMex
        assert(backend ~= "hailo" && deviceID == "","tabdpt:NativeRuntimeMissing", ...
            "Build the Hailo MEX with build_tabdpt_mex before scanning devices.");
        reason = "Hailo MEX not installed";
    else
        devices = string(hailo_tabdpt_mex('scan'));
        if deviceID ~= ""
            assert(any(devices == deviceID),"tabdpt:DeviceID","Requested device was not found.");
        elseif numel(devices) > 1
            error("tabdpt:DeviceID","Multiple Hailo-10H devices found; specify DeviceID.");
        elseif numel(devices) == 1
            deviceID = devices(1);
        end
        if deviceID == ""
            assert(backend ~= "hailo","tabdpt:DeviceMissing","No Hailo-10H device detected.");
            reason = "No Hailo-10H device detected";
        else
            reason = "Hailo-10H detected";
        end
    end
end
started = tic;
classification = kind == "digits" || kind == "letters";
if deviceID ~= ""
    if kind == "airfoil"
        warning("tabdpt:ExperimentalCalibration", ...
            "The 64/4/8 HEF is energy-calibrated; airfoil inference is experimental.");
    end
    [result,saturation] = tabdpt_hailo(kind,data,count,deviceID);
    backend = "hailo";
else
    switch kind
        case "digits"
            model = "classifier\16_3_5\onnx\tabdpt_v1_3_classifier_c2_r16_q3_f5.onnx";
            outputName = "probabilities"; width = 2;
        case "energy"
            model = "regressor\16_3_5\onnx\tabdpt_v1_3_regressor_r16_q3_f5.onnx";
            outputName = "predictions"; width = 1;
        case "airfoil"
            model = "regressor\64_4_8\onnx\tabdpt_v1_3_regressor_r64_q4_f8.onnx";
            outputName = "predictions"; width = 1;
        case "letters"
            model = "classifier\128_4_16\onnx\tabdpt_v1_3_classifier_c16_r128_q4_f16.onnx";
            outputName = "probabilities"; width = 16;
        otherwise
            error("tabdpt:Example","Unknown example %s",kind);
    end
    [result,selectedBackend,onnxReason] = tabdpt_onnx( ...
        fullfile(root,"models",model),data,count,outputName,width,backend);
    if reason == "", reason = onnxReason; else, reason = reason + "; " + onnxReason; end
    % A saved baseline detects an incompatible model or incorrectly ordered input.
    assert(all(abs(double(result)-double(data.baseline)) <= 1e-3 + 1e-4*abs(double(data.baseline)),"all"), ...
        "tabdpt:BaselineMismatch","CPU output differs from the saved model baseline.");
    saturation = struct();
    backend = selectedBackend;
end
elapsed = toc(started);
queries = size(data.target_x,3);
summary = struct("backend",backend,"backend_reason",reason,"device_id",deviceID, ...
    "tasks",count,"queries",count*queries,"elapsed_seconds",elapsed, ...
    "input_saturation",saturation);
if backend == "hailo"
    summary.block1_input_saturation = saturationReport(saturation.block1, ...
        ["context_x","context_y","target_x"]);
end
if classification
    tolerance = 1e-3;
    % Quantized hardware probabilities need not sum to exactly one.
    if backend == "hailo"
        if kind == "letters", tolerance = 0.05; else, tolerance = 0.02; end
    end
    assert(all(isfinite(result),"all") && all(result >= 0 & result <= 1,"all") && ...
        all(abs(sum(result,3)-1) < tolerance,"all"),"tabdpt:Output","Invalid probabilities.");
    [~,predicted] = max(result,[],3);
    [~,baseline] = max(data.baseline,[],3);
    % Model class IDs are zero-based, unlike MATLAB indices.
    data.probabilities = result;
    data.predictions = int64(predicted-1);
    data.query_targets = data.target_y;
    summary.accuracy = mean(data.predictions == data.target_y,"all");
    summary.onnx_accuracy = mean(baseline-1 == data.target_y,"all");
    if kind == "digits"
        data.predicted_labels = data.predictions;
        data.baseline_labels = int64(baseline-1);
        data.baseline_probabilities = data.baseline;
        summary.query_predictions = summary.queries;
        summary.wall_seconds = elapsed;
        if backend == "hailo", summary.hardware_accuracy = summary.accuracy; end
    else
        data.context_features = data.display_context;
        data.query_features = data.display_query;
        data.context_targets = reshape(data.context_y,count,128);
        if backend == "hailo"
            summary.hardware_accuracy = summary.accuracy;
            summary.block2_input_saturation = saturationReport(saturation.block2, ...
                ["rows","indicators"]);
        end
    end
else
    data.predictions = reshape(result,count,queries);
    data.baseline_predictions = data.baseline;
    data.context_targets = reshape(data.context_y,count,[]);
    data.query_targets = data.target_y;
    if kind == "energy"
        data.context_features = reshape(data.context_x,count,16,5);
        data.query_features = reshape(data.target_x,count,3,5);
    else
        data.context_features = data.display_context(:,:,1:5);
        data.query_features = data.display_query(:,:,1:5);
    end
    scores = metrics(data.predictions,data.query_targets);
    summary.mae = scores.mae; summary.rmse = scores.rmse; summary.r2 = scores.r2;
    summary.mae_dB = scores.mae; summary.rmse_dB = scores.rmse;
    summary.cpu_baseline = metrics(data.baseline,data.query_targets);
    if backend == "hailo"
        summary.block2_input_saturation = saturationReport(saturation.block2, ...
            ["rows","normalized_y","mean_y","std_y"]);
    end
end
end

function report = saturationReport(values,names)
% Convert the MEX's [clipped; total] columns into named stream statistics.
report = struct();
for k = 1:numel(names)
    report.(names(k)) = struct("clipped_values",values(1,k),"total_values",values(2,k));
end
end

function score = metrics(predictions,targets)
% Score all query occurrences, including rows repeated across tasks.
errorValues = double(predictions) - double(targets);
denominator = sum((double(targets(:))-mean(double(targets(:)))).^2);
score = struct("mae",mean(abs(errorValues),"all"), ...
    "rmse",sqrt(mean(errorValues.^2,"all")), ...
    "r2",1-sum(errorValues.^2,"all")/denominator);
end
