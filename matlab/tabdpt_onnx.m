function [output, actualBackend, reason] = tabdpt_onnx(modelPath, data, count, outputName, outputWidth, backend)
%TABDPT_ONNX Run fixed-shape ONNX tasks using ONNX Runtime for .NET.
%   OUTPUT = TABDPT_ONNX(MODELPATH, DATA, COUNT, OUTPUTNAME, OUTPUTWIDTH)
%   runs the first COUNT fixture tasks, one at a time. DATA contains
%   context_x, context_y, and target_x with the task dimension first.
%   OUTPUTNAME selects the ONNX output, and OUTPUTWIDTH is its last dimension.
%   OUTPUT is single precision, shaped [COUNT, queries, OUTPUTWIDTH].
%   BACKEND may be "cpu", "gpu", or "auto" (default "cpu"). GPU uses the
%   CUDA execution provider; auto uses it when available, else CPU.
%   ACTUALBACKEND and REASON report the selected provider.
%
%   ONNX Runtime .NET must be installed with SETUP_TABDPT_ONNX or placed in
%   the directory named by TABDPT_ORT_DIR. ONNX external-data files must
%   remain beside the model. The first call loads .NET Core assemblies.
arguments
    modelPath (1,1) string
    data (1,1) struct
    count (1,1) double {mustBeInteger,mustBePositive}
    outputName (1,1) string
    outputWidth (1,1) double {mustBeInteger,mustBePositive}
    backend (1,1) string {mustBeMember(backend,["cpu","gpu","auto"])} = "cpu"
end
assert(isfile(modelPath), "tabdpt:ModelMissing", "ONNX model not found: %s", modelPath);
loadRuntime();
options = Microsoft.ML.OnnxRuntime.SessionOptions();
actualBackend = "cpu";
reason = "CPU ONNX explicitly requested";
if backend ~= "cpu"
    providers = string(Microsoft.ML.OnnxRuntime.OrtEnv.Instance().GetAvailableProviders());
    if any(providers == "CUDAExecutionProvider")
        try
            cudaOptions = Microsoft.ML.OnnxRuntime.OrtCUDAProviderOptions();
            cudaCleanup = onCleanup(@() cudaOptions.Dispose());
            settings = NET.createGeneric("System.Collections.Generic.Dictionary", ...
                {"System.String","System.String"});
            settings.Add("use_tf32","0");
            cudaOptions.UpdateOptions(settings);
            options.AppendExecutionProvider_CUDA(cudaOptions);
            clear cudaCleanup
            actualBackend = "gpu";
            reason = "CUDA GPU provider initialized";
        catch exception
            options.Dispose();
            if backend == "gpu"
                rethrow(exception);
            end
            warning("tabdpt:GPUUnavailable","CUDA GPU unavailable: %s",exception.message);
            options = Microsoft.ML.OnnxRuntime.SessionOptions();
            reason = "CUDA GPU initialization failed";
        end
    elseif backend == "gpu"
        options.Dispose();
        error("tabdpt:GPUUnavailable", ...
            "CUDA provider is not installed; install the GPU ONNX Runtime.");
    else
        reason = "CUDA GPU provider not installed";
    end
end
options.IntraOpNumThreads = int32(2);
options.LogSeverityLevel = Microsoft.ML.OnnxRuntime.OrtLoggingLevel.ORT_LOGGING_LEVEL_ERROR;
if actualBackend == "gpu"
    profileDirectory = string(tempname);
    mkdir(profileDirectory);
    profileDirectoryCleanup = onCleanup(@() rmdir(profileDirectory,"s"));
    options.ProfileOutputPathPrefix = char(fullfile(profileDirectory,"profile"));
    options.EnableProfiling = true;
end
optionsCleanup = onCleanup(@() options.Dispose());
try
    session = Microsoft.ML.OnnxRuntime.InferenceSession(char(modelPath), options);
catch exception
    if backend ~= "auto" || actualBackend ~= "gpu"
        rethrow(exception);
    end
    warning("tabdpt:GPUUnavailable","CUDA session initialization failed: %s",exception.message);
    clear optionsCleanup
    options = Microsoft.ML.OnnxRuntime.SessionOptions();
    options.IntraOpNumThreads = int32(2);
    options.LogSeverityLevel = Microsoft.ML.OnnxRuntime.OrtLoggingLevel.ORT_LOGGING_LEVEL_ERROR;
    optionsCleanup = onCleanup(@() options.Dispose());
    session = Microsoft.ML.OnnxRuntime.InferenceSession(char(modelPath), options);
    actualBackend = "cpu";
    reason = "CUDA session initialization failed";
end
sessionCleanup = onCleanup(@() session.Dispose());
runOptions = Microsoft.ML.OnnxRuntime.RunOptions();
runCleanup = onCleanup(@() runOptions.Dispose());
references = size(data.context_x,3);
features = size(data.context_x,4);
queries = size(data.target_x,3);
output = zeros(count,queries,outputWidth,"single");
for task = 1:count
    context = reshape(data.context_x(task,1,:,:),references,features);
    labels = reshape(data.context_y(task,1,:),1,references);
    query = reshape(data.target_x(task,1,:,:),queries,features);
    % ONNX tensors use row-major layout; transpose each MATLAB feature matrix.
    values = {reshape(context.',1,[]),labels,reshape(query.',1,[])};
    shapes = {[1 references features],[1 references 1],[1 queries features]};
    names = NET.createArray("System.String",3);
    names(1) = "context_x"; names(2) = "context_y"; names(3) = "target_x";
    tensors = NET.createArray("Microsoft.ML.OnnxRuntime.OrtValue",3);
    % Keep each OrtValue alive for Run and dispose it even if inference fails.
    cleanup = cell(1,4);
    for k = 1:3
        value = tensor(single(values{k}),shapes{k});
        cleanup{k} = onCleanup(@() value.Dispose());
        tensors(k) = value;
    end
    buffer = NET.createArray("System.Single",queries * outputWidth);
    value = tensor(buffer,[1 queries outputWidth]);
    cleanup{4} = onCleanup(@() value.Dispose());
    outputs = NET.createArray("Microsoft.ML.OnnxRuntime.OrtValue",1);
    outputs(1) = value;
    outNames = NET.createArray("System.String",1);
    outNames(1) = outputName;
    session.Run(runOptions,names,tensors,outNames,outputs);
    output(task,:,:) = reshape(single(buffer),outputWidth,queries).';
    clear cleanup
    if task == 1 && actualBackend == "gpu"
        profilePath = string(session.EndProfiling());
        profileCleanup = onCleanup(@() delete(profilePath));
        profile = fileread(profilePath);
        hasGpuNodes = ~isempty(regexp(profile, ...
            '"provider"\s*:\s*"CUDAExecutionProvider"',"once"));
        clear profileCleanup
        if ~hasGpuNodes
            if backend == "gpu"
                error("tabdpt:GPUUnavailable","No model operations ran on CUDA.");
            end
            warning("tabdpt:GPUUnavailable","No model operations ran on CUDA; using CPU.");
            actualBackend = "cpu";
            reason = "CUDA assigned no model operations";
        end
    end
end
assert(all(isfinite(output),"all"),"tabdpt:ONNXOutput","Nonfinite ONNX output.");
end

function value = tensor(data, shape)
if ~isa(data,"System.Array")
    data = NET.convertArray(data,"System.Single");
end
value = NET.invokeGenericMethod("Microsoft.ML.OnnxRuntime.OrtValue", ...
    "CreateTensorValueFromMemory",{"System.Single"},data, ...
    NET.convertArray(int64(shape),"System.Int64"));
end

function loadRuntime()
% Load assemblies only once per MATLAB session; native DLLs resolve via PATH.
persistent loaded
if ~isempty(loaded)
    return
end
directory = string(getenv("TABDPT_ORT_DIR"));
if directory == ""
    root = fileparts(mfilename("fullpath"));
    gpuDirectory = fullfile(root,"onnxruntime-cuda");
    if isfolder(gpuDirectory)
        directory = gpuDirectory;
    else
        directory = fullfile(root,"onnxruntime");
    end
end
files = ["Microsoft.ML.OnnxRuntime.dll","System.Numerics.Tensors.dll","onnxruntime.dll"];
assert(all(isfile(fullfile(directory,files))),"tabdpt:ONNXRuntimeMissing", ...
    "ONNX Runtime .NET files missing in %s. Run setup_tabdpt_onnx.",directory);
environment = dotnetenv();
if isempty(environment) || environment.Runtime ~= "core"
    assert(isempty(environment) || environment.Status ~= "loaded","tabdpt:DotNet", ...
        "Restart MATLAB before loading the .NET Core runtime.");
    dotnetenv("core");
end
setenv("PATH",directory + pathsep + string(getenv("PATH")));
NET.addAssembly(char(fullfile(directory,"System.Numerics.Tensors.dll")));
NET.addAssembly(char(fullfile(directory,"Microsoft.ML.OnnxRuntime.dll")));
loaded = true;
end
