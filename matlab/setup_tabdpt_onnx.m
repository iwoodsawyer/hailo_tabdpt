function setup_tabdpt_onnx(directory, provider)
%SETUP_TABDPT_ONNX Install the Windows x64 ONNX Runtime .NET dependencies.
%   SETUP_TABDPT_ONNX downloads the pinned NuGet packages and extracts their
%   required DLLs to matlab\onnxruntime. Windows x64 and internet access are
%   required; .NET 8 or later is needed when running inference.
%
%   SETUP_TABDPT_ONNX(DIRECTORY) installs the DLLs to DIRECTORY instead.
%   Set TABDPT_ORT_DIR to that directory before calling TABDPT_ONNX. Existing
%   DLLs are left untouched; delete or relocate specific old files before
%   rerunning setup if they need replacement.
%   SETUP_TABDPT_ONNX(DIRECTORY, "gpu") installs the CUDA-enabled ONNX
%   Runtime and CPU provider in a separate directory. CUDA and cuDNN are
%   installed separately and must be available on PATH.
arguments
    directory (1,1) string = fullfile(fileparts(mfilename("fullpath")),"onnxruntime")
    provider (1,1) string {mustBeMember(provider,["cpu","gpu"])} = "cpu"
end
assert(ispc && strcmp(computer("arch"),"win64"),"tabdpt:Platform", ...
    "Automatic ONNX Runtime setup supports Windows x64.");
if provider == "gpu"
    assert(~isfile(fullfile(directory,"onnxruntime.dll")) || ...
        isfile(fullfile(directory,"onnxruntime_providers_cuda.dll")), ...
        "tabdpt:ONNXSetup","Use a separate empty directory for the GPU runtime.");
    packages = {
    "microsoft.ml.onnxruntime.managed","1.31.1","lib/net8.0/Microsoft.ML.OnnxRuntime.dll"
    "system.numerics.tensors","9.0.0","lib/net8.0/System.Numerics.Tensors.dll"
    "microsoft.ml.onnxruntime.gpu.windows","1.31.1","runtimes/win-x64/native/onnxruntime.dll"
    "microsoft.ml.onnxruntime.gpu.windows","1.31.1","runtimes/win-x64/native/onnxruntime_providers_shared.dll"
    "microsoft.ml.onnxruntime.gpu.windows","1.31.1","runtimes/win-x64/native/onnxruntime_providers_cuda.dll"
    };
else
    packages = {
    "microsoft.ml.onnxruntime.managed","1.31.1","lib/net8.0/Microsoft.ML.OnnxRuntime.dll"
    "system.numerics.tensors","9.0.0","lib/net8.0/System.Numerics.Tensors.dll"
    "microsoft.ml.onnxruntime","1.31.1","runtimes/win-x64/native/onnxruntime.dll"
    "microsoft.ml.onnxruntime","1.31.1","runtimes/win-x64/native/onnxruntime_providers_shared.dll"
};
end
if ~isfolder(directory), mkdir(directory); end
temporary = string(tempname);
mkdir(temporary);
cleanup = onCleanup(@() rmdir(temporary,"s"));
for k = 1:size(packages,1)
    [~,name,ext] = fileparts(packages{k,3});
    destination = fullfile(directory,name + ext);
    if isfile(destination), continue; end
    id = packages{k,1}; version = packages{k,2};
    packageDir = fullfile(temporary,id);
    if ~isfolder(packageDir)
        mkdir(packageDir);
        url = "https://api.nuget.org/v3-flatcontainer/" + id + "/" + version + "/" + id + "." + version + ".nupkg";
        archive = fullfile(temporary,id + ".zip");
        websave(archive,url,weboptions(Timeout=180));
        unzip(archive,packageDir);
    end
    parts = cellstr(split(packages{k,3},"/"));
    source = fullfile(packageDir,parts{:});
    assert(isfile(source),"tabdpt:ONNXSetup","Missing runtime file %s",source);
    copyfile(source,destination);
end
fprintf("ONNX Runtime .NET installed in %s\n",directory);
end
