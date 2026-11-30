function build_tabdpt_mex(hailortRoot)
%BUILD_TABDPT_MEX Build the Windows HailoRT interface.
%   BUILD_TABDPT_MEX compiles hailo_tabdpt_mex into the matlab directory
%   using the HailoRT SDK under Program Files. It requires 64-bit Windows
%   MATLAB and a selected Microsoft C++ compiler (run mex -setup C++).
%
%   BUILD_TABDPT_MEX(HAILORTROOT) uses the specified SDK installation
%   directory, which must contain include, lib, and bin subdirectories.
%   Ensure the runtime bin directory is on PATH in later MATLAB sessions.
arguments
    hailortRoot (1,1) string = fullfile(getenv("ProgramFiles"),"HailoRT")
end
assert(ispc && strcmp(computer("arch"),"win64"),"tabdpt:Platform", ...
    "Hailo MEX requires 64-bit Windows MATLAB.");
header = fullfile(hailortRoot,"include","hailo","hailort.hpp");
library = fullfile(hailortRoot,"lib","libhailort.lib");
assert(isfile(header) && isfile(library),"tabdpt:HailoSDKMissing","HailoRT SDK not found: %s",hailortRoot);
compiler = mex.getCompilerConfigurations("C++","Selected");
assert(~isempty(compiler) && contains(compiler.Name,"Microsoft"),"tabdpt:Compiler", ...
    "Select Microsoft Visual C++ using mex -setup C++.");
root = fileparts(mfilename("fullpath"));
% Make the runtime DLL visible in this session before loading the MEX.
setenv("PATH",fullfile(hailortRoot,"bin") + pathsep + string(getenv("PATH")));
clear hailo_tabdpt_mex
mex("-R2018a","COMPFLAGS=$COMPFLAGS /std:c++17", ...
    "-I" + fullfile(hailortRoot,"include"),library, ...
    fullfile(root,"native","hailo_tabdpt_mex.cpp"), ...
    "-outdir",root,"-output","hailo_tabdpt_mex");
end
