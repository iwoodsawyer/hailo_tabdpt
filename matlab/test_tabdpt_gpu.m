function tests = test_tabdpt_gpu
%TEST_TABDPT_GPU Verify CUDA ONNX inference against the saved CPU baselines.
%   Requires the CUDA-enabled ONNX Runtime, CUDA dependencies, a compatible
%   NVIDIA GPU, and all three ONNX model archives.
tests = functiontests(localfunctions);
end

function setupOnce(testCase)
root = fileparts(mfilename("fullpath"));
testCase.applyFixture(matlab.unittest.fixtures.PathFixture(root));
previous = get(groot,"defaultFigureVisible");
set(groot,"defaultFigureVisible","off");
testCase.addTeardown(@() set(groot,"defaultFigureVisible",previous));
end

function testGpuExplorers(testCase)
[digits,digitData] = tabdpt_digit_detective(Tasks=2,Backend="gpu",ShowFigure=false);
[energy,energyData] = tabdpt_energy_explorer(Tasks=2,Backend="gpu",ShowFigure=false);
[airfoil,airfoilData] = tabdpt_airfoil_explorer(Tasks=2,Backend="gpu",ShowFigure=false);
[letters,letterData] = tabdpt_letter_explorer(Tasks=2,Backend="gpu");
fig = gcf;
testCase.addTeardown(@() close(fig));
verifyEqual(testCase,[digits.backend,energy.backend,airfoil.backend,letters.backend], ...
    ["gpu","gpu","gpu","gpu"]);
verifyEqual(testCase,digitData.probabilities,digitData.baseline_probabilities,AbsTol=single(1e-4));
verifyEqual(testCase,energyData.predictions,energyData.baseline_predictions,AbsTol=single(1e-3));
verifyEqual(testCase,airfoilData.predictions,airfoilData.baseline_predictions,AbsTol=single(1e-3));
verifyEqual(testCase,letterData.probabilities,letterData.baseline,AbsTol=single(1e-4));
verifySubstring(testCase,string(fig.Name),"GPU ONNX");
end

function testAutoOnnxPrefersGpu(testCase)
root = fileparts(fileparts(mfilename("fullpath")));
data = load(fullfile(root,"matlab","fixtures","digits.mat"));
model = fullfile(root,"models","classifier","16_3_5","onnx", ...
    "tabdpt_v1_3_classifier_c2_r16_q3_f5.onnx");
[~,backend] = tabdpt_onnx(model,data,1,"probabilities",2,"auto");
verifyEqual(testCase,backend,"gpu");
end
