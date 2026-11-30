function tests = test_tabdpt_energy_explorer
%TEST_TABDPT_ENERGY_EXPLORER Test CPU and hardware energy predictions.
%   CPU cases require the ONNX model and ONNX Runtime .NET; hardware cases
%   require the split HEFs, HailoRT MEX, and a connected Hailo-10H. The
%   hardware test also checks the plot callbacks and input saturation.
tests = functiontests(localfunctions);
end

function setupOnce(testCase)
root = fileparts(mfilename("fullpath"));
testCase.applyFixture(matlab.unittest.fixtures.PathFixture(root));
previous = get(groot,"defaultFigureVisible");
set(groot,"defaultFigureVisible","off");
testCase.addTeardown(@() set(groot,"defaultFigureVisible",previous));
end

function testCPUHeldOutQuality(testCase)
[summary,data] = tabdpt_energy_explorer(Backend="cpu",ShowFigure=false);
verifyEqual(testCase,string(summary.backend),"cpu");
verifyGreaterThan(testCase,summary.r2,.8);
verifyEqual(testCase,data.predictions,data.baseline_predictions,AbsTol=single(.001));
verifySize(testCase,data.query_features,[128 3 5]);
end

function testHardwareQualityAndExplorer(testCase)
[summary,data] = tabdpt_energy_explorer(Backend="hailo");
fig = gcf;
testCase.addTeardown(@() close(fig));
verifyEqual(testCase,string(summary.backend),"hailo");
verifyGreaterThan(testCase,summary.r2,.7);
verifyEqual(testCase,summary.queries,384);
% Ensure the plotted points are the actual backend outputs, not the baseline.
scatterHandle = findall(fig,"Tag","energy-predicted-scatter");
verifyEqual(testCase,double(scatterHandle.XData(:)),double(data.query_targets(:)));
verifyEqual(testCase,double(scatterHandle.YData(:)),double(data.predictions(:)));
selector = findall(fig,"Tag","energy-task-selector");
selector.Value = 2;
selector.Callback(selector,[]);
verifySubstring(testCase,string(fig.Name),"Task 2");
button = findall(fig,"Tag","energy-largest-error");
button.Callback(button,[]);
verifyEqual(testCase,max(abs(data.predictions(selector.Value,:)-data.query_targets(selector.Value,:))), ...
    max(abs(data.predictions-data.query_targets),[],"all"));
verifyEqual(testCase,summary.block1_input_saturation.context_x.clipped_values,0);
verifyEqual(testCase,summary.block1_input_saturation.target_x.clipped_values,0);
end
