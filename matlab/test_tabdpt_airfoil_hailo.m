function tests = test_tabdpt_airfoil_hailo
%TEST_TABDPT_AIRFOIL_HAILO Test auto selection, clipping, and airfoil browsing.
%   Requires a connected Hailo-10H, the HailoRT MEX, and the 64/4/8 split
%   airfoil-calibrated HEFs and mapping. The hardware path is experimental.
tests = functiontests(localfunctions);
end

function setupOnce(testCase)
root = fileparts(mfilename("fullpath"));
testCase.applyFixture(matlab.unittest.fixtures.PathFixture(root));
previous = get(groot,"defaultFigureVisible");
set(groot,"defaultFigureVisible","off");
testCase.addTeardown(@() set(groot,"defaultFigureVisible",previous));
end

function testRejectNonzeroPadding(testCase)
data = load(fullfile(fileparts(mfilename("fullpath")),"fixtures","airfoil.mat"));
data.target_x(1,1,1,8) = 1;
verifyError(testCase,@() tabdpt_hailo("airfoil",data,1,"unused"),"tabdpt:AirfoilFeatures");
end

function testAutoHardwareExplorer(testCase)
[summary,data] = tabdpt_airfoil_explorer(Tasks=4);
fig = gcf;
testCase.addTeardown(@() close(fig));
verifyEqual(testCase,string(summary.backend),"hailo");
verifyNotEmpty(testCase,summary.device_id);
verifyEqual(testCase,summary.queries,16);
verifySize(testCase,data.predictions,[4 4]);
verifyEqual(testCase,summary.mae_dB,double(mean(abs(data.predictions-data.query_targets),"all")),AbsTol=1e-5);
verifyEqual(testCase,summary.block1_input_saturation.context_x.clipped_values,0);
verifyEqual(testCase,summary.block1_input_saturation.context_y.total_values,256);
verifyLessThan(testCase,summary.mae_dB,5);
button = findall(fig,"Tag","airfoil-largest-error");
button.Callback(button,[]);
selector = findall(fig,"Tag","airfoil-task-selector");
verifySubstring(testCase,string(fig.Name),"Hailo-10H");
verifyEqual(testCase,max(abs(data.predictions(selector.Value,:)-data.query_targets(selector.Value,:))), ...
    max(abs(data.predictions-data.query_targets),[],"all"));
end
