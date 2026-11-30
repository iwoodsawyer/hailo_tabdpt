function tests = test_tabdpt_letter_hailo
%TEST_TABDPT_LETTER_HAILO Verify split classifier inference and browsing.
%   Requires a connected Hailo-10H, native MEX, and the 128/4/16 split HEFs.
tests = functiontests(localfunctions);
end

function setupOnce(testCase)
root = fileparts(mfilename("fullpath"));
testCase.applyFixture(matlab.unittest.fixtures.PathFixture(root));
previous = get(groot,"defaultFigureVisible");
set(groot,"defaultFigureVisible","off");
testCase.addTeardown(@() set(groot,"defaultFigureVisible",previous));
end

function testAutoHardwareExplorer(testCase)
[summary,data] = tabdpt_letter_explorer(Tasks=4);
fig = gcf;
testCase.addTeardown(@() close(fig));
verifyEqual(testCase,summary.backend,"hailo");
verifyNotEmpty(testCase,summary.device_id);
verifySize(testCase,data.probabilities,[4 4 16]);
verifyEqual(testCase,data.predictions,int64([10 11 15 0; 10 5 1 3; ...
    8 12 0 9; 6 4 15 14]));
verifyEqual(testCase,summary.accuracy,mean(data.predictions == data.query_targets,"all"));
verifyEqual(testCase,summary.block2_input_saturation.indicators.total_values,4*128*16);
selector = findall(fig,"Tag","letter-task-selector");
selector.Value = 2;
selector.Callback(selector,[]);
verifySubstring(testCase,string(fig.Name),"Hailo-10H");
verifySubstring(testCase,string(fig.Name),"Task 2");
end

function testHardwareSingleTask(testCase)
[summary,data] = tabdpt_letter_explorer(Tasks=1,Backend="hailo",ShowFigure=false);
verifyEqual(testCase,summary.backend,"hailo");
verifySize(testCase,data.probabilities,[1 4 16]);
verifyEqual(testCase,summary.queries,4);
end
