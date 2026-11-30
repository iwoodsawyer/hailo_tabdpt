function tests = test_tabdpt_onnx_explorers
%TEST_TABDPT_ONNX_EXPLORERS Test CPU letter and airfoil results and browsing.
%   Requires the 128/4/16 classifier and 64/4/8 regressor ONNX models and
%   ONNX Runtime .NET. Tests also cover a single task and invalid CPU device.
tests = functiontests(localfunctions);
end

function setupOnce(testCase)
root = fileparts(mfilename("fullpath"));
testCase.applyFixture(matlab.unittest.fixtures.PathFixture(root));
previous = get(groot,"defaultFigureVisible");
set(groot,"defaultFigureVisible","off");
testCase.addTeardown(@() set(groot,"defaultFigureVisible",previous));
end

function testLetterExplorer(testCase)
[summary,data] = tabdpt_letter_explorer(Tasks=4,Backend="cpu");
fig = gcf;
testCase.addTeardown(@() close(fig));
verifyEqual(testCase,summary.queries,16);
verifySize(testCase,data.probabilities,[4 4 16]);
verifySize(testCase,data.context_features,[4 128 16]);
verifyEqual(testCase,summary.accuracy,mean(data.predictions == data.query_targets,"all"));
selector = findall(fig,"Tag","letter-task-selector");
selector.Value = 2;
selector.Callback(selector,[]);
verifySubstring(testCase,string(fig.Name),"Task 2");
button = findall(fig,"Tag","letter-next-mistake");
button.Callback(button,[]);
verifyTrue(testCase,any(data.predictions(selector.Value,:) ~= data.query_targets(selector.Value,:)));
end

function testAirfoilExplorer(testCase)
[summary,data] = tabdpt_airfoil_explorer(Tasks=4,Backend="cpu");
fig = gcf;
testCase.addTeardown(@() close(fig));
verifyEqual(testCase,summary.queries,16);
verifyEqual(testCase,string(summary.backend),"cpu");
verifySize(testCase,data.predictions,[4 4]);
verifySize(testCase,data.context_targets,[4 64]);
errors = data.predictions-data.query_targets;
verifyEqual(testCase,summary.mae_dB,double(mean(abs(errors),"all")),AbsTol=1e-5);
button = findall(fig,"Tag","airfoil-largest-error");
button.Callback(button,[]);
selector = findall(fig,"Tag","airfoil-task-selector");
verifyEqual(testCase,max(abs(errors(selector.Value,:))),max(abs(errors),[],"all"));
end

function testSingleTaskHeadless(testCase)
% A singleton task must retain the expected query and class dimensions.
[letters,letterData] = tabdpt_letter_explorer(Tasks=1,Backend="cpu",ShowFigure=false);
[airfoil,airfoilData] = tabdpt_airfoil_explorer(Tasks=1,ShowFigure=false,Backend="cpu");
verifyEqual(testCase,letters.queries,4);
verifySize(testCase,letterData.probabilities,[1 4 16]);
verifyEqual(testCase,airfoil.queries,4);
verifySize(testCase,airfoilData.predictions,[1 4]);
end

function testInvalidDevice(testCase)
verifyError(testCase,@() tabdpt_airfoil_explorer( ...
    Backend="cpu",DeviceID="invalid",ShowFigure=false),"tabdpt:DeviceID");
verifyError(testCase,@() tabdpt_letter_explorer( ...
    Backend="cpu",DeviceID="invalid",ShowFigure=false),"tabdpt:DeviceID");
end

function testLetterHostPreprocessing(testCase)
% Expected values are from the independently verified Python host preprocessing.
context = [single(mod((0:127)',7)),repmat(single(3),128,1)];
context(1,1) = 1000;
query = single([0 3; 6 3; 100 3; -100 3]);
[processedContext,processedQuery] = tabdpt_preprocess_features(context,query);
expected = single([-1.0910641; 0.97367734; 5.5276251; -2.9112811]);
verifyEqual(testCase,processedQuery(:,1),expected,AbsTol=single(1e-4));
verifyEqual(testCase,processedContext(1,1),expected(3),AbsTol=single(1e-4));
verifyEqual(testCase,processedContext(:,2),zeros(128,1,"single"));
verifyEqual(testCase,processedQuery(:,2),zeros(4,1,"single"));
context(1,1) = NaN;
verifyError(testCase,@() tabdpt_preprocess_features(context,query),"tabdpt:PreprocessingInput");
end
