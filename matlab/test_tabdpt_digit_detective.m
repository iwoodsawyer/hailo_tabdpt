function tests = test_tabdpt_digit_detective
%TEST_TABDPT_DIGIT_DETECTIVE Verify actual USB inference and MATLAB browsing.
%   Requires the binary HEF, HailoRT MEX, and USB for hardware tests.
%   CPU cases require the ONNX model and ONNX Runtime .NET. Run with
%   runtests("matlab/test_tabdpt_digit_detective.m").
tests = functiontests(localfunctions);
end

function setupOnce(testCase)
root = fileparts(mfilename("fullpath"));
testCase.applyFixture(matlab.unittest.fixtures.PathFixture(root));
end

function testHardwareExplorer(testCase)
[summary, data] = tabdpt_digit_detective(Backend="hailo");
figureHandle = gcf;
testCase.addTeardown(@() close(figureHandle));
verifyEqual(testCase, summary.tasks, 128);
verifySize(testCase, data.probabilities, [128 3 2]);
verifyTrue(testCase, startsWith(summary.device_id, "usb/"));
verifyTrue(testCase, all(isfinite(data.probabilities), "all"));
verifyEqual(testCase, sum(data.probabilities, 3), ones(128, 3, "single"), ...
    AbsTol=single(0.05));
verifyEqual(testCase, summary.hardware_accuracy, ...
    mean(data.predicted_labels == data.query_labels, "all"));
verifyEqual(testCase, numel(findall(figureHandle, "Type", "axes")), 19);
selector = findall(figureHandle, "Tag", "tabdpt-task-selector");
selector.Value = 2;
callback = selector.Callback;
callback(selector, []);
verifyTrue(testCase, contains(string(figureHandle.Name), "Task 2"));
queryAxes = findall(figureHandle, "Tag", "tabdpt-query-1");
% Verify displayed pixels and markers still correspond to the selected task.
imageHandle = findall(queryAxes, "Type", "image");
verifyEqual(testCase, imageHandle.CData, squeeze(data.query_images(2, 1, :, :)));
markers = findall(queryAxes, "Type", "line");
verifyEqual(testCase, markers.XData(:), mod(double(data.pixel_indices(:)), 8) + 1);
verifyEqual(testCase, markers.YData(:), floor(double(data.pixel_indices(:)) / 8) + 1);
mistakeButton = findall(figureHandle, "Tag", "tabdpt-next-mistake");
mistakenTasks = find(any(data.predicted_labels ~= data.query_labels, 2));
if isempty(mistakenTasks)
    verifyEqual(testCase, string(mistakeButton.Enable), "off");
else
    callback = mistakeButton.Callback;
    callback(mistakeButton, []);
    verifyTrue(testCase, ismember(selector.Value, mistakenTasks));
    imageHandle = findall(queryAxes, "Type", "image");
    verifyEqual(testCase, imageHandle.CData, ...
        squeeze(data.query_images(selector.Value, 1, :, :)));
end
end

function testHeadlessSingleTask(testCase)
[summary, data] = tabdpt_digit_detective(Tasks=1, ShowFigure=false, Backend="hailo");
verifyEqual(testCase, summary.query_predictions, 3);
verifySize(testCase, data.probabilities, [1 3 2]);
[~, indices] = max(data.probabilities, [], 3);
verifyEqual(testCase, data.predicted_labels, int64(indices - 1));
end

function testCPUExplorer(testCase)
[summary, data] = tabdpt_digit_detective(Tasks=4, Backend="cpu");
figureHandle = gcf;
testCase.addTeardown(@() close(figureHandle));
verifyEqual(testCase, string(summary.backend), "cpu");
verifyEqual(testCase, summary.accuracy, mean(data.predicted_labels == data.query_labels, "all"));
verifyFalse(testCase, isfield(summary, "hardware_accuracy"));
verifyEqual(testCase, data.probabilities, data.baseline_probabilities, AbsTol=single(1e-5));
selector = findall(figureHandle, "Tag", "tabdpt-task-selector");
selector.Value = 2;
selector.Callback(selector, []);
verifySubstring(testCase, string(figureHandle.Name), "CPU ONNX - Task 2");
end

function testCPUHeadlessSingleTask(testCase)
[summary, data] = tabdpt_digit_detective(Tasks=1, ShowFigure=false, Backend="cpu");
verifyEqual(testCase, string(summary.backend), "cpu");
verifyEqual(testCase, summary.query_predictions, 3);
verifySize(testCase, data.probabilities, [1 3 2]);
end

function testExplicitDeviceMustExist(testCase)
verifyError(testCase,@() tabdpt_digit_detective(Tasks=1, ShowFigure=false, ...
    DeviceID="not-a-device"),"tabdpt:DeviceID");
end
