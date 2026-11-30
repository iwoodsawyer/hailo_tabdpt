function [summary, data] = tabdpt_digit_detective(options)
%TABDPT_DIGIT_DETECTIVE Explore few-shot handwritten-digit classification.
%   [SUMMARY, DATA] = TABDPT_DIGIT_DETECTIVE runs the compiled TabDPT binary
%   classifier on Hailo-10H when available, otherwise on CPU ONNX.
%   Browse tasks to see 16 labeled context digits and three unlabeled query
%   inputs, with backend predictions and saved full-precision comparisons.
%
%   Red squares mark the only five pixels supplied to the model. Full 8-by-8
%   images are for display, not CNN inference. Weights are never retrained.
%   The "Next mistake" button navigates misclassified query tasks.
%
%   Options:
%     Tasks            - Number of saved held-out tasks, 1..128 (default 128).
%     Backend          - "auto" (default), "hailo", "gpu", or "cpu".
%     DeviceID         - Optional scanned ID; multiple Hailo-10H devices require it.
%     ShowFigure       - false returns results without plotting.
%
%   Auto prefers Hailo, then CUDA GPU ONNX, then CPU ONNX. See the repository
%   README for native runtime setup.
%
%   SUMMARY identifies the selected backend and adds wall_seconds. DATA
%   contains images, labels, selected pixels, actual probabilities, and saved
%   ONNX baseline probabilities. Hardware reports retain hardware_accuracy.
%   Query rows recur across tasks: accuracy is over occurrences, not an
%   independent deployment test. The 16-class HAR is not used.
%
%   Example:
%       [summary, data] = tabdpt_digit_detective;
%       summary = tabdpt_digit_detective(Tasks=8, ShowFigure=false);
arguments
    options.Tasks (1,1) double {mustBeInteger, mustBePositive, mustBeLessThanOrEqual(options.Tasks,128)} = 128
    options.Backend (1,1) string {mustBeMember(options.Backend,["auto","hailo","gpu","cpu"])} = "auto"
    options.DeviceID (1,1) string = ""
    options.ShowFigure (1,1) logical = true
end
[summary,data] = tabdpt_example("digits",options.Tasks,options.Backend,options.DeviceID);
if strcmp(summary.backend, "hailo")
    backendName = "Hailo-10H " + summary.device_id;
elseif strcmp(summary.backend, "gpu")
    backendName = "GPU ONNX";
else
    backendName = "CPU ONNX";
end
fprintf("TabDPT on %s (%s): %d/%d query occurrences correct (%.2f%%).\n", ...
    backendName, summary.backend_reason, sum(data.predicted_labels == data.query_labels, "all"), ...
    summary.query_predictions, 100 * summary.accuracy);
fprintf("Inference: %.2f s; total preparation: %.2f s.\n", ...
    summary.elapsed_seconds, summary.wall_seconds);
if ~options.ShowFigure
    return
end

figureHandle = figure(Name="TabDPT few-shot digit detective", ...
    Position=[80 80 1350 850], NumberTitle="off");
contextPanel = uipanel(figureHandle, Title="16 labeled references (context, not weight training)", ...
    Position=[0.01 0.17 0.59 0.81]);
queryPanel = uipanel(figureHandle, Title="3 queries: " + backendName + " predictions vs true labels", ...
    Position=[0.61 0.17 0.38 0.81]);
contextLayout = tiledlayout(contextPanel, 4, 4, TileSpacing="compact", Padding="compact");
queryLayout = tiledlayout(queryPanel, 3, 1, TileSpacing="compact", Padding="compact");
contextAxes = gobjects(16, 1);
queryAxes = gobjects(3, 1);
for k = 1:16
    contextAxes(k) = nexttile(contextLayout);
end
for k = 1:3
    queryAxes(k) = nexttile(queryLayout);
end
mistakes = sum(data.predicted_labels ~= data.query_labels, 2);
taskNames = compose("Task %d (%d mistakes)", (1:options.Tasks)', mistakes);
selector = uicontrol(figureHandle, Style="popupmenu", Units="normalized", ...
    Position=[0.02 0.11 0.3 0.04], String=cellstr(taskNames), ...
    Tag="tabdpt-task-selector", Callback=@(source, ~) renderTask(source.Value));
mistakeButton = uicontrol(figureHandle, Style="pushbutton", Units="normalized", ...
    Position=[0.34 0.11 0.15 0.04], String="Next mistake", ...
    Tag="tabdpt-next-mistake", Callback=@(~, ~) nextMistake());
if ~any(mistakes)
    mistakeButton.Enable = "off";
end
uicontrol(figureHandle, Style="text", Units="normalized", ...
    Position=[0.02 0.01 0.96 0.08], HorizontalAlignment="left", ...
    String=sprintf(['%s: %.2f%% | saved ONNX: %.2f%% | %d query occurrences\n' ...
    'Red squares: five raw pixels [19,20,27,28,36] (zero-based row-major). ' ...
    'The model never receives the other 59 pixels.\n' ...
    'Held-out 0/1 benchmark; rows recur between tasks. No weight retraining.'], ...
    backendName, 100 * summary.accuracy, 100 * summary.onnx_accuracy, ...
    summary.query_predictions));
% Convert stored zero-based row-major pixel indices to MATLAB plot coordinates.
pixelRows = floor(double(data.pixel_indices(:)) / 8) + 1;
pixelColumns = mod(double(data.pixel_indices(:)), 8) + 1;
renderTask(1);

    function renderTask(task)
        selector.Value = task;
        figureHandle.Name = sprintf("TabDPT digit detective - %s - Task %d", backendName, task);
        for index = 1:16
            showDigit(contextAxes(index), squeeze(data.context_images(task, index, :, :)));
            title(contextAxes(index), sprintf("Reference %d: digit %d", ...
                index, data.context_labels(task, index)));
        end
        for index = 1:3
            showDigit(queryAxes(index), squeeze(data.query_images(task, index, :, :)));
            queryAxes(index).Tag = sprintf("tabdpt-query-%d", index);
            actual = data.query_labels(task, index);
            predicted = data.predicted_labels(task, index);
            confidence = max(data.probabilities(task, index, :));
            color = [0 0.45 0.15];
            if actual ~= predicted
                color = [0.8 0 0];
            end
            title(queryAxes(index), {sprintf("Truth %d | %s %d", actual, backendName, predicted), ...
                sprintf("Confidence %.1f%% | saved ONNX %d", ...
                100 * confidence, data.baseline_labels(task, index))}, Color=color);
        end
        drawnow;
    end

    function showDigit(axesHandle, image)
        imagesc(axesHandle, image, [0 16]);
        colormap(axesHandle, gray(17));
        axis(axesHandle, "image");
        axesHandle.XTick = [];
        axesHandle.YTick = [];
        hold(axesHandle, "on");
        plot(axesHandle, pixelColumns, pixelRows, "rs", MarkerSize=10, LineWidth=1.5);
        hold(axesHandle, "off");
    end

    function nextMistake()
        candidates = find(mistakes > 0);
        % Wrap around so repeated clicks continue through the mistaken tasks.
        next = candidates(find(candidates > selector.Value, 1));
        if isempty(next)
            next = candidates(1);
        end
        renderTask(next);
    end
end
