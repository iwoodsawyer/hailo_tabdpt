function [summary, data] = tabdpt_letter_explorer(options)
%TABDPT_LETTER_EXPLORER Explore 16-way few-shot letter classification.
%   [SUMMARY, DATA] = TABDPT_LETTER_EXPLORER runs the 128-reference,
%   four-query, 16-feature classifier on Hailo-10H, GPU, or CPU. It classifies
%   letters A through P using eight labeled references per class; the
%   displayed features are UCI measurements, not letter images.
%
%   Options:
%     Tasks      - Number of saved tasks, 1..128 (default 128).
%     Backend    - "auto" (default), "hailo", "gpu", or "cpu".
%     DeviceID   - Optional scanned ID; required for multiple Hailo devices.
%     ShowFigure - false returns results without plotting (default true).
%
%   SUMMARY contains accuracy over query occurrences. DATA contains input
%   features, zero-based class labels, predictions, and probabilities.
%   Query rows recur across tasks. Auto prefers Hailo, then CUDA GPU ONNX,
%   then CPU ONNX. The Hailo path applies
%   feature preprocessing on the host. See the repository README for setup.
%
%   Example:
%       [summary, data] = tabdpt_letter_explorer(Tasks=8, ShowFigure=false);
arguments
    options.Tasks (1,1) double {mustBeInteger,mustBePositive,mustBeLessThanOrEqual(options.Tasks,128)} = 128
    options.Backend (1,1) string {mustBeMember(options.Backend,["auto","hailo","gpu","cpu"])} = "auto"
    options.DeviceID (1,1) string = ""
    options.ShowFigure (1,1) logical = true
end
[summary,data] = tabdpt_example("letters",options.Tasks,options.Backend,options.DeviceID);
if summary.backend == "hailo"
    backendName = "Hailo-10H " + summary.device_id;
elseif summary.backend == "gpu"
    backendName = "GPU ONNX";
else
    backendName = "CPU ONNX";
end
fprintf("%s 16-class letters: %d/%d correct (%.2f%%).\n",backendName, ...
    sum(data.predictions == data.query_targets, "all"), summary.queries, 100*summary.accuracy);
if ~options.ShowFigure
    return
end

fig = figure(Name="TabDPT 16-class letter explorer - " + backendName, ...
    Position=[80 80 1250 780], NumberTitle="off");
layout = tiledlayout(fig,2,2,TileSpacing="compact",Padding="compact");
contextAx = nexttile(layout);
queryAx = nexttile(layout);
probAx = nexttile(layout,[1 2]);
mistakes = sum(data.predictions ~= data.query_targets,2);
selector = uicontrol(fig,Style="popupmenu",Units="normalized", ...
    Position=[0.02 0.01 0.31 0.04],Tag="letter-task-selector", ...
    String=cellstr(compose("Task %d (%d mistakes)",(1:options.Tasks)',mistakes)), ...
    Callback=@(source,~) render(source.Value));
button = uicontrol(fig,Style="pushbutton",Units="normalized", ...
    Position=[0.35 0.01 0.14 0.04],String="Next mistake", ...
    Tag="letter-next-mistake",Callback=@(~,~) nextMistake());
if ~any(mistakes)
    button.Enable = "off";
end
letters = cellstr(string(('A':'P')'));
features = ["x-box","y-box","width","height","onpix","x-bar","y-bar","x2bar", ...
    "y2bar","xybar","x2ybr","xy2br","x-ege","xegvy","y-ege","yegvx"];
render(1);

    function render(task)
        selector.Value = task;
        fig.Name = sprintf("TabDPT 16-class letter explorer - %s - Task %d",backendName,task);
        labels = reshape(data.context_targets(task,:),1,128);
        % Group the shuffled reference rows by class for display only.
        [~,order] = sort(labels);
        values = reshape(data.context_features(task,:,:),128,16);
        imagesc(contextAx,values(order,:),[0 15]);
        contextAx.XTick = 1:16; contextAx.XTickLabel = features;
        contextAx.YTick = 4.5:8:124.5; contextAx.YTickLabel = letters;
        title(contextAx,"Reference features: eight letters per class");
        colorbar(contextAx);
        imagesc(queryAx,reshape(data.query_features(task,:,:),4,16),[0 15]);
        queryAx.XTick = 1:16; queryAx.XTickLabel = features;
        queryAx.YTick = 1:4; queryAx.YTickLabel = ["Query 1","Query 2","Query 3","Query 4"];
        title(queryAx,"Query features (not full letter images)");
        colorbar(queryAx);
        imagesc(probAx,reshape(data.probabilities(task,:,:),4,16),[0 1]);
        probAx.XTick = 1:16; probAx.XTickLabel = letters;
        probAx.YTick = 1:4;
        % Class IDs 0..15 correspond to letters A..P.
        truth = char(double(data.query_targets(task,:)) + double('A'));
        predicted = char(double(data.predictions(task,:)) + double('A'));
        tickLabels = strings(4,1);
        for q = 1:4
            tickLabels(q) = sprintf("Q%d: true %s / predicted %s",q,truth(q),predicted(q));
        end
        probAx.YTickLabel = tickLabels;
        title(probAx,sprintf("Class probabilities | %s accuracy %.2f%%",backendName,100*summary.accuracy));
        colorbar(probAx);
        drawnow;
    end

    function nextMistake()
        candidates = find(mistakes > 0);
        next = candidates(find(candidates > selector.Value,1));
        if isempty(next)
            next = candidates(1);
        end
        render(next);
    end
end
