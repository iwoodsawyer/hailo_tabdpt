function [summary,data] = tabdpt_energy_explorer(options)
%TABDPT_ENERGY_EXPLORER Predict heating loads for published building simulations.
%   [SUMMARY, DATA] = TABDPT_ENERGY_EXPLORER predicts three query loads from
%   16 labeled reference buildings and five design features. The targets are
%   simulated heating loads in dataset units, not measured utility bills.
%   No model weights are retrained.
%
%   Options:
%     Tasks      - Number of saved tasks, 1..128 (default 128).
%     Backend    - "auto" (default), "hailo", "gpu", or "cpu".
%     DeviceID   - Optional scanned ID; required for multiple Hailo devices.
%     ShowFigure - false returns results without plotting (default true).
%
%   SUMMARY includes MAE, RMSE, R2, CPU baseline metrics, and hardware input
%   saturation when applicable. DATA contains features, targets, predictions,
%   and saved baseline predictions. Query rows recur across tasks. Auto
%   prefers Hailo, then CUDA GPU ONNX, then CPU ONNX; see the repository
%   README for native runtime setup.
%
%   Example:
%       [summary, data] = tabdpt_energy_explorer(Tasks=8, Backend="cpu");
arguments
    options.Tasks (1,1) double {mustBeInteger,mustBePositive,mustBeLessThanOrEqual(options.Tasks,128)} = 128
    options.Backend (1,1) string {mustBeMember(options.Backend,["auto","hailo","gpu","cpu"])} = "auto"
    options.DeviceID (1,1) string = ""
    options.ShowFigure (1,1) logical = true
end
[summary,data] = tabdpt_example("energy",options.Tasks,options.Backend,options.DeviceID);
if strcmp(summary.backend,"hailo")
    backendName = "Hailo-10H " + string(summary.device_id);
elseif strcmp(summary.backend,"gpu")
    backendName = "GPU ONNX";
else
    backendName = "CPU ONNX";
end
fprintf("%s heating load: R2 %.3f; MAE %.3f; RMSE %.3f (%d queries, dataset units).\n", ...
    backendName,summary.r2,summary.mae,summary.rmse,summary.queries);
if ~options.ShowFigure
    return
end
fig = figure(Name="TabDPT building energy - " + backendName, ...
    Position=[80 80 1300 800],NumberTitle="off");
layout = tiledlayout(fig,2,2,TileSpacing="compact",Padding="compact");
contextAx = nexttile(layout);
queryAx = nexttile(layout);
scatterAx = nexttile(layout);
designAx = nexttile(layout);
selector = uicontrol(fig,Style="popupmenu",Units="normalized", ...
    Position=[.02 .01 .30 .04],Tag="energy-task-selector", ...
    String=cellstr(compose("Task %d",(1:options.Tasks)')), ...
    Callback=@(source,~) render(source.Value));
uicontrol(fig,Style="pushbutton",Units="normalized",Position=[.34 .01 .15 .04], ...
    String="Largest error",Tag="energy-largest-error",Callback=@(~,~) worstTask());
% Show all query occurrences alongside the saved CPU baseline.
scatter(scatterAx,data.query_targets(:),data.predictions(:),20,"filled", ...
    Tag="energy-predicted-scatter");
hold(scatterAx,"on");
scatter(scatterAx,data.query_targets(:),data.baseline_predictions(:),15,"x");
limits = [min([data.query_targets(:);data.predictions(:);data.baseline_predictions(:)]), ...
          max([data.query_targets(:);data.predictions(:);data.baseline_predictions(:)])];
plot(scatterAx,limits,limits,"k--");
hold(scatterAx,"off");
xlim(scatterAx,limits); ylim(scatterAx,limits); axis(scatterAx,"square");
xlabel(scatterAx,"Simulated heating load");
ylabel(scatterAx,"Predicted heating load");
legend(scatterAx,[backendName,"Saved CPU ONNX","Perfect prediction"],Location="best");
title(scatterAx,sprintf("Held-out R2 %.3f | CPU ONNX %.3f",summary.r2,summary.cpu_baseline.r2));
grid(scatterAx,"on");
render(1);

    function render(task)
        selector.Value = task;
        fig.Name = sprintf("TabDPT building energy - %s - Task %d",backendName,task);
        bar(contextAx,reshape(data.context_targets(task,:),1,16));
        xlabel(contextAx,"Reference building");
        ylabel(contextAx,"Simulated heating load");
        title(contextAx,"16 training references selected by input similarity");
        bar(queryAx,[data.query_targets(task,:)',data.predictions(task,:)', ...
            data.baseline_predictions(task,:)']);
        queryAx.XTick = 1:3;
        xlabel(queryAx,"Held-out building query");
        ylabel(queryAx,"Heating load (dataset units)");
        legend(queryAx,["Simulated",backendName,"Saved CPU ONNX"],Location="best");
        title(queryAx,"Building simulations, not measured energy bills");
        cla(designAx);
        designAx.Visible = "off";
        features = reshape(data.query_features(task,:,:),3,5);
        lines = strings(7,1);
        lines(1) = "Held-out building inputs (original dataset values)";
        lines(2) = "       Compactness   Wall     Roof    Height  Glazing";
        for q = 1:3
            lines(q+2) = sprintf("Q%d:     %.2f       %.1f    %.1f    %.1f     %.2f",q, ...
                features(q,1),features(q,2),features(q,3),features(q,4),features(q,5));
        end
        lines(6) = "Only five of eight published inputs are used.";
        lines(7) = "Query rows repeat; design groups do not cross data splits.";
        text(designAx,0,1,lines,Units="normalized",VerticalAlignment="top", ...
            FontSize=10,FontName="Courier New",Interpreter="none");
        drawnow;
    end

    function worstTask()
        [~,task] = max(max(abs(data.predictions-data.query_targets),[],2));
        render(task);
    end
end
