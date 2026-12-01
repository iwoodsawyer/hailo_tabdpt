function [summary, data] = tabdpt_airfoil_explorer(options)
%TABDPT_AIRFOIL_EXPLORER Explore few-shot airfoil-noise regression.
%   [SUMMARY, DATA] = TABDPT_AIRFOIL_EXPLORER predicts sound pressure for
%   four queries using 64 labeled reference rows. The model receives five
%   standardized airfoil measurements and three zero-valued feature columns.
%
%   Options:
%     Tasks      - Number of saved tasks, 1..128 (default 128).
%     Backend    - "auto" (default), "hailo", "gpu", or "cpu".
%     DeviceID   - Optional scanned ID; required for multiple Hailo devices.
%     ShowFigure - false returns results without plotting (default true).
%
%   SUMMARY includes MAE and RMSE in dB over query occurrences; DATA includes
%   predictions, targets, original display features, and a saved CPU baseline.
%   Query rows recur across tasks. The Hailo HEFs are calibrated specifically
%   for airfoil inputs and remain experimental; saturation counts are included
%   in SUMMARY. Auto prefers Hailo, then CUDA GPU ONNX, then CPU ONNX.
%   See the repository README for native runtime setup.
%
%   Example:
%       [summary, data] = tabdpt_airfoil_explorer(Tasks=8, Backend="cpu");
arguments
    options.Tasks (1,1) double {mustBeInteger,mustBePositive,mustBeLessThanOrEqual(options.Tasks,128)} = 128
    options.Backend (1,1) string {mustBeMember(options.Backend,["auto","hailo","gpu","cpu"])} = "auto"
    options.DeviceID (1,1) string = ""
    options.ShowFigure (1,1) logical = true
end
[summary,data] = tabdpt_example("airfoil",options.Tasks,options.Backend,options.DeviceID);
if strcmp(summary.backend,"hailo")
    backendName = "Hailo-10H " + string(summary.device_id);
elseif strcmp(summary.backend,"gpu")
    backendName = "GPU ONNX";
else
    backendName = "CPU ONNX";
end
fprintf("%s airfoil (%s): MAE %.3f dB; RMSE %.3f dB over %d query occurrences.\n", ...
    backendName, summary.backend_reason, summary.mae_dB, summary.rmse_dB, summary.queries);
if ~options.ShowFigure
    return
end

fig = figure(Name="TabDPT airfoil explorer - " + backendName, ...
    Position=[80 80 1250 780],NumberTitle="off");
layout = tiledlayout(fig,2,2,TileSpacing="compact",Padding="compact");
contextAx = nexttile(layout);
queryAx = nexttile(layout);
scatterAx = nexttile(layout);
featureAx = nexttile(layout);
selector = uicontrol(fig,Style="popupmenu",Units="normalized", ...
    Position=[0.02 0.01 0.31 0.04],Tag="airfoil-task-selector", ...
    String=cellstr(compose("Task %d",(1:options.Tasks)')), ...
    Callback=@(source,~) render(source.Value));
uicontrol(fig,Style="pushbutton",Units="normalized", ...
    Position=[0.35 0.01 0.16 0.04],String="Largest error", ...
    Tag="airfoil-largest-error",Callback=@(~,~) render(worstTask()));
scatter(scatterAx,data.query_targets(:),data.predictions(:),18,"filled");
hold(scatterAx,"on");
limits = [min([data.query_targets(:);data.predictions(:)]), ...
          max([data.query_targets(:);data.predictions(:)])];
plot(scatterAx,limits,limits,"k--");
hold(scatterAx,"off");
xlabel(scatterAx,"Measured sound pressure (dB)");
ylabel(scatterAx,"Predicted sound pressure (dB)");
title(scatterAx,sprintf("%s: MAE %.2f dB, RMSE %.2f dB",backendName,summary.mae_dB,summary.rmse_dB));
grid(scatterAx,"on");
render(1);

    function render(task)
        selector.Value = task;
        fig.Name = sprintf("TabDPT airfoil explorer - %s - Task %d",backendName,task);
        bar(contextAx,reshape(data.context_targets(task,:),1,64));
        xlabel(contextAx,"Reference row");
        ylabel(contextAx,"Measured sound pressure (dB)");
        title(contextAx,"64 labeled context rows");
        measured = reshape(data.query_targets(task,:),4,1);
        predicted = reshape(data.predictions(task,:),4,1);
        bar(queryAx,[measured predicted]);
        queryAx.XTick = 1:4;
        xlabel(queryAx,"Query");
        ylabel(queryAx,"Sound pressure (dB)");
        legend(queryAx,["Measured","Predicted"],Location="best");
        title(queryAx,sprintf("Four queries | task MAE %.2f dB",mean(abs(measured-predicted))));
        featureAx.Visible = "off";
        cla(featureAx);
        % Display original measurement units, not standardized model inputs.
        features = reshape(data.query_features(task,:,:),4,5);
        lines = strings(5,1);
        lines(1) = "Query inputs (original units)";
        for q = 1:4
            lines(q+1) = sprintf("Q%d: %.0f Hz, %.2f deg, %.4f m, %.1f m/s, %.5f m", ...
                q,features(q,1),features(q,2),features(q,3),features(q,4),features(q,5));
        end
        text(featureAx,0,1,lines, ...
            Units="normalized",VerticalAlignment="top",FontSize=11,Interpreter="none");
        drawnow;
    end

    function task = worstTask()
        [~,task] = max(max(abs(data.predictions-data.query_targets),[],2));
    end
end
