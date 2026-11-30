function [context, target] = tabdpt_preprocess_features(context, target)
%TABDPT_PREPROCESS_FEATURES Apply the host preprocessing required by split HEFs.
%   [CONTEXT, TARGET] = TABDPT_PREPROCESS_FEATURES(CONTEXT, TARGET) clips
%   outliers and standardizes single-precision feature matrices using context
%   rows only. Both inputs must be finite and have the same feature count.
%   The returned matrices retain the original row order and dimensions.
arguments
    context (:,:) single
    target (:,:) single
end
assert(size(context,1) >= 2 && size(context,2) == size(target,2) && ...
    all(isfinite(context),"all") && all(isfinite(target),"all") && ...
    all(abs(context) <= 10000,"all") && all(abs(target) <= 10000,"all"), ...
    "tabdpt:PreprocessingInput","Invalid context or query features.");
count = size(context,1);
values = clipFeatures([context; target],count);
reference = values(1:count,:);
origin = reference(1,:);
average = origin + mean(reference-origin,1);
deviation = sqrt(sum((reference-average).^2,1) / (count-1)) + single(1e-6);
values = clipFeatures((values-average)./deviation,count);
assert(all(isfinite(values),"all"),"tabdpt:PreprocessingOutput", ...
    "Feature preprocessing produced nonfinite values.");
context = values(1:count,:);
target = values(count+1:end,:);
end

function values = clipFeatures(values,count)
reference = values(1:count,:);
origin = reference(1,:);
average = origin + mean(reference-origin,1);
deviation = sqrt(sum((reference-average).^2,1) / (count-1));
if 8 < (count-1) / sqrt(count)
    retained = abs(reference-average) <= 8*deviation;
    retainedCount = sum(single(retained),1);
    assert(all(retainedCount >= 2),"tabdpt:PreprocessingInput", ...
        "Outlier refit requires at least two reference rows per feature.");
    refitMean = sum(reference.*single(retained),1)./retainedCount;
    deviation = sqrt(sum((reference-refitMean).^2.*single(retained),1)./(retainedCount-1));
end
values = max(min(values,average+8*deviation),average-8*deviation);
end
