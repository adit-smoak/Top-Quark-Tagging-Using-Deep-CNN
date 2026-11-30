%% Run this for each model — change filename and net variable each time
models = {
    'ResNetTrainedModel80kAdam.mat',     dlnet;
    'ResNeXt50TrainedModel80kAdam.mat',    dlnet;
    'SEResNet50TrainedModel80k.mat',  dlnet;
    'SEResNeXt50TrainedModel80k.mat', dlnet;
};

for i = 1:size(models,1)
    name   = models{i,1};
    net_i  = models{i,2};
    fname  = sprintf('%s.onnx', name);
    exportONNXNetwork(net_i, fname);
    fprintf('Exported: %s\n', fname);
end