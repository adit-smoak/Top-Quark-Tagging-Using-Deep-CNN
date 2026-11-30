function net_fixed = insertIdentityConvBeforeReLU(net, sampleImg)
lgraph      = layerGraph(net);
layers      = lgraph.Layers;
connections = lgraph.Connections;
learnables  = net.Learnables;

fixes = {};
for i = 1:numel(layers)
    if ~isa(layers(i), 'nnet.cnn.layer.ReLULayer')
        continue
    end
    relu_name = layers(i).Name;
    incoming  = connections(strcmp(connections.Destination, relu_name), :);
    if isempty(incoming), continue; end
    src_name = strtok(incoming.Source{1}, '/');
    src_idx  = find(strcmp({layers.Name}, src_name));
    if ~isempty(src_idx) && isa(layers(src_idx), 'nnet.cnn.layer.MultiplicationLayer')
        fixes{end+1} = struct('relu', relu_name, 'mult', src_name); %#ok<AGROW>
    end
end
fprintf('Found %d ReLU-after-Multiply cases\n', numel(fixes));

for k = 1:numel(fixes)
    relu_name = fixes{k}.relu;
    mult_name = fixes{k}.mult;

    % Get true channel count by checking the actual activation at this point
    act = predict(net, dlarray(single(sampleImg), 'SSCB'), 'Outputs', mult_name);
    numCh = size(extractdata(act), 3);

    W_id = zeros(1,1,numCh,numCh,'single');
    for c = 1:numCh, W_id(1,1,c,c) = 1; end
    idConv = convolution2dLayer(1, numCh, 'Name', [mult_name '_idconv'], ...
        'Weights', W_id, 'Bias', zeros(1,1,numCh,'single'));

    lgraph = addLayers(lgraph, idConv);
    lgraph = disconnectLayers(lgraph, mult_name, relu_name);
    lgraph = connectLayers(lgraph, mult_name, idConv.Name);
    lgraph = connectLayers(lgraph, idConv.Name, relu_name);
    fprintf('  Inserted "%s" between "%s" and "%s" (C=%d)\n', idConv.Name, mult_name, relu_name, numCh);
end

% Rebuild — explicitly carry forward ALL original trained values
% (same precaution as foldBatchNorm Pass 3 — Layer.Weights can desync from Learnables)
net_fixed = dlnetwork(lgraph, 'Initialize', false);
new_lrn   = net_fixed.Learnables;
for i = 1:height(new_lrn)
    mask = strcmp(learnables.Layer, new_lrn.Layer{i}) & ...
        strcmp(learnables.Parameter, new_lrn.Parameter{i});
    if any(mask)
        new_lrn.Value{i} = learnables.Value{find(mask,1)};
    end
    % identity-conv layers have no match in old learnables — keep their
    % freshly-set identity Weights/Bias from the Layer object as-is
end
net_fixed.Learnables = new_lrn;
net_fixed = initialize(net_fixed, dlarray(single(sampleImg), 'SSCB'));
end