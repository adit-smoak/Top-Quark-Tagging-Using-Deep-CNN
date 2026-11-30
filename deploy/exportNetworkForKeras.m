function exportNetworkForKeras(dlnet, outputDir)
    if ~exist(outputDir, 'dir'), mkdir(outputDir); end

    lgraph = layerGraph(dlnet);
    layers = lgraph.Layers;
    connections = lgraph.Connections;
    learnables = dlnet.Learnables;

    layerDefs = struct('idx', {}, 'name', {}, 'type', {}, 'params', {});

    for i = 1:numel(layers)
        lyr = layers(i);
        p = struct();

        switch class(lyr)
            case 'nnet.cnn.layer.ImageInputLayer'
                p.inputSize = lyr.InputSize;
            case 'nnet.cnn.layer.Convolution2DLayer'
                p.filterSize = lyr.FilterSize;
                p.numFilters = lyr.NumFilters;
                p.stride     = lyr.Stride;
                p.padding    = lyr.PaddingSize;
                p.groups     = 1;
            case 'nnet.cnn.layer.GroupedConvolution2DLayer'
                p.filterSize         = lyr.FilterSize;
                p.numGroups          = lyr.NumGroups;
                p.numFiltersPerGroup = size(lyr.Weights,4);  
                p.stride             = lyr.Stride;
                p.padding            = lyr.PaddingSize;
            case 'nnet.cnn.layer.ReLULayer'
                % nothing :)
            case 'nnet.cnn.layer.AdditionLayer'
                p.numInputs = lyr.NumInputs;
            case 'nnet.cnn.layer.MaxPooling2DLayer'
                p.poolSize = lyr.PoolSize;
                p.stride   = lyr.Stride;
                p.padding  = lyr.PaddingSize;
            case 'nnet.cnn.layer.AveragePooling2DLayer'
                p.poolSize = lyr.PoolSize;
                p.stride   = lyr.Stride;
                p.padding  = lyr.PaddingSize;
            case 'nnet.cnn.layer.GlobalAveragePooling2DLayer'
                % nothing :)
            case 'nnet.cnn.layer.FullyConnectedLayer'
                p.outputSize = lyr.OutputSize;
            case 'nnet.cnn.layer.SoftmaxLayer'
                % nothing :)
            case 'nnet.cnn.layer.ClassificationOutputLayer'
                % terminal — skip in Keras build
            case 'nnet.cnn.layer.SigmoidLayer'
                % no params
            case 'nnet.cnn.layer.MultiplicationLayer'
                p.numInputs = lyr.NumInputs;
            case 'nnet.cnn.layer.DropoutLayer'
                % nada :)
            otherwise
                warning('UNHANDLED LAYER TYPE: %s (%s) — tell Claude this exists', ...
                         lyr.Name, class(lyr));
        end
        layerDefs(end + 1) = struct('idx', i, 'name', lyr.Name, ...
                                   'type', class(lyr), 'params', p);

        % Export weights/bias if this layer has them
        wMask = strcmp(learnables.Layer, lyr.Name) & strcmp(learnables.Parameter,'Weights');
        bMask = strcmp(learnables.Layer, lyr.Name) & strcmp(learnables.Parameter,'Bias');
        if any(wMask)
            W = extractdata(learnables.Value{find(wMask,1)});
            save(fullfile(outputDir, sprintf('%s_W.mat', lyr.Name)), 'W', '-v7');
        end
        if any(bMask)
            b = extractdata(learnables.Value{find(bMask,1)});
            save(fullfile(outputDir, sprintf('%s_b.mat', lyr.Name)), 'b', '-v7');
        end
    end

    conns = cell(height(connections), 2);
    for i = 1:height(connections)
        conns{i,1} = connections.Source{i};
        conns{i,2} = connections.Destination{i};
    end

    save(fullfile(outputDir, 'graph_info.mat'), 'layerDefs', 'conns', '-v7');
    fprintf('Exported %d layers, %d connections → %s\n', ...
            numel(layerDefs), size(conns,1), outputDir);
end