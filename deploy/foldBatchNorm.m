function net_folded = foldBatchNorm(net)
    lgraph = layerGraph(net);
    learnables = net.Learnables;
    state = net.State;
    layers = net.Layers;
    connections = net.Connections;

    function out = ternary(cond, a, b)
        if cond, out = a; else, out = b; end
    end

    function val = getParam(lname, pname)
        mask = strcmp(learnables.Layer, lname) & strcmp(learnables.Parameter, pname);
        if any(mask)
            % error('parameter "%s" not found in layer "%s"', pname, lname);
            val = extractdata(learnables.Value{find(mask, 1)});
            return
        end 
        mask = strcmp(state.Layer, lname) & strcmp(state.Parameter, pname);
        if any(mask)
            val = extractdata(state.Value{find(mask,1)});
            return
        end
        avail_l = learnables.Parameter(strcmp(learnables.Layer, lname));
        avail_s = state.Parameter(strcmp(state.Layer, lname));
        avail   = [avail_l; avail_s];
        error('Parameter "%s" not found in layer "%s".\nAvailable: %s', ...
              pname, lname, strjoin(avail, ', '));
    end

    function tf = isConvLayer(layer)
        tf = isa(layer, 'nnet.cnn.layer.Convolution2DLayer') || isa(layer, 'nnet.cnn.layer.GroupedConvolution2DLayer');
    end

    % --------------------------------------------------------
    % Pass 1 — Identify Conv→BN pairs, compute folded params
    % --------------------------------------------------------

    folded_params = containers.Map();
    bn_to_remove = {};
    
    for i = 1:numel(layers)
        if ~isa(layers(i), 'nnet.cnn.layer.BatchNormalizationLayer')
            continue
        end

        bn_name = layers(i).Name;
        eps = layers(i).Epsilon;

        incoming = connections(strcmp(connections.Destination, bn_name), :);
        if isempty(incoming), continue; end
        conv_name = strtok(incoming.Source{1}, '/');
        fprintf('  Folding: "%s" (BN) → "%s" (Conv)\n', bn_name, conv_name);

        conv_idx = find(strcmp({layers.Name}, conv_name));
        isGrouped = isa(layers(conv_idx), 'nnet.cnn.layer.GroupedConvolution2DLayer');
        isFC      = isa(layers(conv_idx), 'nnet.cnn.layer.FullyConnectedLayer');
        if isempty(conv_idx)
            fprintf('  [SKIP] BN "%s" — preceding layer not found\n', bn_name);
            continue; 
        end
        if ~isConvLayer(layers(conv_idx)) && ~isFC
            fprintf('  [SKIP] BN "%s" — preceding layer "%s" is %s (not Conv/FC)\n', ...
                    bn_name, conv_name, class(layers(conv_idx)));
            continue;
        end

        % ------ Extract Parameters ------

        W = getParam(conv_name, 'Weights');
        b = getParam(conv_name, 'Bias');
        gamma_flat    = getParam(bn_name, 'Scale');
        beta_flat     = getParam(bn_name, 'Offset');
        mu_flat       = getParam(bn_name, 'TrainedMean');
        sigma_sq_flat = getParam(bn_name, 'TrainedVariance');

        if isGrouped
            Wsize          = size(W);
            filtersPerGrp  = Wsize(4);
            numGroups      = layers(conv_idx).NumGroups;   % authoritative source, not size(W,5)
            Cout           = filtersPerGrp * numGroups;

            % Sanity check — catches silent ordering bugs immediately
            assert(numel(gamma_flat) == Cout, ...
                'BN channel count (%d) does not match grouped conv output count (%d) for "%s"', ...
                numel(gamma_flat), Cout, bn_name);
            % Reshape flat per-channel BN params into [1,1,1,FiltersPerGroup,NumGroups]
            % Group-major ordering: channels (g-1)*fpg+1 : g*fpg belong to group g
            gamma    = reshape(gamma_flat,    1,1,1,filtersPerGrp,numGroups);
            beta     = reshape(beta_flat,     1,1,1,filtersPerGrp,numGroups);
            mu       = reshape(mu_flat,       1,1,1,filtersPerGrp,numGroups);
            sigma_sq = reshape(sigma_sq_flat, 1,1,1,filtersPerGrp,numGroups);
        
            origBiasShape = size(b);
            b = reshape(b, 1,1,1,filtersPerGrp,numGroups);
        
            % ------ FOLD (now shapes match: W is 5-D, gamma/etc. are 5-D) ------
            sf    = gamma ./ sqrt(sigma_sq + eps);
            W_new = W .* sf;
            b_new = (b - mu) .* sf + beta;
        
            W_new = reshape(W_new, Wsize);          % back to original 5-D shape
            b_new = reshape(b_new, origBiasShape);  % back to original bias shape

        elseif isFC
            outSize = size(W, 1);
            fprintf(' hi from fc ');
        
            assert(numel(gamma_flat) == outSize, ...
                'BN channel count (%d) does not match FC output size (%d) for "%s"', ...
                numel(gamma_flat), outSize, bn_name);
        
            origBiasShape = size(b);
            disp(origBiasShape)
            disp(b)
        
            gamma    = reshape(gamma_flat,    outSize, 1);
            beta     = reshape(beta_flat,     outSize, 1);
            mu       = reshape(mu_flat,       outSize, 1);
            sigma_sq = reshape(sigma_sq_flat, outSize, 1);
            b        = reshape(b, outSize, 1);
        
            sf    = gamma ./ sqrt(sigma_sq + eps);
            W_new = W .* sf;                 % broadcasts [OutputSize,1] across each row of W
            b_new = (b - mu) .* sf + beta;
        
            W_new = reshape(W_new, size(W));
            b_new = reshape(b_new, origBiasShape);
            fmt=['b_new =' repmat(' %1.0f',1,numel(b_new))];
            fprintf(fmt,b_new)
        
        else
            % Standard conv — unchanged original logic
            gamma    = reshape(gamma_flat,    1,1,1,[]);
            beta     = reshape(beta_flat,     1,1,1,[]);
            mu       = reshape(mu_flat,       1,1,1,[]);
            sigma_sq = reshape(sigma_sq_flat, 1,1,1,[]);
            b        = reshape(b, 1,1,1,[]);
        
            sf    = gamma ./ sqrt(sigma_sq + eps);
            W_new = W .* sf;
            b_new = (b - mu) .* sf + beta;
        
            W_new = reshape(W_new, size(W));
            b_new = reshape(b_new, 1, 1, []);
        end
        
        folded_params(conv_name) = struct('W', single(W_new), 'b', single(b_new));
        bn_to_remove{end+1}      = bn_name;
        
    end
    fprintf('  %d BN layers to remove.\n', numel(bn_to_remove));

    % --------------------------------------------------------
    % Pass 2 — Remove BN layers and reconnect graph
    % --------------------------------------------------------
    
    for k = 1:numel(bn_to_remove)
        bn_name = bn_to_remove{k};

        incoming  = connections(strcmp(connections.Destination, bn_name), :);
        conv_name = strtok(incoming.Source{1}, '/');

        outgoing = connections( ...
            strcmp(connections.Source, bn_name) | ...
            strncmp(connections.Source, [bn_name '/'], numel(bn_name)+1), :);

        lgraph = removeLayers(lgraph, bn_name);

        for j = 1:height(outgoing)
            lgraph = connectLayers(lgraph, conv_name, outgoing.Destination{j});
        end

        connections = lgraph.Connections;
    end

    % --------------------------------------------------------
    % Pass 3 — Build new dlnetwork and populate parameters
    % --------------------------------------------------------

    net_folded = dlnetwork(lgraph, 'Initialize', true);
    new_lrn = net_folded.Learnables;

    for i = 1:height(new_lrn)
        lname = new_lrn.Layer{i};
        pname = new_lrn.Parameter{i};

        if isKey(folded_params, lname)
            fc = folded_params(lname);
            if strcmp(pname, 'Weights')
                new_lrn.Value{i} = dlarray(fc.W);
                continue
            elseif strcmp(pname, 'Bias')
                new_lrn.Value{i} = dlarray(fc.b);
                continue
            end
        end
        orig_mask = strcmp(learnables.Layer, lname) & ...
                    strcmp(learnables.Parameter, pname);
        if any(orig_mask)
            new_lrn.Value{i} = learnables.Value{orig_mask};
        end
    end

    net_folded.Learnables = new_lrn;

    fprintf('=== Folding complete. Layers: %d → %d ===\n', ...
            numel(net.Layers), numel(net_folded.Layers));

    fprintf('%-25s %12s %12s %12s\n', 'Layer', 'std', 'min', 'max');
    for i = 1:numel(net_folded.Layers)
        lyr = net_folded.Layers(i);
        if isConvLayer(lyr) || isa(lyr, 'nnet.cnn.layer.FullyConnectedLayer')
            mask = strcmp(net_folded.Learnables.Layer, lyr.Name) & ...
                   strcmp(net_folded.Learnables.Parameter, 'Weights');
            if any(mask)
                W = extractdata(net_folded.Learnables.Value{find(mask,1)});
                fprintf('%-25s %12.8f %12.6f %12.6f\n', lyr.Name, std(W(:)), min(W(:)), max(W(:)));
            end
        end
end
end