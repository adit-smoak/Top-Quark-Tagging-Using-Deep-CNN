function [input_image, input_labels, norm_params] = training_gen(file_path, norm_params_in)
    is_train = nargin < 2 || isempty(norm_params_in);
    % file_path = "C:\Users\Adit Shah\Documents\matlab_clean\jets30000.parquet.gzip";
    T_jets = parquetread(file_path);
    T_jets = movevars(T_jets, 'is_signal_new', 'Before', 'E_0');
    T_jets = removevars(T_jets, 'x__index_level_0__');
    T_jets = sortrows(T_jets, 'is_signal_new');
    G = groupsummary(T_jets,'is_signal_new');
    disp(G)
    Jet = T_jets_to_3d_tensor(T_jets);
    
    function y = T_jets_to_3d_tensor(x)
        y = x{:, 2:801}';            
        y = reshape(y, 4, 200, []);  
        y = pagetranspose(y);        
    end
    disp(size(Jet))
    pT  = sqrt(Jet(:,2,:).^2 + Jet(:,3,:).^2);  
    % eta = squeeze(asinh(Jet(:,4,:) ./ (pT + 1e-10)));    
    eta = squeeze(asinh(Jet(:,4,:) ./ pT));    
    phi = squeeze(atan2(Jet(:,3,:), Jet(:,2,:)));        
    pT = squeeze(pT);
    num_jets = size(Jet, 3);
    
    for n = 1:num_jets
    
        % Center on leading constituent
        eta(:, n) = eta(:, n) - eta(1, n);
        phi(:, n) = phi(:, n) - phi(1, n);
    
        % Rotate so 2nd highest pT constituent lies on positive eta axis
        non_zero_idx = find(pT(:, n) > 0);
        if length(non_zero_idx) >= 2
            idx2 = non_zero_idx(2);
            theta = atan2(phi(idx2, n), eta(idx2, n));
            cos_t = cos(theta);
            sin_t = sin(theta);
    
            % Rotate all constituent coordinates by -theta
            eta_rot =  eta(:, n) * cos_t + phi(:, n) * sin_t;
            phi_rot = -eta(:, n) * sin_t + phi(:, n) * cos_t;
            eta(:, n) = eta_rot;
            phi(:, n) = phi_rot;
    
            % Flip phi so 3rd constituent is above eta axis (phi > 0)
            if length(non_zero_idx) >= 3
                idx3 = non_zero_idx(3);
                if phi(idx3, n) < 0
                    phi(:, n) = -phi(:, n);
                end
            end
        end
    end
    
    Nb = 37;
    Xedges = linspace(-1.6, 1.6, Nb + 1);
    Yedges = linspace(-1.6, 1.6, Nb + 1);
    
    pixel_maps = cell(1, num_jets);
    
    for n = 1:num_jets
        row_idx = discretize(eta(:, n), Xedges);
        col_idx = discretize(phi(:, n), Yedges);
        pixel_map = containers.Map('KeyType', 'char', 'ValueType', 'any');
        num_constituents = 0;
        for i = 1:200
            if Jet(i, 1, n) == 0
                break;
            end
            num_constituents = num_constituents + 1;
        end
        for i = 1:num_constituents
            if pT(i, n) == 0; continue; end 
            r = row_idx(i);
            c = col_idx(i);
            if ~isnan(r) && ~isnan(c)
                key = sprintf('%d,%d', r, c);
                if isKey(pixel_map, key)
                    pixel_map(key) = [pixel_map(key), i];
                else
                    pixel_map(key) = i;
                end
            end
        end
        pixel_maps{n} = pixel_map;
    end
    
    particle_count_ch  = zeros(Nb, Nb, num_jets);
    pT_sum_ch          = zeros(Nb, Nb, num_jets);
    energy_sum_ch      = zeros(Nb, Nb, num_jets);
    avg_energy_ch      = zeros(Nb, Nb, num_jets);
    pT_variance_ch     = zeros(Nb, Nb, num_jets);
    pT_skewness_ch     = zeros(Nb, Nb, num_jets);
    
    for n = 1:num_jets
        map  = pixel_maps{n};
        keys = map.keys;
        for k = 1:length(keys)
            key   = keys{k};
            inds  = map(key);
            parts = sscanf(key, '%d,%d');
            r = parts(1); c = parts(2);
            if r < 1 || r > Nb || c < 1 || c > Nb; continue; end
    
            N_pix = numel(inds);
            particle_count_ch(r, c, n) = N_pix;
    
            pt_vals = zeros(1, N_pix);
            e_vals  = zeros(1, N_pix);
            for i = 1:N_pix
                pt_vals(i) = pT(inds(i), n);
                e_vals(i)  = Jet(inds(i), 1, n);
            end
    
            pT_sum_ch(r, c, n)     = sum(pt_vals);
            energy_sum_ch(r, c, n) = sum(e_vals);
            avg_energy_ch(r, c, n) = mean(e_vals);
    
            if N_pix > 1
                pT_variance_ch(r, c, n) = var(pt_vals);
                pT_skewness_ch(r, c, n) = skewness(pt_vals);
            end
            % single-constituent pixels: variance=0, skewness=0 (default)
        end
    end
    
    % z-score normalization (per pixel, per channel)
    epsilon = 1e-8;
    
    channels = {particle_count_ch, pT_sum_ch, energy_sum_ch, ...
                avg_energy_ch, pT_variance_ch, pT_skewness_ch};
    channels_norm = cell(1, 6);
    if is_train
        ch_mu    = zeros(Nb, Nb, 6);
        ch_sigma = zeros(Nb, Nb, 6);
        for c = 1:6
            ch_mu(:,:,c)    = mean(channels{c}, 3);
            ch_sigma(:,:,c) = std(channels{c}, 0, 3);
        end
    else
        ch_mu    = norm_params_in.channel_mu;
        ch_sigma = norm_params_in.channel_sigma;
    end

    for c = 1:6
        channels_norm{c} = (channels{c} - ch_mu(:,:,c)) ./ ...
                           (ch_sigma(:,:,c) + epsilon);
    end
    
    
    input_image = zeros(Nb, Nb, 6, num_jets);
    for c = 1:6
        input_image(:, :, c, :) = channels_norm{c};
    end
    
    input_labels = T_jets.is_signal_new;

    if is_train
        norm_params.channel_mu    = ch_mu;
        norm_params.channel_sigma = ch_sigma;
    else
        norm_params = norm_params_in;  
    end
end