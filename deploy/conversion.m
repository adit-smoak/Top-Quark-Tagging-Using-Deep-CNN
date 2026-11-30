net_folded = foldBatchNorm(net);

load("testData.mat");
test_dataset = single(test_dataset);
numVerify = 100;

imgs_verify = dlarray(test_dataset(:,:,:,1:numVerify), 'SSCB');

% Forward pass through both networks
out_orig   = predict(net,        imgs_verify);   % [numClasses × numVerify]
out_folded = predict(net_folded, imgs_verify);

% Compare raw outputs
max_diff = max(abs(extractdata(out_orig) - extractdata(out_folded)), [], 'all');
fprintf('\n=== BN Folding Verification ===\n');
fprintf('Max output difference : %.2e\n', max_diff);

if max_diff < 1e-3
    fprintf('PASS — Folding is inference-equivalent.\n');
else
    fprintf('WARNING — Difference too large (%.2e). Check preprocessing.\n', max_diff);
    % Do NOT proceed to compile until this passes
end

batchSize  = 100;
numSamples = size(test_dataset, 4);   % 10000
numBatches = ceil(numSamples / batchSize);

preds_orig   = zeros(numSamples, 1);
preds_folded = zeros(numSamples, 1);

fprintf('\nRunning full accuracy check (%d images, batch size %d)...\n', ...
        numSamples, batchSize);

for b = 1:numBatches
    idx_start = (b-1)*batchSize + 1;
    idx_end   = min(b*batchSize, numSamples);

    batch = dlarray(test_dataset(:,:,:,idx_start:idx_end), 'SSCB');

    % Original network
    out_o = extractdata(predict(net, batch));          % [numClasses × batchN]
    [~, preds_orig(idx_start:idx_end)] = max(out_o, [], 1);

    % Folded network
    out_f = extractdata(predict(net_folded, batch));
    [~, preds_folded(idx_start:idx_end)] = max(out_f, [], 1);

    if mod(b, 10) == 0
        fprintf('  Processed %d / %d images...\n', idx_end, numSamples);
    end
end

% Convert labels to double for comparison
labels = double(test_labels);

acc_orig   = sum(preds_orig   == labels) / numSamples * 100;
acc_folded = sum(preds_folded == labels) / numSamples * 100;
acc_drop   = acc_orig - acc_folded;

fprintf('\n=== Accuracy Report ===\n');
fprintf('Original  network accuracy : %.2f%%\n', acc_orig);
fprintf('Folded    network accuracy : %.2f%%\n', acc_folded);
fprintf('Accuracy drop (should be 0): %.4f%%\n', acc_drop);



if max_diff < 1e-3
    fprintf('\n=== Compiling folded network for FPGA ===\n');

    hW_custom = dlhdl.Workflow('Network', net_folded, 'Bitstream', 'zcu102_single');
    compileResult_custom = hW_custom.compile();

    fprintf('\n=== Compile Output ===\n');
    disp(compileResult_custom.resourceTable);

    % Extract metrics for your paper
    convWeights_MB   = compileResult_custom.resourceTable{2,2} / (1024^2);
    fcWeights_MB     = compileResult_custom.resourceTable{4,2} / (1024^2);
    activation_MB    = compileResult_custom.resourceTable{1,2} / (1024^2);
    totalWeights_MB  = convWeights_MB + fcWeights_MB;

    convInstr  = compileResult_custom.resourceTable{3,2};
    fcInstr    = compileResult_custom.resourceTable{5,2};
    schedInstr = compileResult_custom.resourceTable{6,2};
    totalInstr = convInstr + fcInstr + schedInstr;

    % Performance estimates
    hPC = dlhdl.ProcessorConfig('Bitstream', 'zcu102_single');
    perf = hPC.estimatePerformance(net_folded);
    disp(perf);

    fprintf('\n=== Your Custom Model — FPGA Metrics ===\n');
    fprintf('Weight Memory     : %.4f MB\n',    totalWeights_MB);
    fprintf('Activation Memory : %.4f MB\n',    activation_MB);
    fprintf('Total Instructions: %d\n',          totalInstr);
    fprintf('Latency (est.)    : %.4f ms\n',    latency_ms);
    fprintf('Throughput (est.) : %.4f inf/s\n', throughput_fps);
    fprintf('Test Accuracy     : %.2f%%\n',     acc_folded);
else
    fprintf('\nCompilation skipped — fix folding verification first.\n');
end