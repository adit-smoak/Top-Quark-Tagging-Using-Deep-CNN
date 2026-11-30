inputFileTrain = 'jets80000.parquet.gzip';
inputFileVal   = 'valJets10000.parquet.gzip';
inputFileTest  = 'testJets10000.parquet.gzip';

% Normalization statistics are computed on the training set only and reused for validation and testing
[train_dataset, train_labels, norm_params] = training_gen(inputFileTrain);
save('trainData80k.mat', 'train_dataset', 'train_labels', 'norm_params', '-v7.3');

[val_dataset, val_labels] = training_gen(inputFileVal, norm_params);
save('valData.mat', 'val_dataset', 'val_labels', '-v7.3');

[test_dataset, test_labels] = training_gen(inputFileTest, norm_params);
save('testData.mat', 'test_dataset', 'test_labels', '-v7.3');
