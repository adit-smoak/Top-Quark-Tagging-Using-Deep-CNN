# Top Quark Classification using Deep Learning

A deep CNN-based solution for real-time classification of particle jets into **standard background** or **top quark**, using custom convolutional blocks in **MATLAB Deep Network Designer**.

## Project Overview

This project applies modern deep learning techniques to high-energy particle data to solve the classification problem. The network processes **multi-channel jet images**, which essentially represent various statistical metrics. The multiple pixel-level channels are described in great detail in the [paper](elsevier_paper_first_version.pdf).

The goal is to enable fast and reliable filtering of collision data streams, potentially applicable to particle detectors like the LHC or the high-luminosity upgrade at CERN.

[Paper (First Draft)](elsevier_paper_first_version.pdf)

## Dataset

Link to the dataset: [CERN's Zenodo Dataset](https://zenodo.org/records/2603256#.Y20xysvMLmE)  
The dataset consists of particle data (Energy, Momentum_X, Momentum_Y, Momentum_Z) for 200 constituents per Jet (if fewer were recorded, the remaining columns are 0 padded)


### To use the dataset:

Use this code to extract data into parquet files and compress them into gzip:

```python
import pandas as pd
df = pd.read_hdf('train.h5', 'table').sample(n = 80000)   # Change the number of samples if required
df.to_parquet('jets80000.parquet.gzip', compression = 'gzip')
pd.read_hdf('val.h5', 'table').sample(n = 10000).to_parquet('valJets10000.parquet.gzip', compression = 'gzip')
pd.read_hdf('test.h5', 'table').sample(n = 10000).to_parquet('testJets10000.parquet.gzip', compression = 'gzip')

```
Use the generated files in `gen_dataset.m` (which calls `training_gen.m`) and the images will be generated and saved for training, testing, and validation.

## Network Architecture
The network utilizes **aggregated residual transformations** coupled with **Squeeze and Excite (SE)** Blocks.  
Using Aggregated Residual transformations over the standard residual additions has been proven to be more effective due to the use of **grouped convolution** layers, where channels are divided into different convolution blocks and each block extracts features better than one block extracting over all the channels.  
Another issue observed in almost all Convolutional Networks is that as the depth increases, usually the spatial dimensions of the image decrease and the number of channels increase. This calls the need for channel-level attention blocks, which calculate the "importance" of each channel in deciding the final output and assign weights to each channel; hence, I used Squeeze-and-Excite blocks after major grouped convolution blocks to amplify important channels and reduce the impact of insignificant channels on the output.  

  
Link to the **complete** architecture of the network: [Architecture Flowchart on Miro](https://miro.com/app/board/uXjVJckxRRw=/?share_link_id=381620801824).  

  
One of the blocks of the architecture is shown, which contains a residual network connection, the Grouped Convolution Block, and the SE Block
![MATLAB AI - Frame 1](https://github.com/user-attachments/assets/a1c00e79-5b14-4fb9-9662-a46f8dd4989e)


The entire CNN is built using **MATLAB's Deep Network Designer** for fast prototyping and testing.

## Key Hyperparameters for training with 80k images
 
| Hyperparameter        | Value       | Reason                                         |
|------------------------|------------|------------------------------------------------|
| Initial Learn Rate     | 3e-4       | Reduces the risk of overshooting the optimal solution.            |
| Learn Rate Schedule    | Piecewise  | Allows controlled learning rate decay.         |
| Learn Rate Decay       | 0.5        | Multiplies learning rate by 0.5 at each decay step. |
| Learn Rate Drop Period | 8 epochs   | Reduces LR after every 8 epochs.               |
| L2 Regularization      | 1e-3       | Prevents overfitting by penalizing large weights. |
| Batch Size             | 64         | Balanced between training speed and VRAM limits. |
| Max Epochs             | 30         | Total number of passes over the training data. |
| Optimizer              | Adam       | Efficient and adaptive learning optimization.  |
| Shuffle Data           | Every epoch | Prevents the network from learning the order of the samples. |
| Validation Frequency   | Every 100 iterations | Tracks validation accuracy and loss during training. |


## Performance

- Achieved **90.01% testing accuracy** and a **ROC-AUC of 0.9626** using 80k training samples (10k validation, 10k testing).
- Achieved a background rejection factor of **281.3 at 30% signal efficiency**, outperforming all baselines.
- Uses **93% fewer parameters** than SE-ResNeXt-50 (1.6M vs. 26.9M learnables).

| Model          | Accuracy (%) | ROC-AUC | Learnables |
|----------------|--------------|---------|------------|
| ResNet-50      | 90.12        | 0.9608  | 23.5M      |
| ResNeXt-50     | 89.76        | 0.9608  | 23M        |
| SE-ResNet-50   | 89.80        | 0.9591  | 26.1M      |
| SE-ResNeXt-50  | 89.96        | 0.9637  | 26.9M      |
| **Ours**       | **90.01**    | 0.9626  | **1.6M**   |

  Accuracy and Loss Curves
<img width="1336" height="664" alt="best_res" src="https://github.com/user-attachments/assets/69a98fa2-5b34-4d27-ae11-994f368eb956" />
<img width="720" height="477" alt="image" src="https://github.com/user-attachments/assets/757a8067-4a93-4a6f-9d6e-4637a6a0be75" />
<img width="722" height="486" alt="image" src="https://github.com/user-attachments/assets/fcfce6da-407c-481a-825c-dbabde54161d" />


- Suitable for **real-time event filtering** in experimental setups.

## Deployment on FPGA
The models were deployed on a **Xilinx ZCU102** board using MATLAB's **Deep Learning HDL Toolbox** (INT8 precision, 200 MHz target clock).

| Metric                 | Our Model | SE-ResNeXt-50 |
|------------------------|-----------|---------------|
| Latency per Inference  | 0.158 s   | 2.488 s       |
| Throughput             | 6.32 fps  | 0.40 fps      |
| Energy per Inference   | 506.5 mJ  | 7963.2 mJ     |
| Throughput/W           | 1.97 fps/W | 0.13 fps/W   |

Power was estimated at 3.2 W using Xilinx Power Estimator. The full comparison across all five models is in the paper.

## Folder Structure 
<pre>
├── checkpoints/                              # Last 3 training checkpoints (90k jets)
    ├── net_checkpoint__*.mat                 # checkpoint files saved during training
    ├── note.txt                              # hyperparameters used to produce these checkpoints
├── datasets/                                 # Contains Google Drive link for ready-to-use datasets
    ├── note.md                               # link to preprocessed datasets and the trained model
├── deploy/                                   # Codes to prepare, export, and benchmark the trained models
    ├── conversion.m                          # folds BatchNorm and verifies folded vs. original network outputs
    ├── foldBatchNorm.m                       # function to fold BatchNorm layers into preceding convolution weights
    ├── insertIdentityConvBeforeReLU.m        # function to insert identity convolutions before ReLUs not fed by a convolution
    ├── exportNetworkForKeras.m               # function to export layer definitions and weights for rebuilding in Keras
    ├── exportmodeltoonnx.m                   # exports the trained models to ONNX
    ├── timing.mlx                            # CPU / GPU inference benchmarking of all 5 models
├── image_generation/                         # Contains files to generate images, train, and test the models
    ├── gen_dataset.m                         # run this with parquet files downloaded and in the same directory (calls training_gen.m)
    ├── training_gen.m                        # function to convert parquet jet data into image tensors and normalize them
    ├── visualize_averaged.m                  # see how all the same kind of jets accumulated together would look like
    ├── visualize_jet.m                       # see individual jets
    ├── resnet_training_script.mlx            # script to train ResNet-50
    ├── resnext50_training_script.mlx         # script to train ResNeXt-50
    ├── SEResNet50_training_script.mlx        # script to train SE-ResNet-50
    ├── SEResNeXt50_training_script.mlx       # script to train SE-ResNeXt-50
    ├── testingScript.mlx                     # script to evaluate the models and export figures
├── model/                                    # Network definitions generated with Deep Network Designer
    ├── mymodel.mlx                           # custom architecture
    ├── resnet50.mlx                          # ResNet-50
    ├── resnext50.mlx                         # ResNeXt-50
    ├── se_resnet_50.mlx                      # SE-ResNet-50
    ├── se_resnext_50.mlx                     # SE-ResNeXt-50
├── elsevier_paper_first_version.pdf          # first draft of the paper
├── LICENSE
├── README.md
</pre>
