## scCPCL
A framework for single-cell multi-omics clustering via cross-modal calibration and positive-pair-enhanced contrastive learning.

## Overview
<img src="https://github.com/LCC-IUAI/scCPCL/image/framework.png" width="800">

## Requirement
- Python --- 3.10.20
- Pytorch --- 2.0.1
- Numpy --- 1.24.4
- Scipy --- 1.15.3
- Sklearn --- 1.7.2
- Munkres --- 1.1.4
- tqdm ---4.67.3

## Installation
#### Clone this repository.
```
git clone https://github.com/LCC-IUAI/scCPCL.git
cd scCPCL
```

#### Install the dependencies.
```
conda create --name sccpcl python=3.10
conda activate sccpcl

pip install -r requirements.txt
```

#### Code structure
- ```data_loader.py```: loads the dataset and construct the cell graph
- ```opt.py```: defines parameters
- ```utils.py```: defines the utility functions
- ```encoder.py```: defines the AE, GAE and q_distribution
- ```ops_loss.py```: defines the Contrastive Learning loss
- ```scCPCL.py```: defines the architecture of the whole network
- ```main.py```: run the model

#### Example command
Take the dataset "PBMC-10k" as an example

- step1: Model pretraining 
```
python main.py --name PBMC-10k --pretrain True
```

- step2: Train the model
```
python main.py --name PBMC-10k
```

#### Quick start
```
python main.py --name dataset
```

