# Context-Aware Dynamic Graph Transformer With Multi-Scale Reasoning for Traffic Forecasting

Official implementation and experimental resources for the paper **“Context-Aware Dynamic Graph Transformer With Multi-Scale Reasoning for Traffic Forecasting.”**

## Overview

CAGTR is a spatio-temporal traffic forecasting architecture designed to learn context-informed spatial relationships and temporal patterns at multiple scales. It consists of five main components:

1. **Context-Aware Dynamic Graph Construction (CADGC):** constructs an adaptive spatial graph by combining traffic context, node embeddings, dynamic attention scores, and Top-\(k\) selection.
2. **Spatial Graph Transformer (SGT):** uses graph-aware multi-head attention to learn spatial dependencies while incorporating the constructed adjacency matrix.
3. **Multi-Scale Temporal Reasoning (MSTR):** extracts temporal features using parallel dilated convolution branches with different receptive fields, followed by scale weighting and fusion.
4. **Spatio-Temporal Interaction Module (STIM):** exchanges information between spatial and temporal representations through bidirectional cross-attention and adaptive gating.
5. **Prediction Head:** aggregates temporal information and projects the learned representation to the required forecasting horizon.

## Architecture

![CAGTR architecture](CAGTR_Architecture.png)

## Input and Output

The model takes historical multivariate traffic observations:

\[
\mathbf{X} \in \mathbb{R}^{B \times T_{\mathrm{in}} \times N \times F},
\]

where \(B\) is the batch size, \(T_{\mathrm{in}}\) is the input sequence length, \(N\) is the number of traffic sensors or graph nodes, and \(F\) is the number of input features.

The model produces multi-step traffic predictions:

\[
\hat{\mathbf{Y}} \in \mathbb{R}^{B \times T_{\mathrm{out}} \times N \times F_{\mathrm{out}}}.
\]

The reported configuration uses 12 input time steps and a 12-step prediction horizon. For datasets sampled at five-minute intervals, this represents one hour of historical observations and a one-hour forecast horizon.

## Datasets

The experimental evaluation considers:

- METR-LA
- PEMS-BAY
- PEMS04
- PEMS07
- PalemTraffic

Dataset preprocessing, chronological partitioning, and normalization should follow the protocol described in the paper and the dataset-specific documentation.

## Evaluation Metrics

- **MAE:** Mean Absolute Error
- **RMSE:** Root Mean Squared Error
- **MAPE:** Mean Absolute Percentage Error

Lower values indicate better forecasting performance.

## Requirements

The implementation is based on **Python** and **PyTorch** and uses CUDA-enabled GPU support. The reported experiments were conducted on an NVIDIA GeForce RTX 2050 GPU.

Install the dependencies listed in the project environment file:

```bash
pip install -r requirements.txt
```

Use a PyTorch build compatible with your Python version and CUDA environment.

## Installation

Clone the repository:

```bash
git clone <REPOSITORY_URL>
cd <REPOSITORY_DIRECTORY>
```

Create and activate a virtual environment (recommended):

```bash
python -m venv .venv
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Windows:

```powershell
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running Experiments

Place the datasets in the directory structure expected by the data loader. Configure the dataset, input length, prediction horizon, model parameters, training settings, and random seed using the project's configuration files or command-line arguments.

The reported experimental configuration includes:

| Setting | Value |
|---|---:|
| Input length (\(T_{\mathrm{in}}\)) | 12 time steps |
| Prediction horizon (\(T_{\mathrm{out}}\)) | 12 time steps |
| Optimizer | Adam |
| Checkpoint selection | Best validation performance |
| Overfitting control | Early stopping |
| Evaluation metrics | MAE, RMSE, MAPE |
| Reported GPU | NVIDIA GeForce RTX 2050 |

**Training and evaluation commands:** Replace the placeholders below with the actual entry-point scripts and arguments in the repository.

```bash
python <training_script>.py --config <configuration_file>
python <evaluation_script>.py --config <configuration_file> --checkpoint <checkpoint_path>
```

For exact reproduction, the experiment configuration must also specify batch size, learning rate, weight decay, maximum epochs, early-stopping patience, hidden dimension, number of attention heads, convolution channels, Top-\(k\), and random seeds. Use the values reported in the paper.

## Reproducibility

To support reproducible comparisons:

- Use the same training, validation, and test partitions as the paper.
- Keep input length and prediction horizon consistent across models.
- Use the documented model and optimization hyperparameters.
- Set and record random seeds for each run.
- Select checkpoints using validation performance and report final metrics on the test set.
- Record software versions, CUDA version, and GPU information.

## Baseline Models

CAGTR is evaluated against the following traffic forecasting models:

- STGCN
- DCRNN
- Graph WaveNet
- AGCRN
- MTGNN
- ASTGCN
- PDFormer
- STAEformer
- STGCNFormer
- DLinear
- M3-Net
- TGLRN
- HTVGNN

## Suggested Repository Structure

Adjust this structure to match the actual source code:

```text
CAGTR/
├── README.md
├── CAGTR_Architecture.png
├── requirements.txt
├── configs/
├── data/
├── models/
│   ├── cadgc.py
│   ├── sgt.py
│   ├── mstr.py
│   ├── stim.py
│   └── prediction_head.py
├── scripts/
│   ├── train.py
│   └── evaluate.py
├── checkpoints/
└── results/
```

## Citation

If you use this implementation in your research, please cite the associated paper:

```bibtex
@article{CAGTR,
  title   = {Context-Aware Dynamic Graph Transformer With Multi-Scale Reasoning for Traffic Forecasting},
  author  = {<Authors>},
  journal = {<Journal or Conference>},
  year    = {<Year>},
  doi     = {<DOI>}
}
```

Replace the placeholder bibliographic fields with the final publication information.

## License

Add the repository license here. Until a license is specified, reuse and redistribution permissions are not explicitly granted.
