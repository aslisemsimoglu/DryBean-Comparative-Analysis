# Dry Bean Comparative Analysis

A systematic experimental comparison of Recurrent Neural
Networks (RNNs) and Long Short-Term Memory (LSTM) networks
for multiclass dry bean classification using nearest-neighbor
contextual sequences.

![Python](https://img.shields.io/badge/Python-3.11.5-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11.0-orange)
![CUDA](https://img.shields.io/badge/CUDA-12.8-green)
![Experiments](https://img.shields.io/badge/Experiments-54-blue)
![Tests](https://img.shields.io/badge/Tests-860%20Passed-green)

## Overview

This project investigates the effects of recurrent architecture,
contextual window size, and dropout rate on multiclass
classification performance using the Dry Bean Dataset.

Since the dataset does not contain an inherent temporal
structure, contextual sequences are constructed using
nearest-neighbor relationships in the standardized feature space.

The experimental framework includes data auditing, preprocessing,
contextual sequence construction, model training, performance
evaluation, descriptive statistical analysis, checkpoint
verification, and scientific visualization.

## Experimental Scope

| Component | Quantity |
|---|---:|
| Recurrent architectures | 2 |
| Contextual window sizes | 3 |
| Dropout rates | 3 |
| Random seeds | 3 |
| Unique configurations | 18 |
| Full training experiments | 54 |
| Total training epochs | 2,700 |
| Scientific figures | 109 |
| Figure exports | 327 |
| Automated test cases | 860 |
| Verified model checkpoints | 54 |

## Dataset

The experiments use the Dry Bean Dataset published by
Koklu and Ozkan (2020).

Dataset source:

- [Dry Bean Dataset on Kaggle](https://www.kaggle.com/datasets/muratkokludataset/dry-bean-dataset)

### Dataset Characteristics

| Property | Value |
|---|---:|
| Original observations | 13,611 |
| Duplicate observations removed | 68 |
| Unique observations | 13,543 |
| Numerical features | 16 |
| Target classes | 7 |
| Missing values | 0 |
| Infinite feature values | 0 |

The dataset contains morphological and shape-related features
extracted from images of seven dry bean varieties.

### Class Distribution

| Class | Original | After Deduplication |
|---|---:|---:|
| BARBUNYA | 1,322 | 1,322 |
| BOMBAY | 522 | 522 |
| CALI | 1,630 | 1,630 |
| DERMASON | 3,546 | 3,546 |
| HOROZ | 1,928 | 1,860 |
| SEKER | 2,027 | 2,027 |
| SIRA | 2,636 | 2,636 |
| Total | 13,611 | 13,543 |

![Class distribution](figures/eda/fig01_class_distribution.png)

## Methodology

### Data Preprocessing

The preprocessing pipeline consists of:

1. Dataset integrity and schema validation.
2. Cross-format consistency verification.
3. Duplicate observation removal.
4. Stratified train-validation-test partitioning.
5. Training-only feature standardization.
6. Numerical class encoding.
7. Partition isolation and coverage verification.

The same data partition is maintained across all experiments
to support controlled configuration comparisons.

| Partition | Ratio | Observations |
|---|---:|---:|
| Training | 70% | 9,479 |
| Validation | 10% | 1,355 |
| Test | 20% | 2,709 |
| Total | 100% | 13,543 |

The StandardScaler is fitted exclusively on the training
partition and subsequently applied to the validation and
test partitions.

### Nearest-Neighbor Contextual Windowing

The Dry Bean Dataset is tabular rather than sequential.
Consequently, conventional temporal sliding windows are
not directly applicable.

For each target observation, a contextual sequence of length W
is constructed from its W-1 nearest training observations
and the target observation itself.

Neighbor selection follows these constraints:

- Euclidean distance in standardized feature space.
- Training partition as the exclusive reference pool.
- No class labels used during neighbor selection.
- Self-exclusion for training observations.
- Context observations ordered from farthest to nearest.
- Target observation positioned at the end of the sequence.

The resulting model input has shape:

    [batch_size, window_size, 16]

The contextual sequence is an artificial representation of
feature-space proximity rather than a temporal sequence.

## Model Architectures

Two recurrent classification architectures are evaluated.

### Recurrent Neural Network

    Input Sequence
          |
    Vanilla RNN (128 hidden units, tanh)
          |
    Final Hidden State
          |
    Dropout
          |
    Linear Classification Layer
          |
    7 Class Logits

Trainable parameters: 19,591.

### Long Short-Term Memory

    Input Sequence
          |
    LSTM (128 hidden units)
          |
    Final Hidden State
          |
    Dropout
          |
    Linear Classification Layer
          |
    7 Class Logits

Trainable parameters: 75,655.

Both architectures use a single recurrent layer.
Dropout is explicitly applied to the final hidden-state
representation before the classification layer.

## Experimental Configuration

A full factorial experimental design is employed.

| Hyperparameter | Value |
|---|---|
| Architecture | RNN, LSTM |
| Window size | 20, 30, 90 |
| Dropout rate | 0.05, 0.20, 0.50 |
| Random seed | 42, 101, 202 |
| Hidden size | 128 |
| Recurrent layers | 1 |
| Input features | 16 |
| Output classes | 7 |
| Epochs | 50 |
| Batch size | 128 |
| Learning rate | 0.001 |
| Optimizer | Adam |
| Loss function | CrossEntropyLoss |
| Gradient clipping norm | 1.0 |
| Split random state | 42 |
| Training device | CUDA |
| Checkpoint criterion | Validation Macro F1 |

The experimental design contains:

    2 architectures x 3 window sizes x
    3 dropout rates x 3 random seeds = 54 experiments

The configuration file is available at:

[configs/experiment.yaml](configs/experiment.yaml)

## Evaluation Metrics

Classification performance is evaluated using:

- Accuracy
- Balanced accuracy
- Macro precision
- Macro recall
- Macro F1-score
- Weighted F1-score
- Macro one-vs-rest ROC-AUC

Computational efficiency is evaluated using training time,
trainable parameter count, and peak CUDA tensor memory
allocated by PyTorch.

Model checkpoints are selected exclusively according to
validation macro F1-score.

## Experimental Results

### Architecture-Level Comparison

Results are aggregated across 27 experiments per architecture.

| Metric | RNN | LSTM |
|---|---:|---:|
| Test Accuracy (%) | 91.734 | 91.600 |
| Test Macro F1 (%) | 92.864 | 92.772 |
| Trainable Parameters | 19,591 | 75,655 |
| Mean Training Time (s) | 27.029 | 26.851 |
| Mean Peak GPU Memory (MiB) | 78.301 | 114.143 |

The RNN architecture achieves comparable classification
performance while requiring approximately 74.10% fewer
trainable parameters than the LSTM architecture.

These differences are descriptive and do not establish
statistical superiority.

![Architecture comparison](figures/architecture_comparison/fig01_architecture_performance.png)

### Validation-Selected Configuration

The highest mean validation macro F1-score is obtained by
the following configuration:

| Parameter | Value |
|---|---|
| Architecture | RNN |
| Window size | 20 |
| Dropout rate | 0.50 |
| Number of runs | 3 |

| Metric | Mean | Standard Deviation |
|---|---:|---:|
| Validation Macro F1 (%) | 95.667 | 0.222 |
| Test Accuracy (%) | 91.707 | 0.077 |
| Test Macro F1 (%) | 92.862 | 0.095 |
| Test ROC-AUC | 0.994456 | - |
| Training Time (s) | 19.904 | - |
| Peak GPU Memory (MiB) | 49.142 | - |

The selected configuration is determined using validation
performance rather than test-set performance.

![Confusion matrix](figures/confusion_matrices/rnn_w20_d50_confusion_matrix.png)

### Computational Efficiency

![Model efficiency](figures/computational_efficiency/fig11_model_efficiency.png)

The RNN architecture provides a substantial reduction in
parameter count and peak allocated GPU memory without a
substantial reduction in classification performance.

No meaningful training-speed advantage is established by
the observed average training times.

### Complete Results

Detailed experimental results are available in:

- [Experiment metrics](results/metrics/)
- [Training histories](results/training_history/)
- [Test predictions](results/predictions/)
- [Statistical analysis](results/statistical_analysis/)
- [Class-level analysis](results/class_analysis/)
- [Checkpoint verification](results/checkpoint_verification/)

## Scientific Visualizations

The project contains 109 distinct scientific figures,
exported in PNG, PDF, and SVG formats.

| Visualization Category | Figures |
|---|---:|
| Exploratory data analysis | 7 |
| Training curves | 54 |
| Comparative analysis | 10 |
| Confusion matrices | 18 |
| ROC curves | 18 |
| Selected configuration class analysis | 1 |
| Computational efficiency | 1 |
| Total | 109 |

All visualizations are available in the
[figures directory](figures/).

## Verification and Testing

The experimental pipeline includes automated unit and
integration tests covering model behavior, dataset integrity,
preprocessing, contextual window construction, evaluation
metrics, and experiment artifacts.

| Test Module | Passed Tests |
|---|---:|
| Model architectures | 36 |
| Dataset loading | 10 |
| Contextual windowing | 23 |
| PyTorch dataset | 21 |
| Preprocessing | 37 |
| Evaluation metrics | 26 |
| Experiment artifacts | 707 |
| Total | 860 |

All 860 test cases passed in the original experimental
environment.

### Checkpoint Verification

All 54 trained model checkpoints were reloaded and evaluated
against the validation and test partitions.

| Verification Component | Result |
|---|---:|
| Verified checkpoints | 54 |
| Validation sample evaluations | 73,170 |
| Test sample evaluations | 146,286 |
| Total sample evaluations | 219,456 |
| Predicted-class mismatches | 0 |

Checkpoint verification establishes consistency between
saved model weights and recorded evaluation outputs.

It does not establish bitwise deterministic retraining.

## Experimental Environment

| Component | Specification |
|---|---|
| Operating system | Windows |
| Python | 3.11.5 |
| PyTorch | 2.11.0+cu128 |
| CUDA runtime | 12.8 |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU |
| GPU memory | 6 GB |
| NumPy | 2.4.6 |
| pandas | 3.1.2 |
| scikit-learn | 1.9.1 |
| Matplotlib | 3.11.2 |
| pytest | 9.2.0 |

The original environment dependencies are recorded in
[requirements-lock.txt](requirements-lock.txt).

## Installation

Clone the repository:

```bash
git clone https://github.com/aslisemsimoglu/DryBean-Comparative-Analysis.git
cd DryBean-Comparative-Analysis
```

Create a Python 3.11 virtual environment:

```powershell
python -m venv .venv_clean
.\.venv_clean\Scripts\Activate.ps1
```

Install the recorded dependencies using the PyTorch CUDA
12.8 package index in addition to the default package index:

```bash
python -m pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

Verify the environment:

```bash
python -m pip check
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

Full experiment reproduction requires a compatible NVIDIA
GPU and CUDA-enabled PyTorch installation.

## Dataset Preparation

Download the dataset from its Kaggle source and extract
the original files into the following directory structure:

```text
data/
└── raw/
    └── Dry_Bean_Dataset/
        ├── Dry_Bean_Dataset.xlsx
        ├── Dry_Bean_Dataset.arff
        └── Dry_Bean_Dataset_Citation_Request.txt
```

The dataset loader verifies the expected Excel file
against its recorded SHA-256 checksum.

Expected SHA-256:

```text
8cde5fe95c644a7809b7113f88c41ea9c141f8572859b3accc37df0acc6e4b56
```

Raw and processed dataset files are excluded from version
control.

## Reproducing the Experiments

Execute the following commands from the repository root.

### Data Audit and Preparation

```bash
python scripts/01_dataset_audit.py
python scripts/02_exploratory_analysis.py
python scripts/03_prepare_dataset.py
python scripts/04_prepare_windows.py
python scripts/05_validate_models.py
```

### Full Experimental Execution

```bash
python scripts/07_run_experiments.py
```

The experiment runner manages the complete factorial
configuration inventory and invokes the individual
experiment training script.

### Result Analysis and Verification

```bash
python scripts/08_audit_results.py
python scripts/09_statistical_analysis.py
python scripts/10_verify_checkpoints.py
```

### Scientific Visualization

```bash
python scripts/11_plot_training_curves.py
python scripts/12_plot_comparative_results.py
python scripts/13_plot_classification_results.py
python scripts/14_plot_model_efficiency.py
```

### Automated Testing

Dataset-independent unit tests:

```bash
python -m pytest tests/test_models.py tests/test_windowing.py tests/test_dataset.py tests/test_metrics.py -q
```

Complete unit and integration test suite:

```bash
python -m pytest tests/ -q
```

The complete test suite requires the original dataset,
processed partitions, completed experiment artifacts,
model checkpoints, and execution logs.

Model checkpoints, execution logs, and processed datasets
are generated locally and are not distributed through
the repository.

## Repository Structure

```text
DryBean-Comparative-Analysis/
├── configs/
│   └── experiment.yaml
├── data/                       # Generated locally
├── figures/
├── logs/                       # Generated locally
├── models/                     # Generated locally
├── results/
├── scripts/
│   ├── 01_dataset_audit.py
│   ├── 02_exploratory_analysis.py
│   ├── 03_prepare_dataset.py
│   ├── 04_prepare_windows.py
│   ├── 05_validate_models.py
│   ├── 06_train_experiment.py
│   ├── 07_run_experiments.py
│   ├── 08_audit_results.py
│   ├── 09_statistical_analysis.py
│   ├── 10_verify_checkpoints.py
│   ├── 11_plot_training_curves.py
│   ├── 12_plot_comparative_results.py
│   ├── 13_plot_classification_results.py
│   └── 14_plot_model_efficiency.py
├── src/
│   ├── models/
│   │   ├── factory.py
│   │   ├── lstm.py
│   │   └── rnn.py
│   ├── data_loader.py
│   ├── dataset.py
│   ├── metrics.py
│   ├── preprocessing.py
│   ├── trainer.py
│   ├── visualization.py
│   └── windowing.py
├── tests/
├── .gitignore
├── requirements-lock.txt
└── README.md
```

## Limitations

- The dataset does not contain an inherent temporal structure.
  Contextual sequences represent feature-space proximity.

- All experiments use a single fixed stratified data partition.
  Different training seeds do not constitute independent
  dataset partitions.

- The statistical analysis is descriptive. Statistical
  significance is not established.

- No context-free baseline is included. Consequently, the
  isolated contribution of contextual windowing cannot
  be quantified.

- CUDA execution is not guaranteed to be bitwise deterministic
  across independent training executions or hardware platforms.

- Computational measurements depend on the experimental
  hardware, software environment, and runtime conditions.

## Dataset Citation

Koklu, M., & Ozkan, I. A. (2020). Multiclass classification
of dry beans using computer vision and machine learning
techniques. Computers and Electronics in Agriculture,
174, 105507.

https://doi.org/10.1016/j.compag.2020.105507

```bibtex
@article{koklu2020multiclass,
  title={Multiclass classification of dry beans using
         computer vision and machine learning techniques},
  author={Koklu, Murat and Ozkan, Ilker Ali},
  journal={Computers and Electronics in Agriculture},
  volume={174},
  pages={105507},
  year={2020},
  doi={10.1016/j.compag.2020.105507}
}
```

## Author

Aslı Şemşimoğlu

Computer Engineering

[GitHub Profile](https://github.com/aslisemsimoglu)