# DSCRMamba

### A Dual-Stream Cross-Resonance Mamba Network for Monocular 3D Human Pose Estimation

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

Official PyTorch implementation of DSCRMamba — **A Dual-Stream Cross-Resonance Mamba Network for Monocular 3D Human Pose Estimation**.

---

### 🛠️ Environment and Dependencies

The project was developed and evaluated with:

- **OS:** Linux
- **GPU:** NVIDIA A100 GPU with 48 GB VRAM

#### Software Dependencies
- **Python:** 3.10
- **PyTorch:** 2.4
- **CUDA:** 12.1

### 📁 Project Structure

```
DSCRMamba/
├── config/
│   ├── h36m/
│   │   ├── DSCRMamba-base.yaml
│   │   ├── DSCRMamba-small.yaml
│   │   └── DSCRMamba-xsmall.yaml
│   └── mpi/
│       ├── DSCRMamba-base.yaml
│       ├── DSCRMamba-small.yaml
│       └── DSCRMamba-xsmall.yaml
├── data/
│   ├── const.py
│   ├── preprocess/
│   │   ├── data_to_npz_3dhp.py
│   │   ├── data_to_npz_3dhp_test.py
│   │   └── h36m.py
│   └── reader/
│       ├── generator_3dhp.py
│       ├── h36m.py
│       └── motion_dataset.py
├── loss/
│   └── pose3d.py
├── model/
│   ├── DSCRMamba.py
│   └── modules/
│       ├── graph.py
│       └── mlp.py
├── utlis/
│   ├── data.py
│   ├── learning.py
│   ├── tools.py
│   └── utils_3dhp.py
├── train.py
├── train_3dhp.py
├── requirements.txt
├── README.md
└── LICENSE
```

### 🚀 Quick Start

#### 1. Clone and Install

```bash
# Clone the repository
git clone https://github.com/aphelius/DSCRMamba.git
cd DSCRMamba

# Install dependencies
pip install -r requirements.txt
```

> **Note:** `mamba-ssm` and `causal-conv1d` require CUDA. If you encounter installation issues, see the [Mamba official repo](https://github.com/state-spaces/mamba) for detailed instructions.

#### 2. Data Preparation

Prepare the Human3.6M or MPI-INF-3DHP dataset and place it under `data/`:

```
data/
├── motion3d/          # 3D motion data
└── motion2d/          # 2D keypoint detections
```

Use the preprocessing scripts in `data/preprocess/` to convert raw data to NPZ format.

#### 3. Training

Train on Human3.6M:

```bash
python train.py --config config/h36m/DSCRMamba-base.yaml --new-checkpoint checkpoint/h36m
```

Train on MPI-INF-3DHP:

```bash
python train_3dhp.py --config config/mpi/DSCRMamba-base.yaml --new-checkpoint checkpoint/mpi
```

#### 4. Evaluation

```bash
python train.py --config config/h36m/DSCRMamba-base.yaml --checkpoint checkpoint/h36m --eval-only
```

### 📊 Model Zoo

Pre-trained models will be released later.