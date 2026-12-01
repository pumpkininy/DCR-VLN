<br>
<p align="center">
<h1 align="center"><strong>DCR-VLN: Decision-Conditioned Readout of Persistent Visual Memory for Vision-and-Language Navigation</strong></h1>
  <p align="center">
    Shanghua Xiong<sup>1</sup>&emsp;
    Kang An<sup>1</sup>&emsp;
    Chengju Liu<sup>2</sup>&emsp;
    Mengjiao Shen<sup>1,†</sup>
    <br>
    <sup>1</sup>Shanghai Normal University&emsp;<sup>2</sup>Tongji University
    <br>
    <sup>†</sup>Corresponding author
  </p>
</p>

<div id="top" align="center">

[![benchmark](https://img.shields.io/badge/Benchmark-R2R-2E86C1)](#-data-preparation)
[![backbone](https://img.shields.io/badge/Backbone-GridMM-5C6BC0)](https://github.com/MrZihan/GridMM)
[![python](https://img.shields.io/badge/Python-3.8-3776AB?logo=python&logoColor=white)](#-getting-started)
[![pytorch](https://img.shields.io/badge/PyTorch-1.10.0-EE4C2C?logo=pytorch&logoColor=white)](#-getting-started)

</div>

> [!NOTE]
> This repository currently provides the two modules of DCR-VLN and the R2R evaluation code. Model weights and training code are coming soon.

## 📋 Contents

- [About](#-about)
- [Getting Started](#-getting-started)
- [Data Preparation](#-data-preparation)
- [Evaluation](#-evaluation)
- [Repository Structure](#-repository-structure)
- [Questions or Issues](#-questions-or-issues)

## 🏠 About

Persistent spatial memory lets a vision-and-language navigation (VLN) agent keep everything it has observed, and the agent reads this memory by how well each stored observation matches the instruction. Whether an observation helps the current decision, however, also depends on the stage of the landmark it shows. A landmark that has already been passed, or one that lies further ahead, should not be read in the same way as the landmark the agent is heading for now.

<strong><em>DCR-VLN</em></strong> conditions the memory readout on the current decision. Built on **GridMM**, it adds two lightweight heads to the grid-memory readout: (1) a **landmark relevance** head that estimates how much each instruction landmark matters for the next decision; and (2) **StateTrack**, which follows each landmark through its *Future*, *Active* and *Done* stages and controls how much of the relevance correction enters the readout. Stored observations are never removed, and the correction is added on top of the original GridMM readout.

## 🛠 Getting Started

Our experiments use the following environment:
* Python 3.8.10
* PyTorch 1.10.0
* CUDA 11.3

1. **Prepare a conda environment with `Python 3.8` and install PyTorch**

    ```bash
    conda create -n dcr-vln python=3.8.10 -y
    conda activate dcr-vln
    pip install torch==1.10.0+cu113 -f https://download.pytorch.org/whl/cu113/torch_stable.html
    ```

2. **Install the Matterport3D Simulator**

    Build the simulator in this environment by following the [official instructions](https://github.com/peteanderson80/Matterport3DSimulator), and add it to `PYTHONPATH`:

    ```bash
    export PYTHONPATH=/path/to/Matterport3DSimulator/build${PYTHONPATH:+:$PYTHONPATH}
    ```

3. **Clone this repository and install the dependencies**

    ```bash
    git clone https://github.com/<owner>/DCR-VLN.git
    cd DCR-VLN/03_r2r_evaluation
    pip install -r requirements.txt
    ```

4. **Prepare the evaluation workspace from the official GridMM code**

    ```bash
    git clone https://github.com/MrZihan/GridMM.git GridMM-upstream
    git -C GridMM-upstream checkout --detach 713139f0be045f339bd041a7caefe10b5c4fc6eb
    python prepare_eval.py --upstream GridMM-upstream --work-dir gridmm-eval
    ```

    `prepare_eval.py` verifies the GridMM files and builds a new workspace, `gridmm-eval/`, that includes the two modules of DCR-VLN.

## 📁 Data Preparation

1. **R2R data.** Download the R2R annotations, connectivity graphs and preprocessed features released by [GridMM](https://github.com/MrZihan/GridMM).
2. **BERT configuration.** Download `config.json` of [bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased).

The data folder should follow this structure:

```text
datasets/
└── R2R/
    ├── annotations/
    │   ├── R2R_val_unseen_enc.json
    │   └── R2R_val_seen_enc.json
    ├── connectivity/
    │   ├── scans.txt
    │   ├── 17DRP5sb8fy_connectivity.json
    │   └── ...
    └── features/
        ├── pth_vit_base_patch16_224_imagenet.hdf5
        ├── clip_p32.hdf5
        ├── depth.hdf5
        └── viewpoint_info.json
bert-base/
└── config.json
```

## 🤖 Evaluation

Run the evaluation from `03_r2r_evaluation/` on a single GPU:

```bash
CUDA_VISIBLE_DEVICES=0 python eval_r2r.py \
  --work-dir gridmm-eval --data-root /path/to/datasets \
  --bert-config /path/to/bert-base/config.json \
  --weights /path/to/v1fb_r2r_inference.pt \
  --output val_unseen.json
```

The script reports NE, SR, SPL, nDTW, SDTW and CLS on R2R val-unseen. Add `--split val_seen` to evaluate on val-seen, or `--smoke` to run a quick check on one batch.

## 📂 Repository Structure

```text
DCR-VLN/
├── README.md
├── 01_lsccr/                       # landmark relevance module
│   ├── README.md
│   └── lsccr.py
├── 02_statetrack/                  # StateTrack module
│   ├── README.md
│   └── statetrack.py
└── 03_r2r_evaluation/              # R2R evaluation code
    ├── README.md
    ├── prepare_eval.py             # builds the evaluation workspace
    ├── eval_r2r.py                 # evaluation script
    ├── checkpoint_io.py
    ├── v1fb_inference.patch
    ├── upstream_gridmm_sha256.json
    └── requirements.txt
```

## 💬 Questions or Issues

If you encounter any problems or have questions about DCR-VLN, please feel free to open an issue.
