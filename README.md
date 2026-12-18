<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="figs/PRISM-OnDark.svg">
    <source media="(prefers-color-scheme: light)" srcset="figs/PRISM-OnLight.svg">
    <img src="figs/PRISM-OnLight.svg" alt="PRISM" width="40%">
  </picture>
</p>

<h2 align="center">
Rethinking Scattered Atmosphere Reconstruction as a Unified Understanding and Restoration Model for Real-world Dehazing
</h2>

<b><p align=center> <a href='https://arxiv.org/abs/2604.07048'><img src='https://img.shields.io/badge/ArXiv-2604.07048-red'></a>
  <a href='https://openreview.net/pdf?id=WY2sSyJM2Y'><img src='https://img.shields.io/badge/NeurIPS%202026-PDF-6842A5' alt='NeurIPS 2026 PDF'></a>
 </p></b>

## 📌 Overview

> 🚀 We now offer an **experimental version of SSDA** designed to reduce GPU memory use and make better use of pseudo-labels. We have not yet validated its effect on dehazing performance in full training runs. We invite you to try it and share your results!

> 😃 PRSIM is a derived version of [CORUN-Colabator](https://github.com/cnyvfang/CORUN-Colabator). Welcome to explore our previous work, and our latest Python implementation of the [FADE metric](https://github.com/cnyvfang/PyFADE) (Welcome to PR or other contributions).


Real-world image dehazing (RID) aims to remove haze-induced degradation from real scenes. This task remains challenging due to non-uniform haze distribution, spatially varying color shifts, and the scarcity of paired real hazy-clean data. In PRISM, we propose Proximal Scattering Atmosphere Reconstruction (PSAR), a physically structured framework that jointly reconstructs the clear scene and scattering variables under the atmospheric scattering model, making the restoration process more interpretable in complex real-world conditions. To bridge the synthetic-to-real gap, we design an online non-uniform haze synthesis pipeline and a Selective Self-Distillation Adaptation (SSDA) scheme for unpaired real-world scenarios, which enables the model to selectively learn from high-quality perceptual targets while leveraging its intrinsic scattering understanding to audit residual haze and guide self-refinement. Experiments on real-world benchmarks demonstrate that PRISM achieves competitive performance on RID tasks.


## 🔥 News

- **2026-12-18:** We have released the code, weights, and results. The code is reorganized for readability based on our experimental code, we welcome any bug reports or reproducibility issues to contact us.
- **2026-09-25:** PRISM has been accepted by NeurIPS 2026! Our code and checkpoints will be released before the conference!
- **2026-04-09:** We release the arXiv version of PRISM and initialize this repository.

## 🎨 Visualization Results

<p align="center">
  <img width="100%" src="figs/vis.jpg">
  </p>

Download [RTTS.zip](https://drive.google.com/uc?export=download&id=1BZz9Eck3cdF7GEl7w1NY68-osDj5pzbG) for the full-resolution dehazing results on RTTS.

## ⚙️ Dependencies and Installation

### 1. Clone the repository and set up the environment

```bash
git clone https://github.com/cnyvfang/PRISM.git
cd PRISM
conda create -n prism python=3.9 -y
conda activate prism
python -m pip install setuptools wheel
python -m pip install -r requirements.txt
```

### 2. Install the modified BasicSR and PRISM

Run both commands from the repository root. Install the local version of BasicSR first.

```bash
python -m pip install --no-deps --no-build-isolation -e ./basicsr_modified
python -m pip install --no-deps --no-build-isolation -e .
```

## 🏃 Training PRISM

We first pretrain PSAR on synthetic haze and then adapt it to real hazy images through Selective Self-Distillation Adaptation (SSDA). To use the pretrained model directly, skip to **Inference and Evaluation**. Choose one command per stage. Use `CUDA_VISIBLE_DEVICES` to select the GPUs and set `NPROC_PER_NODE` to the number of GPUs listed.

### 1. Pretrain PSAR on synthetic haze

We use the same pre-trained data as HazeFlow, download [RIDCP500](https://drive.google.com/uc?export=download&id=1qFyNYL7ScbktQuRoAiW19-O8Nw8rSBCD) and extract it into `datasets/`. The default configuration in `options/train_psar.yml` uses clear images from `datasets/RIDCP/rgb_500/` and their inverse-depth maps from `datasets/RIDCP/depth/` to synthesize haze during training.

```bash
# Single GPU
CUDA_VISIBLE_DEVICES=0 NPROC_PER_NODE=1 bash options/train_psar.sh

# Multi-GPU (8 GPUs)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NPROC_PER_NODE=8 bash options/train_psar.sh
```

### 2. Fine-tune with SSDA on real hazy images

SSDA uses real hazy images without paired clear references. Download the duplicate-removed version of URHI from [Google Drive](https://drive.google.com/file/d/1B29LsNhBWoRHDk2R_cc5nNqcn7c87sg-/view) and extract it into `datasets/`. By default, `dataroot_real` in `options/finetune_ssda.yml` points to `datasets/UnannotatedHazyImages-cleaned/`. Download [PRISM_S1.pth](https://drive.google.com/uc?export=download&id=1YU09dIpD6AWsI6r8uRn8Tdi_HZeQm6ya) and place it in `checkpoints/` to initialize both the teacher and the student. To use your own model from the first stage, set `pretrain_network_g` to the corresponding checkpoint in `experiments/PRISM_S1/models/`.

```bash
# Single GPU
CUDA_VISIBLE_DEVICES=0 NPROC_PER_NODE=1 bash options/finetune_ssda.sh

# Multi-GPU (8 GPUs)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NPROC_PER_NODE=8 bash options/finetune_ssda.sh
```

**The original SSDA implementation remains the default.** We added the optional optimizations after completing the paper. Activation checkpointing reduces the GPU memory required for training at a fixed batch size, allowing larger batches on the same GPU. Batched image quality scoring reduces per-image overhead. By default, the optimized version retries each rejected sample once with a different strong augmentation. This can increase the number of accepted pseudo-labels per batch without relaxing the selection criteria. **We have not yet validated these optimizations in full training experiments.** We invite you to try them and share your results!

**To enable the optimizations**, run one of the commands below or set `train.ssda_optimization.enabled` to `true` in `options/finetune_ssda.yml`. Set `max_retries` to `0` to disable retries.

```bash
# Optimized SSDA on a single GPU
CUDA_VISIBLE_DEVICES=0 NPROC_PER_NODE=1 bash options/finetune_ssda.sh --force_yml train:ssda_optimization:enabled=true

# Optimized SSDA on 8 GPUs
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NPROC_PER_NODE=8 bash options/finetune_ssda.sh --force_yml train:ssda_optimization:enabled=true
```

## 🔎 Inference and Evaluation

### 1. Inference

Download [PRISM_S2.pth](https://drive.google.com/uc?export=download&id=1s_233VtaVAK6spduHL1uDDdapYlauWQd) and place it in `checkpoints/`. Then run the inference script on the folder containing your hazy images.

```bash
bash options/valid_prism.sh /path/to/hazy/images
```

The script saves the restored images as full-resolution PNGs in `results/PRISM_S2/visualization/images/`, preserving the input folder structure.

### 2. Evaluation

The evaluation script uses PyIQA to compute PaQ-2-PiQ, CLIP-IQA, NIMA, MUSIQ, MANIQA and LIQE on the restored images. It reports the mean score and image count for each metric.

```bash
python evaluate.py --input_dirs results/PRISM_S2/visualization/images
```

## 📎 Citation

If you find our work helpful in your research or projects, please cite the following paper(s).

```
@article{fang2026prism,
  title={PRISM: Rethinking Atmospheric Scattering Reconstruction as a Unified Understanding and Restoration Model for Real-world Dehazing},
  author={Fang, Chengyu and He, Chunming and Zhang, Yuelin and Chen, Chubin and Zhu, Chenyang and Wang, Hongqiu and Tang, Longxiang and Li, Xiu and Farsiu, Sina},
  journal={arXiv preprint arXiv:2604.07048},
  year={2026}
}

@inproceedings{fang2026prism,
  title={{PRISM}: Rethinking Atmospheric Scattering Reconstruction as a Unified Understanding and Restoration Model for Real-world Dehazing},
  author={Chengyu Fang and Chunming He and Yuelin Zhang and Chubin Chen and Chenyang Zhu and Hongqiu Wang and Longxiang Tang and Xiu Li and Sina Farsiu},
  booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
  year={2026},
  url={https://openreview.net/forum?id=WY2sSyJM2Y}
}
```


## 💡 Acknowledgements
The codes are based on [BasicSR](https://github.com/XPixelGroup/BasicSR). Please also follow their licenses. Thanks for their awesome works.
