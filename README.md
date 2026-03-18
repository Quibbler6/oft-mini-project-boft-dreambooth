# BOFT DreamBooth Mini-Project: Parameter-Efficient Finetuning

This repository contains a mini-project focused on **Parameter-Efficient Finetuning (PEFT)** for pretrained foundation models. I utilize **BOFT (Butterfly Orthogonal Finetuning)** to adapt **Stable Diffusion v1.5** for subject-driven image generation (DreamBooth).

## 🚀 Overview

The goal is to teach the model a specific subject (a dog) using a very small dataset while keeping the majority of the model weights frozen. 

- **Base Model:** `runwayml/stable-diffusion-v1-5`
- **PEFT Method:** BOFT (Butterfly Orthogonal Finetuning)
- **Trainable Parameters:** Only **1.35%** (~11.7M of 871M total parameters)
- **Target Module:** UNet (Text Encoder remains frozen)

## 📁 Repository Structure

```text
.
├── assets/                 # Visual results and training curves
│   ├── before_after_grid.png
│   ├── loss_curve.png
│   ├── validation_101.png
│   ├── validation_201.png
│   └── validation_301.png
├── checkpoints/            # Saved BOFT adapter weights
│   └── unet/400/boft_dog/
├── report/                 # Detailed project report
├── scripts/                # Utility and execution scripts
│   ├── infer_base.py       # Inference with original SD v1.5
│   ├── infer_ft.py         # Inference with BOFT adapters
│   ├── make_grid.py        # Script to generate comparison grids
│   └── train_boft.sh       # Main training entry point
└── README.md

