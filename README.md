# LFDF

The official code for the LFDF attack method.

## Requirements

- NVIDIA RTX 3090 GPU
- Python 3.11.0
- PyTorch 2.2.1
- CUDA 11.3

## Datasets

If you want to test the full ImageNet-Compatible dataset, please download the ImageNet-Compatible dataset and then change the corresponding settings in `main.py`.

## Usage

To craft adversarial examples, please run:

```bash
python main.py
```

This codebase is built upon and partially adapted from [DiffAttack](https://github.com/WindVChen/DiffAttack). We thank the original authors for making their code publicly available.

Note: This code is only used for security research, robustness assessment, and defense improvement.

