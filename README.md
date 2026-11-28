# Calibrated Evidential Inference Network

CEI-Net is a person re-identification model that combines SOLIDER Swin-B appearance features with relative-depth surface encoding, gallery-based temporal completion, and calibrated reciprocal ranking. When a benchmark supplies no reliable frame times, the model uses static surface matching.

## Results

Reference results for the complete model after reciprocal re-ranking, in percent.

| Dataset | Rank-1 (%) | mAP (%) |
| --- | ---: | ---: |
| Occluded-Duke | 89.60 | 89.10 |
| Occluded-REID | 89.30 | 90.40 |
| P-DukeMTMC-reID | 94.90 | 92.40 |
| Market-1501 | 98.30 | 97.20 |
| Partial-REID (cropped) | 76.67 | 80.24 |
| MSMT17 V1 | 92.60 | 87.10 |

Occluded-REID and Partial-REID reuse the appearance model and calibration fitted on Market-1501. Partial-REID uses cropped partial-body queries. The MSMT17 row uses the 90-epoch checkpoint.

## Installation

Use Linux, Python 3.10, and an NVIDIA CUDA GPU with native BF16 support. The reference PyTorch build uses CUDA 11.8. Allow at least 24 GiB of GPU memory for training and use a larger GPU for the reference Market-1501 batch. Evaluation uses host RAM and disk for features, distances, and the retrieval graph.

```bash
git clone https://github.com/Enhao919/Calibrated-Evidential-Inference-Network.git
cd Calibrated-Evidential-Inference-Network
python -m pip install torch==2.7.1 torchvision==0.22.1 \
  --index-url https://download.pytorch.org/whl/cu118
python -m pip install numpy==1.26.4 scipy==1.15.3 Pillow==11.3.0 PyYAML==6.0.3 \
  opencv-python-headless==4.10.0.84
```

## Reproduction

Follow the [training and evaluation guide](docs/reproduction.md) to prepare all six benchmarks, download the upstream model files, convert the training masks, and run the complete protocol. `reproduce.py train` resumes an interrupted run from its latest saved checkpoint. `reproduce.py evaluate` fits calibration from the training split and writes Rank-1 and mAP before and after re-ranking.

The table records the original experiment measurements. A new run rebuilds appearance checkpoints and calibration from the supplied recipes and upstream models. Training results are sensitive to the inputs, GPU kernels, and batch sizes used for the run.

## Acknowledgments

The appearance backbone is based on [SOLIDER](https://github.com/tinyvision/SOLIDER), the part head and training masks follow [BPBreID](https://github.com/VlSomers/bpbreid), and surface encoding uses [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2). Third-party notices are listed in [NOTICE.md](NOTICE.md).
