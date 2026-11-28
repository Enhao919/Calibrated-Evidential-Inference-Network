# Train and evaluate CEI-Net

Run these commands from the repository root after following the [installation instructions](../README.md#installation). Use a single work directory for the six benchmarks so the transfer evaluations and MSMT17 can find the Market-1501 run.

```bash
export DATA=/data/reid
export ASSETS=/data/reid-models
export LABELS=/data/reid-labels
export HEATMAPS=/data/bpbreid-labels
export RUN=/data/cei-net-run
export SOLIDER="$ASSETS/swin_base.pth"
export TEACHER="$ASSETS/swin_base_market.pth"
export DEPTH="$ASSETS/depth_anything_v2_vits.pth"
```

## Datasets

Obtain the releases from the dataset providers and keep their original filenames. The paths below are relative to `$DATA`.

| Dataset and source | Directory | Required layout | Query / gallery |
| --- | --- | --- | ---: |
| [Market-1501](https://zheng-lab-anu.github.io/Project/project_reid.html) | `Market-1501-v15.09.15` | `bounding_box_train`, `query`, `bounding_box_test` | 3,368 / 15,913 |
| [Occluded-Duke](https://github.com/lightas/Occluded-DukeMTMC-Dataset) | `Occluded_Duke` | `bounding_box_train`, `query`, `bounding_box_test` | 2,210 / 17,661 |
| [P-DukeMTMC-reID](https://github.com/tinajia2012/ICME2018_Occluded-Person-Reidentification_datasets) | `P-DukeMTMC-reid` | `train` and `test`, each with `occluded_body_images` and `whole_body_images` | 2,163 / 9,053 |
| [Occluded-REID](https://github.com/tinajia2012/ICME2018_Occluded-Person-Reidentification_datasets) | `Occluded_REID` | `occluded_body_images`, `whole_body_images` | 1,000 / 1,000 |
| [Partial-REID](https://github.com/hh23333/PVPM#dataset-preparation) | `Partial-REID_Dataset` | `partial_body_images`, `whole_body_images` | 300 / 300 |
| [MSMT17 V1](https://www.pkuvmc.com/agreement/RELEASE_AGREEMENT-MSMT17.pdf) | `MSMT17_V1` | `train`, `test`, and `list_train.txt`, `list_val.txt`, `list_query.txt`, `list_gallery.txt` | 11,659 / 82,161 |

For P-Duke, `configs/pduke_time_index.json` provides camera indices and relative frame numbers keyed by the released filenames. Test images without a match remain in the official protocol and receive no temporal adjustment. Market omits PID −1 and retains PID 0 gallery distractors. Market, Occluded-Duke, and MSMT17 exclude same-identity, same-camera gallery samples when computing CMC and mAP.

## Upstream models and masks

Save these upstream files in `$ASSETS` and verify their SHA-256 hashes.

| File | Source | SHA-256 |
| --- | --- | --- |
| `swin_base.pth` | [Generic SOLIDER Swin-B](https://drive.google.com/file/d/1uh7tO34tMf73MJfFqyFEGx42UBktTbZU/view) | `ba234ac5c271614393d4948430d1cea12aa4d79776e96db5276e529e4a8b74c3` |
| `swin_base_market.pth` | [SOLIDER Market-1501 teacher](https://drive.google.com/file/d/1pZ1unW2IwSsqSN2KYHcgBhgjQztQW_fe/view) | `a102e72da88dda5bcec134b3c6ffea265bfb9996cb0c009ab9d8a27744af88e0` |
| `depth_anything_v2_vits.pth` | [Depth Anything V2 Small](https://github.com/DepthAnything/Depth-Anything-V2#pre-trained-models) | `715fade13be8f229f8a70cc02066f656f2423a59effd0579197bbf57860e1378` |

Download the Market-1501 and Occluded-Duke [BPBreID human parsing heatmaps](https://github.com/VlSomers/bpbreid#download-human-parsing-labels). Point `--heatmaps` to the `pifpaf_maskrcnn_filtering` directory whose `bounding_box_train` subdirectory contains the corresponding masks.

```bash
python tools/prepare_parts.py --dataset market \
  --images "$DATA/Market-1501-v15.09.15" --label-root "$LABELS" \
  --heatmaps "$HEATMAPS/Market-1501-v15.09.15/masks/pifpaf_maskrcnn_filtering"

python tools/prepare_parts.py --dataset occluded-duke \
  --images "$DATA/Occluded_Duke" --label-root "$LABELS" \
  --heatmaps "$HEATMAPS/Occluded_Duke/masks/pifpaf_maskrcnn_filtering"
```

## Market-1501, Occluded-Duke, and P-Duke

```bash
python reproduce.py train --dataset market \
  --data-root "$DATA/Market-1501-v15.09.15" --work-dir "$RUN" \
  --parts "$LABELS/Market-1501-v15.09.15/bounding_box_train" \
  --solider "$SOLIDER" --teacher "$TEACHER"

python reproduce.py train --dataset occluded-duke \
  --data-root "$DATA/Occluded_Duke" --work-dir "$RUN" \
  --parts "$LABELS/Occluded_Duke/bounding_box_train" --solider "$SOLIDER"

python reproduce.py train --dataset p-duke \
  --data-root "$DATA/P-DukeMTMC-reid" --work-dir "$RUN"
```

The initialization schedule and final-stage batch sizes are fixed by the reference recipes.

| Dataset | Appearance initialization built by the runner | Final training |
| --- | --- | --- |
| Market-1501 | BPBreID parsing and identity training for 60 epochs with batch 96, then 100 epochs of backbone adaptation with batch 192 | 140 epochs, batch 240, parsing loss 0.35, SOLIDER feature consistency weight 32 |
| Occluded-Duke | BPBreID parsing and identity training for 40 epochs with batch 256 | 100 epochs, batch 192, frozen parser |
| P-DukeMTMC-reID | Market-1501 60-epoch initialization with new identity classifiers | 100 epochs, batch 192, frozen parser |

Repeat a training command with the same inputs and options to resume. `--through` stops at an absolute epoch of the final stage. `--base-batch`, `--adapt-batch`, and `--batch` allow smaller batches on GPUs with less memory. Set them before the first run in a work directory.

Run the complete retrieval protocol on the three supervised benchmarks, then evaluate the two transfer benchmarks using the calibrated Market model.

```bash
evaluate() {
  python reproduce.py evaluate --dataset "$1" --data-root "$DATA/$2" \
    --work-dir "$RUN" --depth-weights "$DEPTH"
}

evaluate market Market-1501-v15.09.15
evaluate occluded-duke Occluded_Duke
evaluate p-duke P-DukeMTMC-reid
evaluate occluded-reid Occluded_REID
evaluate partial-reid Partial-REID_Dataset
```

The evaluator fits camera-time terms, geometric heads, and completion thresholds on the training identities. It writes the calibrated state and `results.json` under `$RUN/results/<dataset>/`. Each result includes unscaled `raw` and `reranked` metrics. Multiply them by 100 for percentages.

## MSMT17 V1

Generate parsing labels with OpenPifPaf 0.13.11 and Detectron2 v0.6. Use a separate Python 3.10 installation with the PyTorch version supported by OpenPifPaf, the [Detectron2 build prerequisites](https://detectron2.readthedocs.io/en/latest/tutorials/install.html), and the CUDA 11.7 toolkit.

```bash
python -m pip install torch==1.13.1 torchvision==0.14.1 \
  --index-url https://download.pytorch.org/whl/cu117
python -m pip install setuptools wheel packaging ninja \
  numpy==1.26.4 opencv-python-headless==4.10.0.84 Pillow==11.3.0 \
  'importlib-metadata!=3.8.0' pysparkling python-json-logger
python -m pip install --no-deps --no-build-isolation openpifpaf==0.13.11
python -m pip install --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git@v0.6'
```

Save both parsing models in `$ASSETS` under their release filenames.

| File | SHA-256 |
| --- | --- |
| [shufflenetv2k16-210820-232500-cocokp-slurm726069-edge513-o10s-7189450a.pkl](https://github.com/openpifpaf/torchhub/releases/download/v0.13/shufflenetv2k16-210820-232500-cocokp-slurm726069-edge513-o10s-7189450a.pkl) | `7189450aa231836a6531285e70b168533d1ed1b52514eeb738cdf499c6d9840a` |
| [model_final_f10217.pkl](https://dl.fbaipublicfiles.com/detectron2/COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x/137849600/model_final_f10217.pkl) | `9a737e290372f1f70994ebcbd89d8004dbb3ae30a605fd915a190fa4a782dd66` |

```bash
REID_LABEL_INPUTS="$DATA" REID_LABEL_OUTPUTS="$LABELS" REID_LABEL_ASSETS="$ASSETS" \
  PYTHONPATH="$PWD/source/msmt17/support/baseline" CUDA_VISIBLE_DEVICES=0 \
  python source/msmt17/label_generation.py run --rank 0 --ranks 1 --batch 8
```

Return to the main Python installation. MSMT17 starts from the full 140-epoch Market model created above. It rebuilds the identity classifiers, trains on the 833 designated fitting identities, and uses the Market teacher with consistency weight 4. The batch is 200 by default and the reference result uses epoch 90.

```bash
python reproduce.py train --dataset msmt17 \
  --data-root "$DATA/MSMT17_V1" --work-dir "$RUN" \
  --parts "$LABELS/MSMT17_V1" --teacher "$TEACHER"

python reproduce.py evaluate --dataset msmt17 \
  --data-root "$DATA/MSMT17_V1" --work-dir "$RUN" \
  --parts "$LABELS/MSMT17_V1" --depth-weights "$DEPTH"
```

The official evaluation uses the released query and gallery lists. It generates depth shards from RGB images, applies the Occluded-Duke scoring recipe with calibration fitted on MSMT17 training identities, and constrains frame-based associations by recording session. Results are written to `$RUN/msmt17/pipeline/runs/01-surface-v4/tests/epoch_090/score.json`.
