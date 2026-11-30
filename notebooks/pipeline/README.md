# Cloud-detection pipeline

The code that produced the benchmark results. For the results themselves see
[`Final_Benchmark.ipynb`](../Final_Benchmark.ipynb); for how the reviewed patches were
built see [`Data_and_Reference_Set.ipynb`](../Data_and_Reference_Set.ipynb). All commands
below run from the repository root.

## Layout

| Path | Role |
|---|---|
| `base.py` | `CloudDetector` interface: `predict(features, valid_mask)` returns a 0/1 mask |
| `methods/` | The classical detectors: `hot.py`, `dark_channel.py`, `hsv_threshold.py`, `hsv_otsu.py` |
| `evaluate_hsv.py` | Shared evaluation code used by every runner: patch loading, scoring (`score_prediction`, `metrics_from_counts`), comparison images. Also runs the two HSV methods |
| `evaluate_hot.py` | Runs HOT, fixed HSV and Otsu HSV on dev and test. With `--calibrate`, runs the fitted clear-sky-line HOT variant instead |
| `evaluate_dark_channel.py` | Dark-channel prior: dev sweep, then one frozen test run |
| `evaluate_pretrained_cloud.py` | SegFormer (CloudSEN12Plus) |
| `evaluate_cloud_adapter_pilot.py` | Cloud-Adapter (HRC_WHU). The filename keeps its original "pilot" name; it now runs the full benchmark |
| `engineered_features.py` | Exploration only (see below); not used by the benchmark |

Only the four classical methods implement `CloudDetector`. The two pretrained models
have their own runners.

## Setup

```bash
python -m pip install -r requirements.txt
python notebooks/prepare_reviewed_eval.py      # builds outputs/reviewed_eval_set/ (dev and test)
```

Every runner reads `outputs/reviewed_eval_set/{dev,test}/` and scores on the pixels the
reviewer labeled 0 or 1; pixels labeled 255 (ignore) are excluded. Pooled metrics sum
the pixel counts over all patches in a split before computing precision, recall, F1
and IoU. Dev is used for threshold selection only; test is run once with the frozen
settings.

## Running the methods

**HOT and the HSV methods.** HOT's threshold is chosen on dev by pooled F1 (swept from
-0.25 to 0.5), then frozen. The HSV methods have no tuned parameters.

```bash
PYTHONPATH=notebooks python -m pipeline.evaluate_hot \
  --eval-root outputs/reviewed_eval_set \
  --out-root outputs/hot_reviewed_benchmark \
  --label-status human_reviewed_single_reviewer
```

**HOT with a fitted clear-sky line.** HOT's haze score is the distance from the clear-sky line in
red-blue space. This variant fits that line (blue = slope x red + intercept) to reviewed-clear dev
pixels, up to 10,000 per patch with seed 42, instead of fixing it at slope 0.5 and intercept 0. The
threshold is then selected on dev as above. The fit is slope 0.756, intercept 0.034, threshold 0.075.
The recipe is from Zahraa Al-Naami's calibration notebook
([`archive/Copy_of_Zahraa_HOT_Baseline_ready.ipynb`](../archive/Copy_of_Zahraa_HOT_Baseline_ready.ipynb)).
It writes a method named `hot_rgb_fitted` and records the fit in `dev/calibration.json`.

```bash
PYTHONPATH=notebooks python -m pipeline.evaluate_hot \
  --eval-root outputs/reviewed_eval_set \
  --out-root outputs/hot_fitted_benchmark \
  --calibrate
```

**Dark-channel prior.** This runner has no command-line entry point; call the functions.
The window size (3, 7, 15, 31) and threshold are chosen on dev, then applied to test.

```bash
PYTHONPATH=notebooks python -c "
from pipeline.evaluate_dark_channel import sweep_dev, evaluate_test
root, out, status = 'outputs/reviewed_eval_set', 'outputs/dark_channel_benchmark', 'human_reviewed_single_reviewer'
config, _ = sweep_dev(root, out, status)
evaluate_test(root, out, status, config['patch_size'], config['threshold'])"
```

**SegFormer** ([Burdenthrive/cloud-detection-segformer-mit_b4-RGB](https://huggingface.co/Burdenthrive/cloud-detection-segformer-mit_b4-RGB),
a 4-class RGB model fine-tuned on Sentinel-2 CloudSEN12Plus). It uses RGB divided by 255,
predicts 512-pixel windows, and sums the thick- and thin-cloud probabilities against a
fixed 0.5 threshold. Cloud shadow counts as non-cloud, to match the binary labels. The
runner downloads the pinned checkpoint (about 738 MB) to the Hugging Face cache and does
not execute code from the Hub.

```bash
PYTHONPATH=notebooks python -m pipeline.evaluate_pretrained_cloud \
  --eval-root outputs/reviewed_eval_set \
  --out-root outputs/pretrained_cloud_benchmark \
  --split both
```

**Cloud-Adapter** ([checkpoint](https://huggingface.co/XavierJiezou/cloud-adapter-models), binary
HRC_WHU). It needs the official custom MMSegmentation code, compiled MMCV operators and a
GPU, so it runs in its own environment, set up by
[`Cloud_Adapter_HRC_WHU_benchmark.ipynb`](../Cloud_Adapter_HRC_WHU_benchmark.ipynb) (Colab).
Each 1024 x 1024 patch is split into sixteen native-resolution 256 x 256 crops to match
the checkpoint's training size. The runner overrides the published 512-pixel inference
config to 256, which the checkpoint's learned position embeddings require, and passes
uint8 BGR through MMSegmentation's own mean/std preprocessing, not the demo's per-image
min-max scaling. The checkpoint (about 1.32 GB) and the Cloud-Adapter code are pinned to
fixed revisions in the notebook. On Apple MPS it needs `PYTORCH_ENABLE_MPS_FALLBACK=1`.
`--pilot` limits the run to the original three dev patches.

## Outputs

Each runner writes, for each split, `metrics_per_image.csv` (tp/fp/fn/tn and metrics per
patch, with `predict_seconds`), `metrics_summary.csv` (pooled), and per-patch masks and
comparison images. Dev runs also save the selected configuration and the sweep tables;
the pretrained runners save `run_metadata.json` with the model revision and device.
The CSV and JSON files are tracked in git. Which mask and comparison images are tracked
varies by folder (see `.gitignore`), so re-running a runner regenerates any that are missing.

## Feature engineering for exploration

`engineered_features.py` builds the seven-channel features (R, G, B, brightness,
saturation, NIR, NDVI) for the nine Helene tiles that the exploratory analysis in
`Data_and_Reference_Set.ipynb` uses. It is the earlier pipeline (10% bilinear
downsampling, percentile winsorization) and is separate from the reviewed-patch
benchmark above. The benchmark methods get their features from the RGB patches
(`features_from_rgb` in `evaluate_hsv.py`), with the NIR and NDVI channels left as
placeholders.

## Limitations

The reference labels come from a single reviewer, both splits contain only Hurricane
Helene and Brazil Flooding, and there are 15 test patches. See the main README for
results and caveats.
