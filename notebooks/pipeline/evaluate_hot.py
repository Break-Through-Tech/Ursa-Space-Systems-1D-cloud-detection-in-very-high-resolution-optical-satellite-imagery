"""Tune the HOT-style RGB threshold on dev, then evaluate frozen settings."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from . import evaluate_hsv as benchmark
from .methods.hot import HOTBaseline


CALIBRATED_NAME = "hot_rgb_fitted"

DEFAULT_THRESHOLDS = tuple(
    round(float(value), 3) for value in np.arange(-0.25, 0.501, 0.025)
)


def sweep_dev(
    eval_root,
    out_root,
    label_status,
    thresholds=DEFAULT_THRESHOLDS,
    slope=0.5,
    intercept=0.0,
):
    """Select HOT threshold by pooled dev F1; does not read test labels."""
    thresholds = tuple(float(value) for value in thresholds)
    if not thresholds or not all(
        math.isfinite(value) and -1 <= value <= 1 for value in thresholds
    ):
        raise ValueError("thresholds must be non-empty values in [-1, 1]")

    image_paths = sorted(
        (Path(eval_root) / "dev" / "images").glob("*.png")
    )
    if not image_paths:
        raise FileNotFoundError("No evaluation PNGs found for dev")

    per_image = []
    for image_path in image_paths:
        rgb, ref, valid, _ = benchmark.load_example(
            eval_root, "dev", image_path
        )
        features = benchmark.features_from_rgb(rgb)
        for threshold in thresholds:
            method = HOTBaseline(threshold, slope, intercept)
            prediction = method.predict(features, valid)
            scores = benchmark.score_prediction(ref, prediction, valid)
            per_image.append({
                "image_id": image_path.stem,
                "label_status": label_status,
                **method.last_thresholds,
                **scores,
            })

    summaries = []
    for threshold in thresholds:
        rows = [row for row in per_image if row["hot_threshold"] == threshold]
        counts = {
            key: sum(row[key] for row in rows)
            for key in ("tp", "fp", "fn", "tn")
        }
        summaries.append({
            "method": "hot_rgb",
            "split": "dev",
            "label_status": label_status,
            "aggregation": "pooled_pixels",
            "n_images": len(rows),
            "hot_threshold": threshold,
            "hot_slope": float(slope),
            "hot_intercept": float(intercept),
            **benchmark.metrics_from_counts(**counts),
        })

    summaries.sort(
        key=lambda row: (
            row["f1"],
            row["iou"],
            row["precision"],
            -row["hot_threshold"],
        ),
        reverse=True,
    )
    best = summaries[0]
    output = Path(out_root) / "dev"
    output.mkdir(parents=True, exist_ok=True)
    for filename, rows in (
        ("threshold_sweep_per_image.csv", per_image),
        ("threshold_sweep_summary.csv", summaries),
    ):
        with (output / filename).open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    config = {
        "threshold": best["hot_threshold"],
        "slope": float(slope),
        "intercept": float(intercept),
        "selected_on": "dev pooled-pixel F1",
        "label_status": label_status,
    }
    (output / "selected_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    return config, summaries


def fit_clear_sky_line(eval_root, max_per_image=10000, seed=42):
    """Fit blue = slope * red + intercept on reviewed-clear dev pixels.

    HOT measures haze as distance from the clear-sky line in red-blue space. This
    fits that line instead of fixing it at slope 0.5, intercept 0. Only dev labels
    are read. The recipe (up to 10,000 clear pixels per dev patch, seed 42) is from
    Zahraa Al-Naami's calibration notebook, archived in notebooks/archive/.
    """
    rng = np.random.default_rng(seed)
    reds, blues = [], []
    for image_path in sorted((Path(eval_root) / "dev" / "images").glob("*.png")):
        mask_path = Path(eval_root) / "dev" / "masks" / f"{image_path.stem}_mask.png"
        rgb = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float64) / 255.0
        labels = np.asarray(Image.open(mask_path))
        clear = np.flatnonzero(labels.ravel() == 0)
        if clear.size == 0:
            continue
        chosen = rng.choice(clear, size=min(max_per_image, clear.size), replace=False)
        pixels = rgb.reshape(-1, 3)[chosen]
        reds.append(pixels[:, 0])
        blues.append(pixels[:, 2])
    if not reds:
        raise ValueError("No reviewed clear pixels found in dev")
    red, blue = np.concatenate(reds), np.concatenate(blues)
    slope, intercept = np.polyfit(red, blue, 1)
    return float(slope), float(intercept), int(red.size)


def run_calibrated_benchmark(eval_root, out_root, label_status):
    """Fit the clear-sky line on dev, select the threshold on dev, then score dev and test."""
    slope, intercept, n_pixels = fit_clear_sky_line(eval_root)
    config, sweep = sweep_dev(
        eval_root, out_root, label_status, slope=slope, intercept=intercept
    )
    calibration = {
        "slope": slope,
        "intercept": intercept,
        "fit_pixels": n_pixels,
        "max_pixels_per_patch": 10000,
        "seed": 42,
        "fit_on": "dev reviewed-clear pixels (label 0)",
    }
    (Path(out_root) / "dev" / "calibration.json").write_text(
        json.dumps(calibration, indent=2) + "\n", encoding="utf-8"
    )
    results = {}
    for split in ("dev", "test"):
        results[split] = benchmark.evaluate(
            eval_root,
            split=split,
            out_root=out_root,
            label_status=label_status,
            hot_threshold=config["threshold"],
            hot_slope=config["slope"],
            hot_intercept=config["intercept"],
            method_names={CALIBRATED_NAME},
            hot_name=CALIBRATED_NAME,
        )
    return config, calibration, sweep, results


def run_benchmark(eval_root, out_root, label_status):
    config, sweep = sweep_dev(eval_root, out_root, label_status)
    dev_rows, dev_summary = benchmark.evaluate(
        eval_root,
        split="dev",
        out_root=out_root,
        label_status=label_status,
        hot_threshold=config["threshold"],
        hot_slope=config["slope"],
        hot_intercept=config["intercept"],
    )
    test_rows, test_summary = benchmark.evaluate(
        eval_root,
        split="test",
        out_root=out_root,
        label_status=label_status,
        hot_threshold=config["threshold"],
        hot_slope=config["slope"],
        hot_intercept=config["intercept"],
    )
    return config, sweep, dev_rows, dev_summary, test_rows, test_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument(
        "--label-status",
        default="human_reviewed_single_reviewer",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Fit the HOT clear-sky line on dev and run only that variant "
             "(method hot_rgb_fitted) instead of the standard methods.",
    )
    args = parser.parse_args()
    if args.calibrate:
        config, calibration, _, results = run_calibrated_benchmark(
            args.eval_root, args.out_root, args.label_status
        )
        print("Clear-sky line:", json.dumps(calibration))
        print("Dev-selected configuration:", json.dumps(config))
        print("Dev summary:", json.dumps(results["dev"][1], indent=2))
        print("Test summary:", json.dumps(results["test"][1], indent=2))
        return
    config, _, _, dev_summary, _, test_summary = run_benchmark(
        args.eval_root, args.out_root, args.label_status
    )
    print("Dev-selected HOT configuration:", json.dumps(config))
    print("Dev summary:", json.dumps(dev_summary, indent=2))
    print("Test summary:", json.dumps(test_summary, indent=2))


if __name__ == "__main__":
    main()
