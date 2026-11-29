"""Engineered per-pixel features for the Hurricane Helene tiles.

Used by the exploratory data analysis in ``Data_and_Reference_Set.ipynb``. This is
the earlier exploration pipeline (10% bilinear downsampling, percentile
winsorization, NIR and an NDVI-style index), separate from the reviewed-patch
benchmark.

``process_tile`` is the Task 4 function from ``archive/Ursa_Space_1D.ipynb``, unchanged
except that the two input files are located by pattern instead of a fixed name
(downloaded copies are named ``<catalog>-visual.tif``, but some shared copies carry
an extra letter, as in ``<catalog>i-visual.tif``). The driver ``build_features``
is the notebook's tile loop with caching added.

Each saved array has shape (H, W, 7), channels in ``FEATURE_NAMES`` order, cropped
to the tile's valid strip. NoData pixels are 0.
"""

import os
import sys
from pathlib import Path

import numpy as np
import rasterio
from matplotlib.colors import rgb_to_hsv
from rasterio.enums import Resampling
from skimage.transform import resize

FEATURE_NAMES = ["Red", "Green", "Blue", "Brightness", "Saturation", "NIR", "NDVI"]

EVENT = "HurricaneHelene-Oct24"
CATALOG_ID = "1030010105AA2600"
TILES = (
    "031313232113", "031313232131", "031313232133",
    "031313233002", "031313233003", "031313233020",
    "031313233021", "031313233022", "031313233023",
)


def _find(tile_path, pattern):
    matches = sorted(Path(tile_path).glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No {pattern} in {tile_path}")
    return str(matches[0])


def process_tile(tile_folder, scene_dir, scale=0.1):
    tile_path = os.path.join(scene_dir, tile_folder)
    visual_path = _find(tile_path, "*-visual.tif")
    ms_path = _find(tile_path, "*-ms.tif")

    # --- Load RGB ---
    with rasterio.open(visual_path) as src:
        out_height = int(src.height * scale)
        out_width = int(src.width * scale)
        num_bands = min(src.count, 3)
        raw_data = src.read(
            list(range(1, num_bands + 1)),
            out_shape=(num_bands, out_height, out_width),
            resampling=Resampling.bilinear
        )
    image_rgb = np.moveaxis(raw_data, 0, -1) if num_bands == 3 else np.repeat(raw_data[0][..., None], 3, axis=-1)

    # --- Crop to valid region ---
    valid_mask = np.any(image_rgb > 0, axis=-1)
    valid_rows, valid_cols = np.where(valid_mask)
    if len(valid_rows) == 0:
        print(f"Skipping {tile_folder}: no valid pixels")
        return None
    row_min, row_max = valid_rows.min(), valid_rows.max()
    col_min, col_max = valid_cols.min(), valid_cols.max()

    cropped_rgb = image_rgb[row_min:row_max+1, col_min:col_max+1]
    cropped_mask = valid_mask[row_min:row_max+1, col_min:col_max+1]

    # --- Normalize RGB ---
    norm_rgb = cropped_rgb.astype(np.float32) / (255.0 if cropped_rgb.max() > 1.0 else 1.0)
    winsorized_rgb = norm_rgb.copy()
    for c in range(3):
        valid_p = norm_rgb[cropped_mask, c]
        if len(valid_p) > 0:
            p_low, p_high = np.percentile(valid_p, (2, 98))
            winsorized_rgb[..., c] = np.clip(norm_rgb[..., c], p_low, p_high)
            denom = p_high - p_low if p_high > p_low else 1e-8
            winsorized_rgb[..., c] = (winsorized_rgb[..., c] - p_low) / denom
    winsorized_rgb[~cropped_mask] = 0
    winsorized_rgb = np.clip(winsorized_rgb, 0, 1)

    # --- HSV features ---
    hsv = rgb_to_hsv(winsorized_rgb)
    brightness = hsv[..., 2]
    saturation = hsv[..., 1]

    # --- NIR ---
    with rasterio.open(ms_path) as src:
        nir1 = src.read(7)
    nir_resized = resize(nir1.astype(np.float32), image_rgb.shape[:2], preserve_range=True, anti_aliasing=True)
    nir_cropped = nir_resized[row_min:row_max+1, col_min:col_max+1]
    valid_nir = nir_cropped[cropped_mask]
    if len(valid_nir) > 0:
        p_low, p_high = np.percentile(valid_nir, (2, 98))
        nir_norm = np.clip(nir_cropped, p_low, p_high)
        nir_norm = (nir_norm - p_low) / (p_high - p_low if p_high > p_low else 1e-8)
    else:
        nir_norm = np.zeros_like(nir_cropped)
    nir_norm[~cropped_mask] = 0

    # --- NDVI ---
    red_channel = winsorized_rgb[..., 0]
    ndvi = (nir_norm - red_channel) / (nir_norm + red_channel + 1e-8)
    ndvi[~cropped_mask] = 0

    # --- Stack features ---
    features = np.stack([
        winsorized_rgb[..., 0],
        winsorized_rgb[..., 1],
        winsorized_rgb[..., 2],
        brightness,
        saturation,
        nir_norm,
        ndvi
    ], axis=-1)

    return features


def build_features(scene_dir, out_dir, tiles=TILES, overwrite=False):
    """Compute and cache features for each tile. Returns the saved .npy paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved, failed = [], []
    for tile_folder in tiles:
        save_path = out_dir / f"engineered_features_{tile_folder}.npy"
        if save_path.exists() and not overwrite:
            saved.append(save_path)
            continue
        print(f"Processing {tile_folder}...")
        try:
            features = process_tile(tile_folder, scene_dir)
        except Exception as e:      # keep going, but report every failure at the end
            print(f"  Failed on {tile_folder}: {e}")
            failed.append(tile_folder)
            continue
        if features is not None:
            np.save(save_path, features)
            print(f"  Saved: {save_path.name}, shape={features.shape}")
            saved.append(save_path)
    if failed:
        raise RuntimeError(f"Feature extraction failed for tiles: {failed}")
    return saved


def ensure_helene_features(repo_root, overwrite=False):
    """Make sure the Helene tiles and their features exist; return (feature_dir, scene_dir).

    Downloads the visual and multispectral tiles with ``download_tiles.py`` if any
    are missing (about 240 MB for the visual files; the multispectral files are
    larger). Features are cached under ``outputs/engineered_features/``.
    """
    repo_root = Path(repo_root)
    scene_dir = repo_root / "data" / EVENT / CATALOG_ID
    feature_dir = repo_root / "outputs" / "engineered_features"

    def have_raw():
        return all(
            list((scene_dir / t).glob("*-visual.tif")) and list((scene_dir / t).glob("*-ms.tif"))
            for t in TILES
        )

    expected = [feature_dir / f"engineered_features_{t}.npy" for t in TILES]
    if overwrite or not all(p.exists() for p in expected):
        if not have_raw():
            sys.path.insert(0, str(repo_root))
            import download_tiles
            print("Helene tiles not found locally; downloading visual and ms assets...")
            download_tiles.download_event(EVENT, CATALOG_ID, ["visual", "ms_analytic"])
        build_features(scene_dir, feature_dir, overwrite=overwrite)
    return feature_dir, scene_dir
