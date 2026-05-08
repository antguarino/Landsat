#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
underfly_filter.py
ag4933@rit.edu
"""

import os
import re
import csv
import math
import time
import argparse
from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any, List, Tuple

import numpy as np
import rasterio
from rasterio.merge import merge as rio_merge
from rasterio.warp import transform_bounds, reproject, Resampling
from rasterio.windows import from_bounds

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import requests
from requests.adapters import HTTPAdapter, Retry

import ee


# -------------------- CONFIG DEFAULTS --------------------
PROJECT_ID = "ee-landsat-472417"
SCALE_M_DEFAULT = 210

COLL8_L1_T1 = "LANDSAT/LC08/C02/T1"
COLL8_L1_T2 = "LANDSAT/LC08/C02/T2"
COLL9_L1_T1 = "LANDSAT/LC09/C02/T1"
COLL9_L1_T2 = "LANDSAT/LC09/C02/T2"

WATERMASK_COLL = "MODIS/006/MOD44W"

MAX_DEPTH = 7
PAGE_SLEEP_S = 0.15
TILE_MAX_PX = 25_000_000
COARSE_TILE_SIDE_PX = 8192
MAX_GETINFO_RETRIES = 8

MASK_MAX_DEFAULT = 65535
HEXBIN_MIN_VALID_RAD = 1e-6

DEFAULT_OUT_ROOT = "L8_L9_filtered/filtered_output_30m"
SCENE_CACHE_DIRNAME = "_scene_cache"
PLOTS_DIRNAME = "plots"

DEFAULT_WATER_ERODE_PX = 50
DEFAULT_CLOUD_DILATE_PX = 100
DEFAULT_BIN = 1
DEFAULT_BIN_VALID_FRAC = 0.70

# Default quality thresholds. These are meant to be conservative and editable.
DEFAULT_MIN_N = 500
DEFAULT_MIN_R_B10 = 0.90
DEFAULT_MIN_R_B11 = 0.80
DEFAULT_MIN_R2_B10 = 0.80
DEFAULT_MIN_R2_B11 = 0.65
DEFAULT_MIN_SLOPE = 0.85
DEFAULT_MAX_SLOPE = 1.20
DEFAULT_MAX_NORM_RMSD_B10 = 0.20
DEFAULT_MAX_NORM_RMSD_B11 = 0.25
DEFAULT_MAX_ABS_BIAS = 0.05
DEFAULT_HARD_MIN_N = 100
DEFAULT_HARD_MIN_R_B10 = 0.60
DEFAULT_HARD_MIN_R_B11 = 0.50
DEFAULT_MIN_SCORE = 8
# --------------------------------------------------------


@dataclass
class BandMetrics:
    n: int
    r: float
    r2: float
    ols_slope: float
    ols_intercept: float
    rma_slope: float
    rma_intercept: float
    bias: float
    rmsd: float
    norm_rmsd: float
    x_min: float
    x_max: float
    y_min: float
    y_max: float


@dataclass
class PairDecision:
    keep: bool
    reason: str


def log(stage: str, msg: str) -> None:
    print(f"[{stage}] {msg}", flush=True)


def init_ee(project_id: Optional[str] = None) -> None:
    try:
        if project_id:
            ee.Initialize(project=project_id)
        else:
            ee.Initialize()
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=project_id if project_id else None)


def getinfo_retry(obj, what: str = "getInfo"):
    delay = 1.5
    for attempt in range(1, MAX_GETINFO_RETRIES + 1):
        try:
            return obj.getInfo()
        except Exception as e:
            if attempt == MAX_GETINFO_RETRIES:
                raise RuntimeError(f"{what} failed after {MAX_GETINFO_RETRIES} retries: {e}")
            time.sleep(delay)
            delay *= 1.7


def _session() -> requests.Session:
    s = requests.Session()
    retries = Retry(
        total=7,
        backoff_factor=0.6,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    s.mount("https://", HTTPAdapter(max_retries=retries))
    return s


def _download(sess: requests.Session, url: str, out_path: str, label: str, overwrite: bool) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    if os.path.exists(out_path) and not overwrite:
        log("download", f"{label}: exists -> {out_path} (skip)")
        return

    if os.path.exists(out_path) and overwrite:
        log("download", f"{label}: overwrite existing -> {out_path}")

    log("download", f"{label}: GET {url}")
    r = sess.get(url, stream=True, timeout=900)
    r.raise_for_status()

    tmp = out_path + ".part"
    with open(tmp, "wb") as f:
        for chunk in r.iter_content(1 << 16):
            if chunk:
                f.write(chunk)
    os.replace(tmp, out_path)
    log("download", f"{label}: saved -> {out_path}")


def _image_download_url(img: ee.Image, params: Dict[str, Any]) -> str:
    img = ee.Image(img)
    if hasattr(img, "getDownloadURL"):
        return img.getDownloadURL(params)

    p = dict(params)
    p["image"] = img
    download_id = ee.data.getDownloadId(p)
    return ee.data.makeDownloadUrl(download_id)


def _bbox_from_geojson(region: Dict[str, Any]) -> Tuple[float, float, float, float]:
    coords = region["coordinates"][0]
    xs = [c[0] for c in coords]
    ys = [c[1] for c in coords]
    return min(xs), min(ys), max(xs), max(ys)


def _meters_per_degree(lat: float) -> Tuple[float, float]:
    return 110574.0, 111320.0 * math.cos(math.radians(lat))


def _estimate_pixels_and_tiles(
    region: Dict[str, Any],
    scale: float,
    tile_max_px: int,
    tile_side_px: int
) -> Tuple[int, int, int, int]:
    minx, miny, maxx, maxy = _bbox_from_geojson(region)
    cy = 0.5 * (miny + maxy)
    mlat, mlon = _meters_per_degree(cy)

    w_m = max(1e-6, (maxx - minx) * mlon)
    h_m = max(1e-6, (maxy - miny) * mlat)

    w_px = int(math.ceil(w_m / scale))
    h_px = int(math.ceil(h_m / scale))

    nx = max(1, math.ceil(w_px / tile_side_px))
    ny = max(1, math.ceil(h_px / tile_side_px))

    side = int(math.floor(math.sqrt(tile_max_px)))
    nx = max(nx, math.ceil(w_px / side))
    ny = max(ny, math.ceil(h_px / side))

    return w_px, h_px, nx, ny


def _split_bbox(region: Dict[str, Any], nx: int, ny: int) -> List[Dict[str, Any]]:
    minx, miny, maxx, maxy = _bbox_from_geojson(region)
    dx = (maxx - minx) / nx
    dy = (maxy - miny) / ny

    tiles: List[Dict[str, Any]] = []
    for iy in range(ny):
        for ix in range(nx):
            x0 = minx + ix * dx
            x1 = min(maxx, x0 + dx)
            y0 = miny + iy * dy
            y1 = min(maxy, y0 + dy)
            tiles.append({
                "type": "Polygon",
                "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]],
            })
    return tiles


def _split_region_2x2(region: Dict[str, Any]) -> List[Dict[str, Any]]:
    minx, miny, maxx, maxy = _bbox_from_geojson(region)
    mx = 0.5 * (minx + maxx)
    my = 0.5 * (miny + maxy)
    return [
        {"type": "Polygon", "coordinates": [[[minx, miny], [mx, miny], [mx, my], [minx, my], [minx, miny]]]},
        {"type": "Polygon", "coordinates": [[[mx, miny], [maxx, miny], [maxx, my], [mx, my], [mx, miny]]]},
        {"type": "Polygon", "coordinates": [[[minx, my], [mx, my], [mx, maxy], [minx, maxy], [minx, my]]]},
        {"type": "Polygon", "coordinates": [[[mx, my], [maxx, my], [maxx, maxy], [mx, maxy], [mx, my]]]},
    ]


def _download_region_recursive(
    sess: requests.Session,
    img: ee.Image,
    region: Dict[str, Any],
    out_prefix: str,
    label_prefix: str,
    scale_m: float,
    overwrite: bool,
    depth: int = 0
) -> List[str]:
    params: Dict[str, Any] = {
        "region": region,
        "scale": scale_m,
        "format": "GEO_TIFF",
        "filePerBand": False,
        "maxPixels": 1e13,
    }

    out_path = f"{out_prefix}_d{depth:02d}.tif"
    try:
        url = _image_download_url(img, params)
        _download(sess, url, out_path, f"{label_prefix}[d={depth}]", overwrite=overwrite)
        return [out_path]
    except Exception as e:
        msg = str(e)
        if depth < MAX_DEPTH and ("Total request size" in msg or "too large" in msg.lower()):
            log("split", f"{label_prefix}: depth {depth} -> subdivide 2x2")
            paths: List[str] = []
            for i, child in enumerate(_split_region_2x2(region)):
                child_prefix = f"{out_prefix}_d{depth+1:02d}_{i}"
                child_label = f"{label_prefix}.{i}"
                paths += _download_region_recursive(
                    sess, img, child, child_prefix, child_label, scale_m=scale_m,
                    overwrite=overwrite, depth=depth + 1
                )
            return paths
        raise


def _export_final_only(
    sess: requests.Session,
    img: ee.Image,
    region_geojson: Dict[str, Any],
    out_tif_path: str,
    label: str,
    tmp_dir: str,
    scale_m: float,
    overwrite: bool,
) -> str:
    if os.path.exists(out_tif_path) and not overwrite:
        log("export", f"{label}: final exists -> {out_tif_path} (skip)")
        return out_tif_path

    w_px, h_px, nx, ny = _estimate_pixels_and_tiles(region_geojson, scale_m, TILE_MAX_PX, COARSE_TILE_SIDE_PX)
    log("export", f"{label}: ~{w_px}x{h_px}px at {scale_m}m; coarse tiles {nx}x{ny}")

    tiles = _split_bbox(region_geojson, nx, ny) if (nx * ny > 1) else [region_geojson]
    leaf_paths: List[str] = []

    if overwrite and os.path.exists(out_tif_path):
        try:
            os.remove(out_tif_path)
        except Exception:
            pass

    try:
        for t_idx, reg in enumerate(tiles):
            base = os.path.join(tmp_dir, f"{label}_coarse{t_idx:02d}")
            leaf_paths.extend(
                _download_region_recursive(
                    sess, img, reg, base, f"{label}C{t_idx:02d}",
                    scale_m=scale_m, overwrite=overwrite, depth=0
                )
            )
            time.sleep(PAGE_SLEEP_S)

        os.makedirs(os.path.dirname(out_tif_path), exist_ok=True)

        srcs = [rasterio.open(p) for p in leaf_paths]
        try:
            mosaic, transform = rio_merge(srcs)
            meta = srcs[0].profile.copy()
        finally:
            for s in srcs:
                s.close()

        valid_mask = (np.any(mosaic != 0, axis=0).astype(np.uint8) * 255)

        meta.update({
            "height": mosaic.shape[1],
            "width": mosaic.shape[2],
            "transform": transform,
            "count": mosaic.shape[0],
            "tiled": True,
            "blockxsize": 512,
            "blockysize": 512,
            "compress": "DEFLATE",
            "BIGTIFF": "IF_SAFER",
            "nodata": 0,
        })

        with rasterio.open(out_tif_path, "w", **meta) as dst:
            dst.write(mosaic)
            dst.write_mask(valid_mask)

        log("mosaic", f"{label}: wrote final -> {out_tif_path} (from {len(leaf_paths)} tiles)")
        return out_tif_path

    finally:
        removed = 0
        for p in leaf_paths:
            try:
                os.remove(p)
                removed += 1
            except Exception:
                pass
        if leaf_paths:
            log("cleanup", f"{label}: removed {removed}/{len(leaf_paths)} tile files")


def _water_mask_image(proj_native: ee.Projection, region_geom: ee.Geometry, mask_max: int) -> ee.Image:
    coll = ee.ImageCollection(WATERMASK_COLL).select("water_mask").sort("system:time_start", False)
    wm = ee.Image(coll.first()).select("water_mask")
    wm_bool = wm.eq(1).rename("water_mask")
    wm_vis = wm_bool.uint16().multiply(mask_max).rename("water_mask")
    return wm_vis.clip(region_geom).reproject(proj_native)


def _cloud_clear_mask_vis(qa_pixel: ee.Image, mask_max: int) -> ee.Image:
    cloud_bits = (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5)
    bad = qa_pixel.bitwiseAnd(cloud_bits).neq(0)
    clear_bool = bad.Not().rename("cloud_clear")
    clear_vis = clear_bool.uint16().multiply(mask_max).rename("cloud_clear")
    return clear_vis


PID_RE = re.compile(r"(LC0[89]_L(?:2S[PR]|1TP|1GT|1GS)_[0-9]{6}_[0-9]{8}_[0-9]{8}_[0-9]{2}_T[12])")
PATHROW_RE = re.compile(r"LC0[89]_L(?:2S[PR]|1TP|1GT|1GS)_([0-9]{3})([0-9]{3})_")


def extract_product_id(s: str) -> str:
    s = str(s)
    m = PID_RE.search(s)
    if m:
        return m.group(1)
    if s.startswith("LC08_") or s.startswith("LC09_"):
        return s
    raise RuntimeError(f"Could not find Landsat product ID inside: {s}")


def _pathrow_label(pid: str) -> str:
    m = PATHROW_RE.search(str(pid))
    if not m:
        return "???/???"
    return f"{m.group(1)}/{m.group(2)}"


def _tier_collection_l1(l8_or_l9: str, product_id: str) -> str:
    tier = product_id.split("_")[-1]
    if l8_or_l9 == "L8":
        return COLL8_L1_T2 if tier == "T2" else COLL8_L1_T1
    return COLL9_L1_T2 if tier == "T2" else COLL9_L1_T1


def _candidate_l1_pids_from_any(pid: str) -> List[str]:
    if "_L1TP_" in pid or "_L1GT_" in pid or "_L1GS_" in pid:
        return [pid]
    return [re.sub(r"_L2S[PR]_", f"_{repl}_", pid) for repl in ("L1TP", "L1GT", "L1GS")]


def _get_l1_by_product_id(l8_or_l9: str, product_id_any: str) -> Tuple[ee.Image, str]:
    col_id = _tier_collection_l1(l8_or_l9, product_id_any)
    candidates = _candidate_l1_pids_from_any(product_id_any)

    last_err = None
    for cand in candidates:
        coll = ee.ImageCollection(col_id).filter(ee.Filter.eq("LANDSAT_PRODUCT_ID", cand))
        try:
            n = getinfo_retry(coll.size(), f"collection size {cand}")
        except Exception as e:
            last_err = e
            continue
        if n and int(n) > 0:
            img = ee.Image(coll.first())
            pid_l1 = getinfo_retry(img.get("LANDSAT_PRODUCT_ID"), "LANDSAT_PRODUCT_ID")
            return img, str(pid_l1)

    raise RuntimeError(
        f"No L1 image found in {col_id} for PID {product_id_any}. "
        f"Tried candidates: {candidates}. Last error: {last_err}"
    )


def _build_export_image_fullscene_radiance(
    img_l1: ee.Image,
    scale_m: float,
    mask_max: int,
    l8_or_l9: str,
) -> Tuple[ee.Image, ee.Geometry, Dict[str, Any], Dict[str, float]]:
    img_l1 = ee.Image(img_l1)
    region_geom = img_l1.geometry()
    region_geojson = getinfo_retry(region_geom.simplify(scale_m), "full scene geometry")

    qa = img_l1.select("QA_PIXEL")
    cloud_clear_vis = _cloud_clear_mask_vis(qa, mask_max=mask_max)

    b10_dn = img_l1.select("B10").rename("b10_dn")
    b11_dn = img_l1.select("B11").rename("b11_dn")

    ml10 = ee.Number(img_l1.get("RADIANCE_MULT_BAND_10"))
    al10 = ee.Number(img_l1.get("RADIANCE_ADD_BAND_10"))
    ml11 = ee.Number(img_l1.get("RADIANCE_MULT_BAND_11"))
    al11 = ee.Number(img_l1.get("RADIANCE_ADD_BAND_11"))

    b10_rad = b10_dn.multiply(ml10).add(al10).rename("B10_radiance")
    b11_rad = b11_dn.multiply(ml11).add(al11).rename("B11_radiance")

    proj_native = b10_dn.projection().atScale(scale_m)
    water_vis = _water_mask_image(proj_native, region_geom, mask_max=mask_max)

    out = ee.Image.cat([
        b10_rad.rename("B10_radiance"),
        b11_rad.rename("B11_radiance"),
        cloud_clear_vis.rename("cloud_clear"),
        water_vis.rename("water_mask"),
    ]).clip(region_geom)

    coeffs = {
        f"{l8_or_l9}_ML10": float(getinfo_retry(ml10, f"{l8_or_l9} ML10")),
        f"{l8_or_l9}_AL10": float(getinfo_retry(al10, f"{l8_or_l9} AL10")),
        f"{l8_or_l9}_ML11": float(getinfo_retry(ml11, f"{l8_or_l9} ML11")),
        f"{l8_or_l9}_AL11": float(getinfo_retry(al11, f"{l8_or_l9} AL11")),
    }

    return out, region_geom, region_geojson, coeffs


def polygon_exterior_coords(geojson: Dict[str, Any]) -> List[Tuple[float, float]]:
    t = geojson.get("type")
    if t == "Polygon":
        ring = geojson["coordinates"][0]
        return [(float(x), float(y)) for x, y in ring]
    if t == "MultiPolygon":
        polys = geojson["coordinates"]
        best = max(polys, key=lambda p: len(p[0]))
        ring = best[0]
        return [(float(x), float(y)) for x, y in ring]
    raise RuntimeError(f"Unsupported geojson geometry type: {t}")


def _overlap_bounds_in_l8_crs(ds8: rasterio.DatasetReader, ds9: rasterio.DatasetReader) -> Tuple[float, float, float, float]:
    b8 = ds8.bounds
    b9_in_8 = transform_bounds(ds9.crs, ds8.crs, *ds9.bounds, densify_pts=21)

    x0 = max(b8.left, b9_in_8[0])
    y0 = max(b8.bottom, b9_in_8[1])
    x1 = min(b8.right, b9_in_8[2])
    y1 = min(b8.top, b9_in_8[3])

    if x1 <= x0 or y1 <= y0:
        raise RuntimeError("No spatial overlap between L8 and L9 rasters.")
    return (x0, y0, x1, y1)


def _read_window(ds: rasterio.DatasetReader, band: int, bounds_in_ds_crs: Tuple[float, float, float, float]) -> Tuple[np.ndarray, rasterio.Affine]:
    win = from_bounds(*bounds_in_ds_crs, transform=ds.transform)
    win = win.round_offsets().round_lengths()
    arr = ds.read(band, window=win, boundless=False)
    w_transform = ds.window_transform(win)
    return arr, w_transform


def _read_mask_window(ds: rasterio.DatasetReader, band: int, bounds_in_ds_crs: Tuple[float, float, float, float]) -> np.ndarray:
    win = from_bounds(*bounds_in_ds_crs, transform=ds.transform)
    win = win.round_offsets().round_lengths()
    m = ds.read_masks(band, window=win)
    return (m != 0)


def _tight_bbox(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    if mask.size == 0:
        return None
    rr, cc = np.where(mask)
    if rr.size == 0:
        return None
    r0, r1 = int(rr.min()), int(rr.max()) + 1
    c0, c1 = int(cc.min()), int(cc.max()) + 1
    return r0, r1, c0, c1


def _crop_to_bbox(arr: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
    r0, r1, c0, c1 = bbox
    return arr[r0:r1, c0:c1]


def _binary_erode(mask: np.ndarray, radius_px: int) -> np.ndarray:
    if radius_px <= 0:
        return mask
    m = mask.astype(bool)
    out = m.copy()
    r = int(radius_px)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx == 0 and dy == 0:
                continue
            shifted = np.zeros_like(m, dtype=bool)
            ys0 = max(0, dy)
            ys1 = m.shape[0] + min(0, dy)
            xs0 = max(0, dx)
            xs1 = m.shape[1] + min(0, dx)
            shifted[ys0:ys1, xs0:xs1] = m[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx]
            out &= shifted
    return out


def _binary_dilate(mask: np.ndarray, radius_px: int) -> np.ndarray:
    if radius_px <= 0:
        return mask
    m = mask.astype(bool)
    out = m.copy()
    r = int(radius_px)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx == 0 and dy == 0:
                continue
            shifted = np.zeros_like(m, dtype=bool)
            ys0 = max(0, dy)
            ys1 = m.shape[0] + min(0, dy)
            xs0 = max(0, dx)
            xs1 = m.shape[1] + min(0, dx)
            shifted[ys0:ys1, xs0:xs1] = m[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx]
            out |= shifted
    return out


def _block_bin_mean(x: np.ndarray, valid: np.ndarray, bin_sz: int, min_valid_frac: float) -> Tuple[np.ndarray, np.ndarray]:
    if bin_sz <= 1:
        return x.astype(np.float32), valid.astype(bool)

    H, W = x.shape
    bh = H // bin_sz
    bw = W // bin_sz
    if bh < 1 or bw < 1:
        return x.astype(np.float32), valid.astype(bool)

    H2 = bh * bin_sz
    W2 = bw * bin_sz
    x0 = x[:H2, :W2].astype(np.float32)
    v0 = valid[:H2, :W2].astype(np.float32)

    x0 = x0.reshape(bh, bin_sz, bw, bin_sz)
    v0 = v0.reshape(bh, bin_sz, bw, bin_sz)

    v_count = v0.sum(axis=(1, 3))
    denom = np.maximum(v_count, 1.0)

    x_sum = (x0 * v0).sum(axis=(1, 3))
    x_mean = x_sum / denom

    frac = v_count / float(bin_sz * bin_sz)
    v_out = frac >= float(min_valid_frac)

    return x_mean, v_out


def rmsd(x: np.ndarray, y: np.ndarray) -> float:
    diff = y - x
    return float(np.sqrt(np.mean(diff ** 2)))


def normalized_rmsd(x: np.ndarray, y: np.ndarray) -> float:
    diff = y - x
    rmsd_val = float(np.sqrt(np.mean(diff ** 2)))
    lo = float(min(np.min(x), np.min(y)))
    hi = float(max(np.max(x), np.max(y)))
    rng = max(hi - lo, 1e-12)
    return rmsd_val / rng


def mean_bias(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(y - x))


def compute_xy_metrics(x: np.ndarray, y: np.ndarray) -> BandMetrics:
    m = np.isfinite(x) & np.isfinite(y) & (x > HEXBIN_MIN_VALID_RAD) & (y > HEXBIN_MIN_VALID_RAD)
    x = x[m].astype(np.float64)
    y = y[m].astype(np.float64)

    if x.size < 2:
        raise RuntimeError("Not enough paired pixels to compute metrics.")

    ols_slope, ols_intercept = np.polyfit(x, y, 1)

    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    sx = float(np.std(x, ddof=1))
    sy = float(np.std(y, ddof=1))
    if sx <= 0 or sy <= 0:
        raise RuntimeError("Degenerate data spread; cannot compute regression metrics.")

    r = float(np.corrcoef(x, y)[0, 1])
    r2 = r * r
    rma_slope = np.sign(r) * (sy / sx)
    rma_intercept = y_mean - rma_slope * x_mean

    return BandMetrics(
        n=int(x.size),
        r=r,
        r2=r2,
        ols_slope=float(ols_slope),
        ols_intercept=float(ols_intercept),
        rma_slope=float(rma_slope),
        rma_intercept=float(rma_intercept),
        bias=mean_bias(x, y),
        rmsd=rmsd(x, y),
        norm_rmsd=normalized_rmsd(x, y),
        x_min=float(np.min(x)),
        x_max=float(np.max(x)),
        y_min=float(np.min(y)),
        y_max=float(np.max(y)),
    )


def analyze_overlap_arrays(
    l8_tif: str,
    l9_tif: str,
    mask_max: int,
    water_erode_px: int,
    cloud_dilate_px: int,
    bin_sz: int,
    bin_valid_frac: float,
    rad_band_index: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, BandMetrics]:
    if rad_band_index not in (1, 2):
        raise ValueError("rad_band_index must be 1 (B10) or 2 (B11).")

    with rasterio.open(l8_tif) as ds8, rasterio.open(l9_tif) as ds9:
        ov8 = _overlap_bounds_in_l8_crs(ds8, ds9)

        rad8, t8_tr = _read_window(ds8, rad_band_index, ov8)
        cloud8, _ = _read_window(ds8, 3, ov8)
        water8, _ = _read_window(ds8, 4, ov8)
        v8_ds = _read_mask_window(ds8, rad_band_index, ov8)

        ov9 = transform_bounds(ds8.crs, ds9.crs, *ov8, densify_pts=21)
        rad9_src, t9_tr = _read_window(ds9, rad_band_index, ov9)
        cloud9_src, _ = _read_window(ds9, 3, ov9)
        water9_src, _ = _read_window(ds9, 4, ov9)
        v9_ds_src = _read_mask_window(ds9, rad_band_index, ov9)

        dst_shape = rad8.shape
        rad9 = np.zeros(dst_shape, dtype=np.float32)
        cloud9 = np.zeros(dst_shape, dtype=cloud9_src.dtype)
        water9 = np.zeros(dst_shape, dtype=water9_src.dtype)
        v9_ds = np.zeros(dst_shape, dtype=np.uint8)

        reproject(
            source=rad9_src.astype(np.float32), destination=rad9,
            src_transform=t9_tr, src_crs=ds9.crs,
            dst_transform=t8_tr, dst_crs=ds8.crs,
            resampling=Resampling.nearest,
        )
        reproject(
            source=cloud9_src, destination=cloud9,
            src_transform=t9_tr, src_crs=ds9.crs,
            dst_transform=t8_tr, dst_crs=ds8.crs,
            resampling=Resampling.nearest,
        )
        reproject(
            source=water9_src, destination=water9,
            src_transform=t9_tr, src_crs=ds9.crs,
            dst_transform=t8_tr, dst_crs=ds8.crs,
            resampling=Resampling.nearest,
        )
        reproject(
            source=v9_ds_src.astype(np.uint8), destination=v9_ds,
            src_transform=t9_tr, src_crs=ds9.crs,
            dst_transform=t8_tr, dst_crs=ds8.crs,
            resampling=Resampling.nearest,
        )
        v9_ds = (v9_ds != 0)
        valid_base = v8_ds & v9_ds

        bbox = _tight_bbox(valid_base)
        if bbox is None:
            raise RuntimeError("Overlap exists geometrically, but no valid pixels overlap after dataset masks.")

        rad8 = _crop_to_bbox(rad8, bbox).astype(np.float32)
        rad9 = _crop_to_bbox(rad9, bbox).astype(np.float32)
        cloud8 = _crop_to_bbox(cloud8, bbox)
        cloud9 = _crop_to_bbox(cloud9, bbox)
        water8 = _crop_to_bbox(water8, bbox)
        water9 = _crop_to_bbox(water9, bbox)
        valid_base = _crop_to_bbox(valid_base, bbox)

        clear8 = (cloud8 == mask_max)
        clear9 = (cloud9 == mask_max)
        w8 = (water8 == mask_max)
        w9 = (water9 == mask_max)

        joint_water = w8 & w9
        joint_clear = clear8 & clear9

        if water_erode_px > 0:
            joint_water = _binary_erode(joint_water, water_erode_px)

        if cloud_dilate_px > 0:
            joint_cloudy = ~joint_clear
            joint_cloudy = _binary_dilate(joint_cloudy, cloud_dilate_px)
            joint_clear = ~joint_cloudy

        valid_joint = valid_base & joint_water & joint_clear
        valid_joint &= np.isfinite(rad8) & np.isfinite(rad9)
        valid_joint &= (rad8 > HEXBIN_MIN_VALID_RAD) & (rad9 > HEXBIN_MIN_VALID_RAD)

        rad8b, vb1 = _block_bin_mean(rad8, valid_joint, bin_sz, bin_valid_frac)
        rad9b, vb2 = _block_bin_mean(rad9, valid_joint, bin_sz, bin_valid_frac)
        valid_b = vb1 & vb2

        if int(valid_b.sum()) < 10:
            raise RuntimeError(
                "After joint masking + binning, there arent enough valid pixels for 1:1. "
                "Try lowering --bin-valid-frac or reducing erosion/dilation."
            )

        p8 = np.ma.array(rad8b, mask=~valid_b)
        p9 = np.ma.array(rad9b, mask=~valid_b)
        x = rad8b[valid_b].ravel().astype(np.float32)
        y = rad9b[valid_b].ravel().astype(np.float32)
        metrics = compute_xy_metrics(x, y)

        return p8, p9, x, y, metrics


def plot_hexbin(ax, x: np.ndarray, y: np.ndarray, x_label: str, y_label: str):
    hb = ax.hexbin(x, y, gridsize=120, mincnt=1, bins="log")

    lo = float(min(np.min(x), np.min(y)))
    hi = float(max(np.max(x), np.max(y)))
    ax.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1.2, label="1:1")

    metrics = compute_xy_metrics(x, y)
    ax.plot(
        [lo, hi],
        [metrics.rma_slope * lo + metrics.rma_intercept, metrics.rma_slope * hi + metrics.rma_intercept],
        linewidth=1.4,
        label=f"RMA fit: y={metrics.rma_slope:.4f}x+{metrics.rma_intercept:.4f}",
    )

    info = (
        f"N = {metrics.n:,}\n"
        f"r = {metrics.r:.4f}, R² = {metrics.r2:.4f}\n"
        f"OLS slope = {metrics.ols_slope:.4f}\n"
        f"RMA slope = {metrics.rma_slope:.4f}\n"
        f"Bias = {metrics.bias:.4f}\n"
        f"RMSD = {metrics.rmsd:.4f}\n"
        f"Norm. RMSD = {metrics.norm_rmsd:.4f}"
    )
    ax.text(
        0.02, 0.98, info,
        transform=ax.transAxes,
        va="top", ha="left",
        bbox=dict(facecolor="white", alpha=0.82, edgecolor="none"),
        fontsize=10,
    )

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.legend(loc="lower right", frameon=True)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    return hb


def write_plot(
    out_png: str,
    l8_geojson: Dict[str, Any],
    l9_geojson: Dict[str, Any],
    ov_geojson: Optional[Dict[str, Any]],
    p8: np.ndarray,
    p9: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    band_label: str,
    l8_pathrow: str,
    l9_pathrow: str,
) -> None:
    l8_ring = polygon_exterior_coords(l8_geojson)
    l9_ring = polygon_exterior_coords(l9_geojson)
    ov_ring = polygon_exterior_coords(ov_geojson) if ov_geojson else None

    fig = plt.figure(figsize=(30, 9), dpi=150)
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(
        2, 5,
        width_ratios=[1.35, 1.0, 0.06, 1.10, 0.06],
        height_ratios=[1, 1],
        wspace=0.20, hspace=0.18,
    )

    ax_left = fig.add_subplot(gs[:, 0])
    ax_r1 = fig.add_subplot(gs[0, 1])
    ax_r2 = fig.add_subplot(gs[1, 1])
    cax = fig.add_subplot(gs[:, 2])
    ax_11 = fig.add_subplot(gs[:, 3])
    cax11 = fig.add_subplot(gs[:, 4])

    def plot_ring(ax, ring, label, color):
        xs = [p[0] for p in ring]
        ys = [p[1] for p in ring]
        ax.plot(xs, ys, marker="o", markersize=2.5, linewidth=2.2, color=color, label=label)

    plot_ring(ax_left, l8_ring, "L8 footprint", "#d55e5e")
    plot_ring(ax_left, l9_ring, "L9 footprint", "#4c9fd6")

    if ov_ring:
        xs = [p[0] for p in ov_ring]
        ys = [p[1] for p in ov_ring]
        ax_left.fill(xs, ys, color="#eeeeee", zorder=0)
        ax_left.plot(xs, ys, linewidth=2.0, color="#555555", label="Overlap")

    ax_left.set_title("Footprints")
    ax_left.set_xlabel("Longitude")
    ax_left.set_ylabel("Latitude")
    ax_left.grid(True, alpha=0.25)
    ax_left.legend(loc="lower left")

    all_x = [p[0] for p in l8_ring] + [p[0] for p in l9_ring]
    all_y = [p[1] for p in l8_ring] + [p[1] for p in l9_ring]
    xmin, xmax = min(all_x), max(all_x)
    ymin, ymax = min(all_y), max(all_y)
    padx = (xmax - xmin) * 0.05 if xmax > xmin else 0.1
    pady = (ymax - ymin) * 0.05 if ymax > ymin else 0.1
    ax_left.set_xlim(xmin - padx, xmax + padx)
    ax_left.set_ylim(ymin - pady, ymax + pady)

    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad(color="white")

    vmin = 7.0
    vmax = 11.0
    ax_r1.set_title(f"L8 Overlap [{band_label} Radiance]")
    ax_r1.imshow(p8, cmap=cmap, vmin=vmin, vmax=vmax)
    ax_r1.axis("off")

    ax_r2.set_title(f"L9 Overlap [{band_label} Radiance]")
    im2 = ax_r2.imshow(p9, cmap=cmap, vmin=vmin, vmax=vmax)
    ax_r2.axis("off")

    cb = fig.colorbar(im2, cax=cax)
    cb.set_label("Radiance")

    hb = plot_hexbin(ax_11, x, y, x_label=f"L8 Radiance ({band_label})", y_label=f"L9 Radiance ({band_label})")
    fig.colorbar(hb, cax=cax11, label="log10(count)")

    fig.suptitle(f"Underfly L8 [{l8_pathrow}] / L9 [{l9_pathrow}]", y=1, fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log("figure", f"Saved -> {out_png}")


def _safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)


def read_csv_rows(csv_path: str) -> Tuple[List[str], List[Dict[str, str]]]:
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        header = reader.fieldnames or []
    return header, rows


def decide_pair(
    b10: BandMetrics,
    b11: BandMetrics,
    min_n: int,
    min_r_b10: float,
    min_r_b11: float,
    min_r2_b10: float,
    min_r2_b11: float,
    min_slope: float,
    max_slope: float,
    max_norm_rmsd_b10: float,
    max_norm_rmsd_b11: float,
    max_abs_bias: float,
    hard_min_n: int,
    hard_min_r_b10: float,
    hard_min_r_b11: float,
    min_score: int,
) -> PairDecision:
    failures: List[str] = []
    catastrophic: List[str] = []
    score = 0

    # Hard filters: reject obviously broken comparisons.
    if b10.n < hard_min_n or b11.n < hard_min_n:
        catastrophic.append(f"very_low_N(B10={b10.n}, B11={b11.n}, min={hard_min_n})")
    if b10.r < hard_min_r_b10:
        catastrophic.append(f"very_low_r_B10({b10.r:.4f} < {hard_min_r_b10:.4f})")
    if b11.r < hard_min_r_b11:
        catastrophic.append(f"very_low_r_B11({b11.r:.4f} < {hard_min_r_b11:.4f})")

    # Soft filters: scenes accumulate score and only need to be broadly good.
    checks = [
        (b10.n >= min_n, f"low_N_B10({b10.n} < {min_n})"),
        (b11.n >= min_n, f"low_N_B11({b11.n} < {min_n})"),
        (b10.r >= min_r_b10, f"low_r_B10({b10.r:.4f} < {min_r_b10:.4f})"),
        (b11.r >= min_r_b11, f"low_r_B11({b11.r:.4f} < {min_r_b11:.4f})"),
        (b10.r2 >= min_r2_b10, f"low_r2_B10({b10.r2:.4f} < {min_r2_b10:.4f})"),
        (b11.r2 >= min_r2_b11, f"low_r2_B11({b11.r2:.4f} < {min_r2_b11:.4f})"),
        (min_slope <= b10.rma_slope <= max_slope, f"bad_slope_B10({b10.rma_slope:.4f})"),
        (min_slope <= b11.rma_slope <= max_slope, f"bad_slope_B11({b11.rma_slope:.4f})"),
        (b10.norm_rmsd <= max_norm_rmsd_b10, f"high_norm_rmsd_B10({b10.norm_rmsd:.4f} > {max_norm_rmsd_b10:.4f})"),
        (b11.norm_rmsd <= max_norm_rmsd_b11, f"high_norm_rmsd_B11({b11.norm_rmsd:.4f} > {max_norm_rmsd_b11:.4f})"),
        (abs(b10.bias) <= max_abs_bias, f"high_bias_B10({b10.bias:.4f})"),
        (abs(b11.bias) <= max_abs_bias, f"high_bias_B11({b11.bias:.4f})"),
    ]

    for passed, reason in checks:
        if passed:
            score += 1
        else:
            failures.append(reason)

    if catastrophic:
        return PairDecision(keep=False, reason="HARD_FAIL: " + "; ".join(catastrophic + failures) + f"; score={score}/12")

    if score < min_score:
        return PairDecision(keep=False, reason="LOW_SCORE: " + "; ".join(failures) + f"; score={score}/12, min_score={min_score}")

    if failures:
        return PairDecision(keep=True, reason="PASS_WITH_WARNINGS: " + "; ".join(failures) + f"; score={score}/12")

    return PairDecision(keep=True, reason=f"PASS: score={score}/12")


def _row_to_pair(row: Dict[str, str]) -> Tuple[str, str]:
    return row["l8_id"].strip(), row["l9_id"].strip()


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Read an L8/L9 underfly CSV, compute plot-quality metrics for every pair, and write a filtered CSV."
    )
    ap.add_argument("--csv", required=True, help="Input CSV in the same format as L8_L9_underfly.csv")
    ap.add_argument("--out-root", default=DEFAULT_OUT_ROOT, help="Root output directory")
    ap.add_argument("--project-id", default=PROJECT_ID, help="Earth Engine project id")
    ap.add_argument("--scale", type=float, default=SCALE_M_DEFAULT, help="Export scale in meters")
    ap.add_argument("--mask-max", type=int, default=MASK_MAX_DEFAULT)
    ap.add_argument("--water-erode-px", type=int, default=DEFAULT_WATER_ERODE_PX)
    ap.add_argument("--cloud-dilate-px", type=int, default=DEFAULT_CLOUD_DILATE_PX)
    ap.add_argument("--bin", type=int, default=DEFAULT_BIN, help="Binning block size. Use 1 to disable.")
    ap.add_argument("--bin-valid-frac", type=float, default=DEFAULT_BIN_VALID_FRAC)
    ap.add_argument("--overwrite", action="store_true", help="Overwrite cached TIFFs and output CSVs/plots.")
    ap.add_argument("--write-plots", action="store_true", help="Write B10/B11 plot PNGs for every processed pair.")
    ap.add_argument("--write-plots-kept-only", action="store_true", help="Only write plots for passing pairs.")
    ap.add_argument("--limit", type=int, default=0, help="Optional limit for testing. 0 = process all rows.")

    # Quality thresholds
    ap.add_argument("--min-n", type=int, default=DEFAULT_MIN_N)
    ap.add_argument("--min-r-b10", type=float, default=DEFAULT_MIN_R_B10)
    ap.add_argument("--min-r-b11", type=float, default=DEFAULT_MIN_R_B11)
    ap.add_argument("--min-r2-b10", type=float, default=DEFAULT_MIN_R2_B10)
    ap.add_argument("--min-r2-b11", type=float, default=DEFAULT_MIN_R2_B11)
    ap.add_argument("--min-slope", type=float, default=DEFAULT_MIN_SLOPE)
    ap.add_argument("--max-slope", type=float, default=DEFAULT_MAX_SLOPE)
    ap.add_argument("--max-norm-rmsd-b10", type=float, default=DEFAULT_MAX_NORM_RMSD_B10)
    ap.add_argument("--max-norm-rmsd-b11", type=float, default=DEFAULT_MAX_NORM_RMSD_B11)
    ap.add_argument("--max-abs-bias", type=float, default=DEFAULT_MAX_ABS_BIAS)
    ap.add_argument("--hard-min-n", type=int, default=DEFAULT_HARD_MIN_N)
    ap.add_argument("--hard-min-r-b10", type=float, default=DEFAULT_HARD_MIN_R_B10)
    ap.add_argument("--hard-min-r-b11", type=float, default=DEFAULT_HARD_MIN_R_B11)
    ap.add_argument("--min-score", type=int, default=DEFAULT_MIN_SCORE)

    args = ap.parse_args()

    header, rows = read_csv_rows(args.csv)
    if not rows:
        raise RuntimeError(f"No rows found in CSV: {args.csv}")
    if args.limit > 0:
        rows = rows[:args.limit]

    required_cols = ["l8_id", "l9_id"]
    for c in required_cols:
        if c not in header:
            raise RuntimeError(f"Input CSV must contain column '{c}'")

    init_ee(args.project_id)
    log("ee", f"Initialized with project={args.project_id}")

    out_root = args.out_root
    os.makedirs(out_root, exist_ok=True)
    scene_cache = os.path.join(out_root, SCENE_CACHE_DIRNAME)
    os.makedirs(scene_cache, exist_ok=True)
    plots_dir = os.path.join(out_root, PLOTS_DIRNAME)
    os.makedirs(plots_dir, exist_ok=True)
    tmp_dir = os.path.join(out_root, "_tmp_tiles")
    os.makedirs(tmp_dir, exist_ok=True)

    metrics_csv = os.path.join(out_root, "pair_metrics.csv")
    filtered_csv = os.path.join(out_root, "filtered_pairs.csv")

    sess = _session()

    metric_rows: List[Dict[str, Any]] = []
    kept_rows: List[Dict[str, str]] = []

    for idx, row in enumerate(rows, start=1):
        l8_raw, l9_raw = _row_to_pair(row)
        log("pair", f"[{idx}/{len(rows)}] L8={l8_raw} | L9={l9_raw}")

        base_metric_row: Dict[str, Any] = dict(row)
        base_metric_row["status"] = "ERROR"
        base_metric_row["decision_reason"] = ""

        try:
            l8_pid_any = extract_product_id(l8_raw)
            l9_pid_any = extract_product_id(l9_raw)
            l8_pathrow = _pathrow_label(l8_pid_any)
            l9_pathrow = _pathrow_label(l9_pid_any)

            img8, l8_l1_pid = _get_l1_by_product_id("L8", l8_pid_any)
            img9, l9_l1_pid = _get_l1_by_product_id("L9", l9_pid_any)

            ex8, geom8, gj8, coeffs8 = _build_export_image_fullscene_radiance(img8, args.scale, args.mask_max, "L8")
            ex9, geom9, gj9, coeffs9 = _build_export_image_fullscene_radiance(img9, args.scale, args.mask_max, "L9")

            ov_geom = geom8.intersection(geom9, ee.ErrorMargin(args.scale))
            ov_gj = getinfo_retry(ov_geom.simplify(args.scale), "overlap geometry")

            l8_base = os.path.join(scene_cache, f"{_safe_name(l8_l1_pid)}_FULL_RAD_{int(args.scale)}m.tif")
            l9_base = os.path.join(scene_cache, f"{_safe_name(l9_l1_pid)}_FULL_RAD_{int(args.scale)}m.tif")

            l8_tif = _export_final_only(
                sess, ex8, gj8, l8_base, f"L8_FULL_{_safe_name(l8_l1_pid)}", tmp_dir, args.scale, args.overwrite
            )
            l9_tif = _export_final_only(
                sess, ex9, gj9, l9_base, f"L9_FULL_{_safe_name(l9_l1_pid)}", tmp_dir, args.scale, args.overwrite
            )

            p8_b10, p9_b10, x10, y10, m10 = analyze_overlap_arrays(
                l8_tif, l9_tif, args.mask_max, args.water_erode_px, args.cloud_dilate_px,
                args.bin, args.bin_valid_frac, 1
            )
            p8_b11, p9_b11, x11, y11, m11 = analyze_overlap_arrays(
                l8_tif, l9_tif, args.mask_max, args.water_erode_px, args.cloud_dilate_px,
                args.bin, args.bin_valid_frac, 2
            )

            decision = decide_pair(
                m10, m11,
                min_n=args.min_n,
                min_r_b10=args.min_r_b10,
                min_r_b11=args.min_r_b11,
                min_r2_b10=args.min_r2_b10,
                min_r2_b11=args.min_r2_b11,
                min_slope=args.min_slope,
                max_slope=args.max_slope,
                max_norm_rmsd_b10=args.max_norm_rmsd_b10,
                max_norm_rmsd_b11=args.max_norm_rmsd_b11,
                max_abs_bias=args.max_abs_bias,
                hard_min_n=args.hard_min_n,
                hard_min_r_b10=args.hard_min_r_b10,
                hard_min_r_b11=args.hard_min_r_b11,
                min_score=args.min_score,
            )

            metric_row = dict(base_metric_row)
            metric_row.update({
                "status": "OK",
                "decision_reason": decision.reason,
                "keep": int(decision.keep),
                "l8_l1_pid": l8_l1_pid,
                "l9_l1_pid": l9_l1_pid,
                **coeffs8,
                **coeffs9,
            })
            for prefix, mm in (("b10", m10), ("b11", m11)):
                d = asdict(mm)
                for k, v in d.items():
                    metric_row[f"{prefix}_{k}"] = v
            metric_rows.append(metric_row)

            if args.write_plots or (args.write_plots_kept_only and decision.keep):
                pair_stub = f"{l8_pathrow.replace('/', '')}_{l9_pathrow.replace('/', '')}_{idx:03d}"
                write_plot(
                    os.path.join(plots_dir, f"{pair_stub}_B10.png"),
                    gj8, gj9, ov_gj, p8_b10, p9_b10, x10, y10, "B10", l8_pathrow, l9_pathrow,
                )
                write_plot(
                    os.path.join(plots_dir, f"{pair_stub}_B11.png"),
                    gj8, gj9, ov_gj, p8_b11, p9_b11, x11, y11, "B11", l8_pathrow, l9_pathrow,
                )

            if decision.keep:
                kept_rows.append(row)
                log("keep", f"[{idx}/{len(rows)}] PASS -> {decision.reason}")
            else:
                log("drop", f"[{idx}/{len(rows)}] DROP -> {decision.reason}")

        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            base_metric_row["status"] = "ERROR"
            base_metric_row["decision_reason"] = err
            base_metric_row["keep"] = 0
            metric_rows.append(base_metric_row)
            log("error", f"[{idx}/{len(rows)}] {err}")

    # Write metrics CSV.
    metric_fieldnames: List[str] = []
    for r in metric_rows:
        for k in r.keys():
            if k not in metric_fieldnames:
                metric_fieldnames.append(k)
    with open(metrics_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=metric_fieldnames)
        w.writeheader()
        w.writerows(metric_rows)
    log("write", f"metrics -> {metrics_csv}")

    # Write filtered CSV with original schema only.
    with open(filtered_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(kept_rows)
    log("write", f"filtered -> {filtered_csv}")
    log("done", f"kept {len(kept_rows)} / {len(rows)} pairs")


if __name__ == "__main__":
    main()
