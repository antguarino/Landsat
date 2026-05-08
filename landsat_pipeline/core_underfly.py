#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
underfly_thermal_pairs.py
ag4933@rit.edu
"""

import os
import re
import csv
import math
import time
import argparse
import datetime as dt
from collections import defaultdict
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


PROJECT_ID = "ee-landsat-472417"
SCALE_M_DEFAULT = 30

COLL_L1 = {
    "L4": {"T1": "LANDSAT/LT04/C02/T1", "T2": "LANDSAT/LT04/C02/T2"},
    "L5": {"T1": "LANDSAT/LT05/C02/T1", "T2": "LANDSAT/LT05/C02/T2"},
    "L7": {"T1": "LANDSAT/LE07/C02/T1", "T2": "LANDSAT/LE07/C02/T2"},
    "L8": {"T1": "LANDSAT/LC08/C02/T1", "T2": "LANDSAT/LC08/C02/T2"},
}

WATERMASK_COLL = "MODIS/006/MOD44W"

MAX_DEPTH = 7
PAGE_SLEEP_S = 0.15
TILE_MAX_PX = 25_000_000
COARSE_TILE_SIDE_PX = 8192
MAX_GETINFO_RETRIES = 8

MASK_MAX_DEFAULT = 65535
HEXBIN_MIN_VALID_RAD = 1e-6

DEFAULT_OUT_ROOT = "L4_L5/water_output_30m"
SCENE_CACHE_DIRNAME = "_scene_cache"

DEFAULT_WATER_ERODE_PX = 50
DEFAULT_CLOUD_DILATE_PX = 100
DEFAULT_BIN = 1
DEFAULT_BIN_VALID_FRAC = 0.4
DEFAULT_MAX_PAIRS = 100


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


def _download(
    sess: requests.Session,
    url: str,
    out_path: str,
    label: str,
    overwrite: bool = False,
) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    if os.path.exists(out_path):
        if overwrite:
            log("download", f"{label}: overwrite -> {out_path}")
            try:
                os.remove(out_path)
            except Exception:
                pass
        else:
            log("download", f"{label}: exists -> {out_path} (skip)")
            return

    log("download", f"{label}: GET {url}")
    r = sess.get(url, stream=True, timeout=900)
    r.raise_for_status()

    tmp = out_path + ".part"
    if os.path.exists(tmp):
        try:
            os.remove(tmp)
        except Exception:
            pass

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
        {"type": "Polygon", "coordinates": [[[minx, miny], [mx,   miny], [mx,   my], [minx, my], [minx, miny]]]},
        {"type": "Polygon", "coordinates": [[[mx,   miny], [maxx, miny], [maxx, my], [mx,   my], [mx,   miny]]]},
        {"type": "Polygon", "coordinates": [[[minx, my],   [mx,   my],   [mx,   maxy], [minx, maxy], [minx, my]]]},
        {"type": "Polygon", "coordinates": [[[mx,   my],   [maxx, my],   [maxx, maxy], [mx,   maxy], [mx,   my]]]},
    ]


def _download_region_recursive(
    sess: requests.Session,
    img: ee.Image,
    region: Dict[str, Any],
    out_prefix: str,
    label_prefix: str,
    scale_m: float,
    overwrite: bool = False,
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
                    sess,
                    img,
                    child,
                    child_prefix,
                    child_label,
                    scale_m=scale_m,
                    overwrite=overwrite,
                    depth=depth+1,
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
    overwrite: bool = False,
) -> str:
    if os.path.exists(out_tif_path):
        if overwrite:
            log("export", f"{label}: overwrite final -> {out_tif_path}")
            try:
                os.remove(out_tif_path)
            except Exception:
                pass
        else:
            log("export", f"{label}: final exists -> {out_tif_path} (skip)")
            return out_tif_path

    w_px, h_px, nx, ny = _estimate_pixels_and_tiles(region_geojson, scale_m, TILE_MAX_PX, COARSE_TILE_SIDE_PX)
    log("export", f"{label}: ~{w_px}x{h_px}px at {scale_m}m; coarse tiles {nx}x{ny}")

    tiles = _split_bbox(region_geojson, nx, ny) if (nx * ny > 1) else [region_geojson]
    leaf_paths: List[str] = []

    try:
        for t_idx, reg in enumerate(tiles):
            base = os.path.join(tmp_dir, f"{label}_coarse{t_idx:02d}")
            leaf_paths.extend(
                _download_region_recursive(
                    sess,
                    img,
                    reg,
                    base,
                    f"{label}C{t_idx:02d}",
                    scale_m=scale_m,
                    overwrite=overwrite,
                    depth=0,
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


def _water_mask_image(
    proj_native: ee.Projection,
    region_geom: ee.Geometry,
    mask_max: int
) -> ee.Image:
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


PID_RE = re.compile(
    r"((?:LT04|LT05|LE07|LC08)_L(?:2S[PR]|1TP|1GT|1GS)_[0-9]{6}_[0-9]{8}_[0-9]{8}_[0-9]{2}_T[12])"
)

PATHROW_RE = re.compile(
    r"(?:LT04|LT05|LE07|LC08)_L(?:2S[PR]|1TP|1GT|1GS)_([0-9]{3})([0-9]{3})_"
)


def _canonical_sensor(sensor: str) -> str:
    s = str(sensor).strip().upper()
    aliases = {
        "LT04": "L4", "L4": "L4", "LANDSAT4": "L4", "LANDSAT_4": "L4",
        "LT05": "L5", "L5": "L5", "LANDSAT5": "L5", "LANDSAT_5": "L5",
        "LE07": "L7", "L7": "L7", "LANDSAT7": "L7", "LANDSAT_7": "L7",
        "LC08": "L8", "L8": "L8", "LANDSAT8": "L8", "LANDSAT_8": "L8",
    }
    if s not in aliases:
        raise RuntimeError(f"Unsupported sensor: {sensor}")
    return aliases[s]


def extract_product_id(s: str) -> str:
    s = str(s)
    m = PID_RE.search(s)
    if m:
        return m.group(1)
    if s.startswith(("LT04_", "LT05_", "LE07_", "LC08_")):
        return s
    raise RuntimeError(f"Could not find Landsat product ID inside: {s}")


def _pathrow_label(pid: str) -> str:
    m = PATHROW_RE.search(str(pid))
    if not m:
        return "???/???"
    return f"{m.group(1)}/{m.group(2)}"


def _sensor_from_pid(pid: str) -> str:
    pid = str(pid)
    if pid.startswith("LT04_"):
        return "L4"
    if pid.startswith("LT05_"):
        return "L5"
    if pid.startswith("LE07_"):
        return "L7"
    if pid.startswith("LC08_"):
        return "L8"
    raise RuntimeError(f"Unsupported product ID sensor prefix: {pid}")


def _normalize_pair(pid_a: str, pid_b: str, sensor_a: Optional[str] = None, sensor_b: Optional[str] = None) -> Tuple[str, str]:
    if sensor_a is None or sensor_b is None:
        return pid_a, pid_b

    sensor_a = _canonical_sensor(sensor_a)
    sensor_b = _canonical_sensor(sensor_b)

    sa = _sensor_from_pid(pid_a)
    sb = _sensor_from_pid(pid_b)

    if sa == sensor_a and sb == sensor_b:
        return pid_a, pid_b
    if sa == sensor_b and sb == sensor_a:
        return pid_b, pid_a

    raise RuntimeError(f"Could not normalize pair to ({sensor_a}, {sensor_b}): {pid_a}, {pid_b}")


def _tier_collection_l1(sensor: str, product_id: str) -> str:
    sensor = _canonical_sensor(sensor)
    tier = product_id.split("_")[-1]
    if tier not in ("T1", "T2"):
        tier = "T1"
    return COLL_L1[sensor][tier]


def _candidate_l1_pids_from_any(pid: str) -> List[str]:
    if "_L1TP_" in pid or "_L1GT_" in pid or "_L1GS_" in pid:
        return [pid]
    out = []
    for repl in ("L1TP", "L1GT", "L1GS"):
        out.append(re.sub(r"_L2S[PR]_", f"_{repl}_", pid))
    return out


def _get_l1_by_product_id(sensor: str, product_id_any: str) -> Tuple[ee.Image, str]:
    sensor = _canonical_sensor(sensor)
    col_id = _tier_collection_l1(sensor, product_id_any)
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


def _sensor_plot_band_index(sensor: str) -> int:
    sensor = _canonical_sensor(sensor)
    return 1


def _sensor_cloud_band_index(sensor: str) -> int:
    sensor = _canonical_sensor(sensor)
    return 3 if sensor in ("L7", "L8") else 2


def _sensor_water_band_index(sensor: str) -> int:
    sensor = _canonical_sensor(sensor)
    return 4 if sensor in ("L7", "L8") else 3


def _sensor_primary_plot_label(sensor: str) -> str:
    sensor = _canonical_sensor(sensor)
    if sensor in ("L4", "L5"):
        return "B6 Radiance"
    if sensor == "L7":
        return "B6_VCID_2 High Gain Radiance"
    if sensor == "L8":
        return "B10 Radiance"
    raise RuntimeError(f"Unsupported sensor: {sensor}")


def _build_export_image_fullscene_radiance(
    img_l1: ee.Image,
    scale_m: float,
    mask_max: int,
    sensor: str,
) -> Tuple[ee.Image, ee.Geometry, Dict[str, Any], Dict[str, float]]:
    sensor = _canonical_sensor(sensor)
    img_l1 = ee.Image(img_l1)
    region_geom = img_l1.geometry()
    region_geojson = getinfo_retry(region_geom.simplify(scale_m), "full scene geometry")

    qa = img_l1.select("QA_PIXEL")
    cloud_clear_vis = _cloud_clear_mask_vis(qa, mask_max=mask_max)

    if sensor in ("L4", "L5"):
        thermal_dn = img_l1.select("B6").rename("B6_dn")
        ml = ee.Number(img_l1.get("RADIANCE_MULT_BAND_6"))
        al = ee.Number(img_l1.get("RADIANCE_ADD_BAND_6"))
        thermal_rad = thermal_dn.multiply(ml).add(al).rename("B6_radiance")
        proj_native = thermal_dn.projection().atScale(scale_m)
        water_vis = _water_mask_image(proj_native, region_geom, mask_max=mask_max)

        out = ee.Image.cat([
            thermal_rad.rename("thermal_radiance"),
            cloud_clear_vis.rename("cloud_clear"),
            water_vis.rename("water_mask"),
        ]).clip(region_geom)

        coeffs = {
            f"{sensor}_ML_B6": float(getinfo_retry(ml, f"{sensor} ML B6")),
            f"{sensor}_AL_B6": float(getinfo_retry(al, f"{sensor} AL B6")),
        }

    elif sensor == "L7":
        thermal_dn_high = img_l1.select("B6_VCID_2").rename("B6_VCID_2_dn")
        thermal_dn_low = img_l1.select("B6_VCID_1").rename("B6_VCID_1_dn")

        ml_high = ee.Number(img_l1.get("RADIANCE_MULT_BAND_6_VCID_2"))
        al_high = ee.Number(img_l1.get("RADIANCE_ADD_BAND_6_VCID_2"))
        ml_low = ee.Number(img_l1.get("RADIANCE_MULT_BAND_6_VCID_1"))
        al_low = ee.Number(img_l1.get("RADIANCE_ADD_BAND_6_VCID_1"))

        thermal_rad_high = thermal_dn_high.multiply(ml_high).add(al_high).rename("B6_VCID_2_radiance")
        thermal_rad_low = thermal_dn_low.multiply(ml_low).add(al_low).rename("B6_VCID_1_radiance")
        proj_native = thermal_dn_high.projection().atScale(scale_m)
        water_vis = _water_mask_image(proj_native, region_geom, mask_max=mask_max)

        out = ee.Image.cat([
            thermal_rad_high.rename("thermal_radiance_high"),
            thermal_rad_low.rename("thermal_radiance_low"),
            cloud_clear_vis.rename("cloud_clear"),
            water_vis.rename("water_mask"),
        ]).clip(region_geom)

        coeffs = {
            "L7_ML_B6_VCID_2": float(getinfo_retry(ml_high, "L7 ML B6_VCID_2")),
            "L7_AL_B6_VCID_2": float(getinfo_retry(al_high, "L7 AL B6_VCID_2")),
            "L7_ML_B6_VCID_1": float(getinfo_retry(ml_low, "L7 ML B6_VCID_1")),
            "L7_AL_B6_VCID_1": float(getinfo_retry(al_low, "L7 AL B6_VCID_1")),
        }

    elif sensor == "L8":
        b10_dn = img_l1.select("B10").rename("B10_dn")
        b11_dn = img_l1.select("B11").rename("B11_dn")

        ml10 = ee.Number(img_l1.get("RADIANCE_MULT_BAND_10"))
        al10 = ee.Number(img_l1.get("RADIANCE_ADD_BAND_10"))
        ml11 = ee.Number(img_l1.get("RADIANCE_MULT_BAND_11"))
        al11 = ee.Number(img_l1.get("RADIANCE_ADD_BAND_11"))

        b10_rad = b10_dn.multiply(ml10).add(al10).rename("B10_radiance")
        b11_rad = b11_dn.multiply(ml11).add(al11).rename("B11_radiance")

        proj_native = b10_dn.projection().atScale(scale_m)
        water_vis = _water_mask_image(proj_native, region_geom, mask_max=mask_max)

        out = ee.Image.cat([
            b10_rad,
            b11_rad,
            cloud_clear_vis.rename("cloud_clear"),
            water_vis.rename("water_mask"),
        ]).clip(region_geom)

        coeffs = {
            "L8_ML_B10": float(getinfo_retry(ml10, "L8 ML B10")),
            "L8_AL_B10": float(getinfo_retry(al10, "L8 AL B10")),
            "L8_ML_B11": float(getinfo_retry(ml11, "L8 ML B11")),
            "L8_AL_B11": float(getinfo_retry(al11, "L8 AL B11")),
        }

    else:
        raise RuntimeError(f"Unsupported sensor: {sensor}")

    return out, region_geom, region_geojson, coeffs


def _parse_date(s: str) -> dt.date:
    return dt.datetime.strptime(s, "%Y-%m-%d").date()


def _next_day_str(s: str) -> str:
    return (_parse_date(s) + dt.timedelta(days=1)).strftime("%Y-%m-%d")


def _ee_collection_for_search(sensor: str, tier: str = "T1") -> ee.ImageCollection:
    sensor = _canonical_sensor(sensor)
    tier = "T2" if str(tier).upper() == "T2" else "T1"
    return ee.ImageCollection(COLL_L1[sensor][tier])


def _search_images(sensor: str, start_date: str, end_date: str, tier: str = "T1") -> List[Dict[str, Any]]:
    coll = _ee_collection_for_search(sensor, tier=tier).filterDate(start_date, _next_day_str(end_date))

    feats = getinfo_retry(coll.map(
        lambda im: ee.Feature(None, {
            "LANDSAT_PRODUCT_ID": im.get("LANDSAT_PRODUCT_ID"),
            "DATE_ACQUIRED": im.get("DATE_ACQUIRED"),
            "WRS_PATH": im.get("WRS_PATH"),
            "WRS_ROW": im.get("WRS_ROW"),
        })
    ).getInfo(), f"search features {sensor} {start_date}..{end_date}")

    out: List[Dict[str, Any]] = []
    for feat in feats["features"]:
        props = feat["properties"]
        pid = props.get("LANDSAT_PRODUCT_ID")
        date_acq = props.get("DATE_ACQUIRED")
        wrs_path = props.get("WRS_PATH")
        wrs_row = props.get("WRS_ROW")
        if not pid or date_acq is None or wrs_path is None or wrs_row is None:
            continue
        out.append({
            "product_id": str(pid),
            "date": str(date_acq),
            "path": int(wrs_path),
            "row": int(wrs_row),
            "sensor": _canonical_sensor(sensor),
        })

    out.sort(key=lambda d: (d["path"], d["row"], d["date"], d["product_id"]))
    return out


def _pair_search_results(
    rows_a: List[Dict[str, Any]],
    rows_b: List[Dict[str, Any]],
    max_pairs: int = DEFAULT_MAX_PAIRS
) -> List[Tuple[str, str]]:
    by_pr_a: Dict[Tuple[int, int], List[Dict[str, Any]]] = defaultdict(list)
    by_pr_b: Dict[Tuple[int, int], List[Dict[str, Any]]] = defaultdict(list)

    for r in rows_a:
        by_pr_a[(r["path"], r["row"])].append(r)
    for r in rows_b:
        by_pr_b[(r["path"], r["row"])].append(r)

    common = sorted(set(by_pr_a.keys()) & set(by_pr_b.keys()))
    pairs: List[Tuple[Tuple[int, int], int, str, str]] = []

    for pr in common:
        la = by_pr_a[pr]
        lb = by_pr_b[pr]
        used_a = set()
        used_b = set()

        candidates: List[Tuple[int, int, int]] = []
        for ia, a in enumerate(la):
            da = _parse_date(a["date"])
            for ib, b in enumerate(lb):
                db = _parse_date(b["date"])
                delta = abs((db - da).days)
                candidates.append((delta, ia, ib))

        candidates.sort(key=lambda t: (t[0], la[t[1]]["date"], lb[t[2]]["date"]))
        for delta, ia, ib in candidates:
            if ia in used_a or ib in used_b:
                continue
            used_a.add(ia)
            used_b.add(ib)
            pairs.append((pr, delta, la[ia]["product_id"], lb[ib]["product_id"]))

    pairs.sort(key=lambda x: (x[1], x[0][0], x[0][1], x[2], x[3]))
    return [(a, b) for _, _, a, b in pairs[:max_pairs]]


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


def _overlap_bounds_in_a_crs(ds_a: rasterio.DatasetReader, ds_b: rasterio.DatasetReader) -> Tuple[float, float, float, float]:
    ba = ds_a.bounds
    bb_in_a = transform_bounds(ds_b.crs, ds_a.crs, *ds_b.bounds, densify_pts=21)

    x0 = max(ba.left, bb_in_a[0])
    y0 = max(ba.bottom, bb_in_a[1])
    x1 = min(ba.right, bb_in_a[2])
    y1 = min(ba.top, bb_in_a[3])

    if x1 <= x0 or y1 <= y0:
        raise RuntimeError("No spatial overlap between the two rasters.")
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


def plot_hexbin(ax, x: np.ndarray, y: np.ndarray, x_label: str, y_label: str) -> Any:
    if x.size == 0:
        raise RuntimeError("No paired pixels for hexbin.")

    m = np.isfinite(x) & np.isfinite(y) & (x > HEXBIN_MIN_VALID_RAD) & (y > HEXBIN_MIN_VALID_RAD)
    x = x[m].astype(np.float64)
    y = y[m].astype(np.float64)

    if x.size == 0:
        raise RuntimeError(f"No paired pixels for hexbin after filtering <= {HEXBIN_MIN_VALID_RAD} radiance.")
    if x.size < 2:
        raise RuntimeError("Not enough paired pixels for hexbin.")

    lo = float(min(np.min(x), np.min(y)))
    hi = float(max(np.max(x), np.max(y)))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        raise RuntimeError("Invalid axis limits for 1:1 plot.")

    hb = ax.hexbin(x, y, gridsize=120, mincnt=1, bins="log")
    ax.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1.2, label="1:1")

    ols_slope, ols_intercept = np.polyfit(x, y, 1)

    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    sx = float(np.std(x, ddof=1))
    sy = float(np.std(y, ddof=1))

    if sx <= 0 or sy <= 0:
        raise RuntimeError("Degenerate data spread; cannot compute symmetric regression.")

    r = float(np.corrcoef(x, y)[0, 1])
    r2 = r * r

    rma_slope = np.sign(r) * (sy / sx)
    rma_intercept = y_mean - rma_slope * x_mean

    ax.plot([lo, hi], [rma_slope * lo + rma_intercept, rma_slope * hi + rma_intercept],
            linewidth=1.4, label=f"RMA fit: y={rma_slope:.4f}x+{rma_intercept:.4f}")

    rmsd_value = rmsd(x, y)
    nrm = normalized_rmsd(x, y)
    bias = mean_bias(x, y)

    info = (
        f"N = {x.size:,}\n"
        f"r = {r:.4f}, R² = {r2:.4f}\n"
        f"OLS slope = {ols_slope:.4f}\n"
        f"RMA slope = {rma_slope:.4f}\n"
        f"Bias = {bias:.4f}\n"
        f"RMSD = {rmsd_value:.4f}\n"
        f"Norm. RMSD = {nrm:.4f}"
    )
    ax.text(0.02, 0.98, info, transform=ax.transAxes, va="top", ha="left",
            bbox=dict(facecolor="white", alpha=0.82, edgecolor="none"), fontsize=10)

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.legend(loc="lower right", frameon=True)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    return hb


def make_figure_overlap_plus_1to1(
    out_png: str,
    a_geojson: Dict[str, Any],
    b_geojson: Dict[str, Any],
    ov_geojson: Optional[Dict[str, Any]],
    a_tif: str,
    b_tif: str,
    sensor_a: str,
    sensor_b: str,
    mask_max: int,
    water_erode_px: int,
    cloud_dilate_px: int,
    bin_sz: int,
    bin_valid_frac: float,
    a_pathrow: str,
    b_pathrow: str,
) -> None:
    sensor_a = _canonical_sensor(sensor_a)
    sensor_b = _canonical_sensor(sensor_b)

    a_ring = polygon_exterior_coords(a_geojson)
    b_ring = polygon_exterior_coords(b_geojson)
    ov_ring = polygon_exterior_coords(ov_geojson) if ov_geojson else None

    with rasterio.open(a_tif) as ds_a, rasterio.open(b_tif) as ds_b:
        ov_a = _overlap_bounds_in_a_crs(ds_a, ds_b)

        rad_a, t_a = _read_window(ds_a, _sensor_plot_band_index(sensor_a), ov_a)
        cloud_a, _ = _read_window(ds_a, _sensor_cloud_band_index(sensor_a), ov_a)
        water_a, _ = _read_window(ds_a, _sensor_water_band_index(sensor_a), ov_a)
        v_a_ds = _read_mask_window(ds_a, _sensor_plot_band_index(sensor_a), ov_a)

        ov_b = transform_bounds(ds_a.crs, ds_b.crs, *ov_a, densify_pts=21)
        rad_b_src, t_b = _read_window(ds_b, _sensor_plot_band_index(sensor_b), ov_b)
        cloud_b_src, _ = _read_window(ds_b, _sensor_cloud_band_index(sensor_b), ov_b)
        water_b_src, _ = _read_window(ds_b, _sensor_water_band_index(sensor_b), ov_b)
        v_b_ds_src = _read_mask_window(ds_b, _sensor_plot_band_index(sensor_b), ov_b)

        dst_shape = rad_a.shape
        rad_b = np.zeros(dst_shape, dtype=np.float32)
        cloud_b = np.zeros(dst_shape, dtype=cloud_b_src.dtype)
        water_b = np.zeros(dst_shape, dtype=water_b_src.dtype)
        v_b_ds = np.zeros(dst_shape, dtype=np.uint8)

        reproject(source=rad_b_src.astype(np.float32), destination=rad_b, src_transform=t_b, src_crs=ds_b.crs,
                  dst_transform=t_a, dst_crs=ds_a.crs, resampling=Resampling.nearest)
        reproject(source=cloud_b_src, destination=cloud_b, src_transform=t_b, src_crs=ds_b.crs,
                  dst_transform=t_a, dst_crs=ds_a.crs, resampling=Resampling.nearest)
        reproject(source=water_b_src, destination=water_b, src_transform=t_b, src_crs=ds_b.crs,
                  dst_transform=t_a, dst_crs=ds_a.crs, resampling=Resampling.nearest)
        reproject(source=v_b_ds_src.astype(np.uint8), destination=v_b_ds, src_transform=t_b, src_crs=ds_b.crs,
                  dst_transform=t_a, dst_crs=ds_a.crs, resampling=Resampling.nearest)

        v_b_ds = (v_b_ds != 0)
        valid_base = v_a_ds & v_b_ds

        bbox = _tight_bbox(valid_base)
        if bbox is None:
            raise RuntimeError("Overlap exists geometrically, but no valid pixels overlap after dataset masks.")

        rad_a = _crop_to_bbox(rad_a, bbox).astype(np.float32)
        rad_b = _crop_to_bbox(rad_b, bbox).astype(np.float32)
        cloud_a = _crop_to_bbox(cloud_a, bbox)
        cloud_b = _crop_to_bbox(cloud_b, bbox)
        water_a = _crop_to_bbox(water_a, bbox)
        water_b = _crop_to_bbox(water_b, bbox)
        valid_base = _crop_to_bbox(valid_base, bbox)

        clear_a = (cloud_a == mask_max)
        clear_b = (cloud_b == mask_max)
        w_a = (water_a == mask_max)
        w_b = (water_b == mask_max)

        joint_water = w_a & w_b
        joint_clear = clear_a & clear_b

        if water_erode_px > 0:
            joint_water = _binary_erode(joint_water, water_erode_px)

        if cloud_dilate_px > 0:
            joint_cloudy = ~joint_clear
            joint_cloudy = _binary_dilate(joint_cloudy, cloud_dilate_px)
            joint_clear = ~joint_cloudy

        valid_joint = valid_base & joint_water & joint_clear
        valid_joint &= np.isfinite(rad_a) & np.isfinite(rad_b)
        valid_joint &= (rad_a > HEXBIN_MIN_VALID_RAD) & (rad_b > HEXBIN_MIN_VALID_RAD)

        rad_ab, vb_a = _block_bin_mean(rad_a, valid_joint, bin_sz, bin_valid_frac)
        rad_bb, vb_b = _block_bin_mean(rad_b, valid_joint, bin_sz, bin_valid_frac)
        valid_plot = vb_a & vb_b

        if valid_plot.sum() < 10:
            raise RuntimeError(f"Not enough valid pixels for {sensor_a} vs {sensor_b} after masking/binning.")

        vmin = min(float(np.nanmin(rad_ab[valid_plot])), float(np.nanmin(rad_bb[valid_plot])))
        vmax = max(float(np.nanmax(rad_ab[valid_plot])), float(np.nanmax(rad_bb[valid_plot])))

        p_a = np.ma.array(rad_ab, mask=~valid_plot)
        p_b = np.ma.array(rad_bb, mask=~valid_plot)

        x = rad_ab[valid_plot].ravel().astype(np.float32)
        y = rad_bb[valid_plot].ravel().astype(np.float32)

    fig = plt.figure(figsize=(24, 10), dpi=150)
    fig.patch.set_facecolor("white")

    gs = fig.add_gridspec(1, 5, width_ratios=[1.35, 1.0, 1.0, 1.15, 0.07], wspace=0.20)

    ax_left = fig.add_subplot(gs[0, 0])
    ax_img_a = fig.add_subplot(gs[0, 1])
    ax_img_b = fig.add_subplot(gs[0, 2])
    ax_hex = fig.add_subplot(gs[0, 3])
    cax = fig.add_subplot(gs[0, 4])

    def plot_ring(ax, ring, label, color):
        xs = [p[0] for p in ring]
        ys = [p[1] for p in ring]
        ax.plot(xs, ys, marker="o", markersize=2.5, linewidth=2.2, color=color, label=label)

    plot_ring(ax_left, a_ring, f"{sensor_a} footprint", "#d55e5e")
    plot_ring(ax_left, b_ring, f"{sensor_b} footprint", "#4c9fd6")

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

    all_x = [p[0] for p in a_ring] + [p[0] for p in b_ring]
    all_y = [p[1] for p in a_ring] + [p[1] for p in b_ring]
    xmin, xmax = min(all_x), max(all_x)
    ymin, ymax = min(all_y), max(all_y)
    padx = (xmax - xmin) * 0.05 if xmax > xmin else 0.1
    pady = (ymax - ymin) * 0.05 if ymax > ymin else 0.1
    ax_left.set_xlim(xmin - padx, xmax + padx)
    ax_left.set_ylim(ymin - pady, ymax + pady)

    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad(color="white")

    label_a = _sensor_primary_plot_label(sensor_a)
    label_b = _sensor_primary_plot_label(sensor_b)

    ax_img_a.set_title(f"{sensor_a} Overlap [{label_a}]")
    ax_img_a.imshow(p_a, cmap=cmap, vmin=vmin, vmax=vmax)
    ax_img_a.axis("off")

    ax_img_b.set_title(f"{sensor_b} Overlap [{label_b}]")
    im = ax_img_b.imshow(p_b, cmap=cmap, vmin=vmin, vmax=vmax)
    ax_img_b.axis("off")

    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Radiance")

    hb = plot_hexbin(ax_hex, x, y,
                     x_label=f"{sensor_a} Radiance ({label_a})",
                     y_label=f"{sensor_b} Radiance ({label_b})")
    fig.colorbar(hb, ax=ax_hex, label="log10(count)")

    fig.suptitle(f"Underfly {sensor_a} [{a_pathrow}] / {sensor_b} [{b_pathrow}]", y=0.98, fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    log("figure", f"Saved -> {out_png}")
    log("hexbin", f"{sensor_a} vs {sensor_b} N={x.size:,}")


def _read_pairs_from_csv(csv_path: str) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        rows = list(reader)

    if not rows:
        return pairs

    header = [c.strip().lower() for c in rows[0]]
    if "id1" in header and "id2" in header:
        i1 = header.index("id1")
        i2 = header.index("id2")
        for r in rows[1:]:
            if not r or len(r) <= max(i1, i2):
                continue
            a = r[i1].strip()
            b = r[i2].strip()
            if a and b:
                pairs.append((a, b))
        return pairs

    for r in rows:
        if not r or len(r) < 2:
            continue
        a = r[0].strip()
        b = r[1].strip()
        if a and b:
            pairs.append((a, b))
    return pairs


def _safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)


def _ensure_link_or_copy(src: str, dst: str, overwrite: bool = False) -> None:
    os.makedirs(os.path.dirname(dst), exist_ok=True)

    if os.path.lexists(dst):
        if overwrite:
            try:
                os.remove(dst)
            except IsADirectoryError:
                pass
        else:
            return

    try:
        os.link(src, dst)
        return
    except Exception:
        pass

    with open(src, "rb") as fsrc, open(dst, "wb") as fdst:
        while True:
            buf = fsrc.read(1 << 20)
            if not buf:
                break
            fdst.write(buf)


def main():
    ap = argparse.ArgumentParser(
        description=(
            "Download full-scene thermal radiance products from Earth Engine and make overlap/1:1 plots "
            "for L4/L5, L5/L7, L7/L8, or any supported pair among L4/L5/L7/L8."
        )
    )

    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--csv", help="CSV with two Landsat IDs per row; order does not matter.")
    mode.add_argument("--id1", help="Single-pair mode: first Landsat product ID")
    mode.add_argument("--search", action="store_true", help="Search mode: discover pairs from a date window")

    ap.add_argument("--id2", help="Single-pair mode: second Landsat product ID")

    ap.add_argument("--sensor-a", help="Search mode: first sensor (L4/L5/L7/L8)")
    ap.add_argument("--sensor-b", help="Search mode: second sensor (L4/L5/L7/L8)")
    ap.add_argument("--start-date", help="Search mode start date (YYYY-MM-DD)")
    ap.add_argument("--end-date", help="Search mode end date (YYYY-MM-DD)")
    ap.add_argument("--search-tier-a", default="T1", choices=["T1", "T2"], help="Search collection tier for sensor A")
    ap.add_argument("--search-tier-b", default="T1", choices=["T1", "T2"], help="Search collection tier for sensor B")
    ap.add_argument("--max-pairs", type=int, default=DEFAULT_MAX_PAIRS, help="Maximum number of discovered search pairs")

    ap.add_argument("--out-root", default=DEFAULT_OUT_ROOT, help="Root output directory")
    ap.add_argument("--scale", type=float, default=SCALE_M_DEFAULT, help="Export scale in meters")
    ap.add_argument("--mask-max", type=int, default=MASK_MAX_DEFAULT, help="Mask max value")
    ap.add_argument("--water-erode-px", type=int, default=DEFAULT_WATER_ERODE_PX)
    ap.add_argument("--cloud-dilate-px", type=int, default=DEFAULT_CLOUD_DILATE_PX)
    ap.add_argument("--bin", type=int, default=DEFAULT_BIN, help="Binning block size. Use 1 to disable.")
    ap.add_argument("--bin-valid-frac", type=float, default=DEFAULT_BIN_VALID_FRAC, help="Min valid frac per bin.")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite preexisting TIFFs, pair copies/links, and plots.")

    args = ap.parse_args()

    sensor_a: Optional[str] = None
    sensor_b: Optional[str] = None

    if args.search:
        if not args.sensor_a or not args.sensor_b or not args.start_date or not args.end_date:
            raise RuntimeError("--search requires --sensor-a, --sensor-b, --start-date, and --end-date")
        sensor_a = _canonical_sensor(args.sensor_a)
        sensor_b = _canonical_sensor(args.sensor_b)

        rows_a = _search_images(sensor_a, args.start_date, args.end_date, tier=args.search_tier_a)
        rows_b = _search_images(sensor_b, args.start_date, args.end_date, tier=args.search_tier_b)

        if not rows_a:
            raise RuntimeError(f"No {sensor_a} scenes found from {args.start_date} to {args.end_date}")
        if not rows_b:
            raise RuntimeError(f"No {sensor_b} scenes found from {args.start_date} to {args.end_date}")

        log("search", f"{sensor_a}: {len(rows_a)} scene(s)")
        log("search", f"{sensor_b}: {len(rows_b)} scene(s)")

        pairs_raw = _pair_search_results(rows_a, rows_b, max_pairs=args.max_pairs)
        if not pairs_raw:
            raise RuntimeError(f"No same-path/row {sensor_a}/{sensor_b} pairs found in {args.start_date}..{args.end_date}")
        log("search", f"paired {len(pairs_raw)} candidate pair(s)")

    elif args.csv:
        pairs_raw = _read_pairs_from_csv(args.csv)
        if not pairs_raw:
            raise RuntimeError(f"No valid pairs found in CSV: {args.csv}")
        log("csv", f"Loaded {len(pairs_raw)} pairs from {args.csv}")
    else:
        if not args.id1 or not args.id2:
            raise RuntimeError("Single-pair mode requires --id1 and --id2")
        pairs_raw = [(args.id1, args.id2)]

    out_root = args.out_root
    os.makedirs(out_root, exist_ok=True)

    scene_cache = os.path.join(out_root, SCENE_CACHE_DIRNAME)
    os.makedirs(scene_cache, exist_ok=True)

    init_ee(PROJECT_ID)
    sess = _session()

    def fetch_fullscene_cached(sensor: str, pid_any: str) -> Tuple[str, Dict[str, Any], ee.Geometry, str]:
        sensor = _canonical_sensor(sensor)
        img, pid_l1 = _get_l1_by_product_id(sensor, pid_any)
        log("id", f"{sensor}: input={pid_any} -> using L1={pid_l1}")

        export_img, region_geom, region_geojson, coeffs = _build_export_image_fullscene_radiance(
            img, scale_m=args.scale, mask_max=args.mask_max, sensor=sensor,
        )

        log("coeff", f"{pid_l1} coeffs: {coeffs}")

        out_tif = os.path.join(scene_cache, f"{pid_l1}_FULL_RAD_{int(args.scale)}m.tif")
        tmp_dir = os.path.join(scene_cache, f"tmp_{pid_l1}")
        os.makedirs(tmp_dir, exist_ok=True)

        _export_final_only(
            sess=sess,
            img=export_img,
            region_geojson=region_geojson,
            out_tif_path=out_tif,
            label=f"{sensor}_FULL",
            tmp_dir=tmp_dir,
            scale_m=args.scale,
            overwrite=args.overwrite,
        )

        try:
            if os.path.isdir(tmp_dir) and not os.listdir(tmp_dir):
                os.rmdir(tmp_dir)
        except Exception:
            pass

        return out_tif, region_geojson, region_geom, pid_l1

    failures = 0
    for idx, (raw_a, raw_b) in enumerate(pairs_raw):
        try:
            pid_a = extract_product_id(raw_a)
            pid_b = extract_product_id(raw_b)

            if sensor_a and sensor_b:
                pid_a, pid_b = _normalize_pair(pid_a, pid_b, sensor_a=sensor_a, sensor_b=sensor_b)
                pair_sensor_a = sensor_a
                pair_sensor_b = sensor_b
            else:
                pair_sensor_a = _sensor_from_pid(pid_a)
                pair_sensor_b = _sensor_from_pid(pid_b)

            log("pair", f"[{idx + 1}/{len(pairs_raw)}] {pair_sensor_a}={pid_a} | {pair_sensor_b}={pid_b}")

            a_tif_cache, a_geo, a_geom, a_pid_l1 = fetch_fullscene_cached(pair_sensor_a, pid_a)
            b_tif_cache, b_geo, b_geom, b_pid_l1 = fetch_fullscene_cached(pair_sensor_b, pid_b)

            a_pathrow = _pathrow_label(a_pid_l1)
            b_pathrow = _pathrow_label(b_pid_l1)

            pair_name = _safe_name(f"{a_pid_l1}__{b_pid_l1}")
            pair_dir = os.path.join(out_root, pair_name)
            os.makedirs(pair_dir, exist_ok=True)

            a_tif_pair = os.path.join(pair_dir, f"{pair_sensor_a}_FULL_RAD_{int(args.scale)}m.tif")
            b_tif_pair = os.path.join(pair_dir, f"{pair_sensor_b}_FULL_RAD_{int(args.scale)}m.tif")
            _ensure_link_or_copy(a_tif_cache, a_tif_pair, overwrite=args.overwrite)
            _ensure_link_or_copy(b_tif_cache, b_tif_pair, overwrite=args.overwrite)

            ov_geo = None
            try:
                inter = ee.Geometry(a_geom).intersection(ee.Geometry(b_geom), 1)
                ov_geo = getinfo_retry(inter, "overlap geometry")
            except Exception as e:
                log("warn", f"Could not compute overlap polygon in EE (will plot footprints only): {e}")

            out_png = os.path.join(pair_dir, f"{pair_name}_{pair_sensor_a}_VS_{pair_sensor_b}_RAD.png")
            if args.overwrite and os.path.exists(out_png):
                try:
                    os.remove(out_png)
                except Exception:
                    pass

            make_figure_overlap_plus_1to1(
                out_png=out_png,
                a_geojson=a_geo,
                b_geojson=b_geo,
                ov_geojson=ov_geo,
                a_tif=a_tif_pair,
                b_tif=b_tif_pair,
                sensor_a=pair_sensor_a,
                sensor_b=pair_sensor_b,
                mask_max=args.mask_max,
                water_erode_px=args.water_erode_px,
                cloud_dilate_px=args.cloud_dilate_px,
                bin_sz=args.bin,
                bin_valid_frac=args.bin_valid_frac,
                a_pathrow=a_pathrow,
                b_pathrow=b_pathrow,
            )

        except Exception as e:
            failures += 1
            log("error", f"Pair failed [{idx + 1}/{len(pairs_raw)}]: {e}")

    if failures:
        raise SystemExit(f"Completed with failures: {failures}/{len(pairs_raw)}")
    log("done", f"All pairs completed: {len(pairs_raw)}")


if __name__ == "__main__":
    main()
