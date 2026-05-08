#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
underfly_all_pairs.py
ag4933@rit.edu
"""

import os
import csv
import argparse
import importlib.util
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
HELPER_CANDIDATES = [
    HERE / "underfly_filter.py"
]


def _load_helper_module():
    for path in HELPER_CANDIDATES:
        if path.exists():
            spec = importlib.util.spec_from_file_location("underfly_helper", str(path))
            if spec is None or spec.loader is None:
                continue
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod, path
    raise RuntimeError(
        "Could not find underfly_filter.py in the same directory."
    )


HELPER, HELPER_PATH = _load_helper_module()


def log(stage: str, msg: str) -> None:
    print(f"[{stage}] {msg}", flush=True)


extract_product_id = HELPER.extract_product_id
_candidate_l1_pids_from_any = HELPER._candidate_l1_pids_from_any
_safe_name = HELPER._safe_name
read_csv_rows = HELPER.read_csv_rows
analyze_overlap_arrays = HELPER.analyze_overlap_arrays
compute_xy_metrics = HELPER.compute_xy_metrics
plot_hexbin = HELPER.plot_hexbin
HEXBIN_MIN_VALID_RAD = HELPER.HEXBIN_MIN_VALID_RAD
SCENE_CACHE_DIRNAME = HELPER.SCENE_CACHE_DIRNAME


BAND_LABELS = {1: "B10", 2: "B11"}


def locate_cached_tif(scene_cache: Path, pid_any: str, scale_m: float) -> Tuple[Path, str]:
    pid_any = extract_product_id(pid_any)
    candidates = _candidate_l1_pids_from_any(pid_any)
    scale_tag = f"_{int(scale_m)}m.tif"

    for cand in candidates:
        exact = scene_cache / f"{_safe_name(cand)}_FULL_RAD_{int(scale_m)}m.tif"
        if exact.exists():
            return exact, cand

    # fallback: looser scan in case exact naming differs slightly
    for cand in candidates:
        hits = sorted(scene_cache.glob(f"{_safe_name(cand)}_FULL_RAD_*m.tif"))
        if hits:
            return hits[0], cand

    raise FileNotFoundError(
        f"Could not find cached TIFF for {pid_any}. Tried L1 candidates: {candidates} in {scene_cache}"
    )


def _concat_or_empty(parts: List[np.ndarray]) -> np.ndarray:
    if not parts:
        return np.empty((0,), dtype=np.float32)

    cleaned: List[np.ndarray] = []
    for arr in parts:
        a = np.asanyarray(arr)
        if a.size == 0:
            continue
        cleaned.append(a.ravel().astype(np.float32, copy=False))

    if not cleaned:
        return np.empty((0,), dtype=np.float32)
    return np.concatenate(cleaned, axis=0).astype(np.float32, copy=False)


def write_combined_plot(
    out_png: Path,
    b10_x: np.ndarray,
    b10_y: np.ndarray,
    b11_x: np.ndarray,
    b11_y: np.ndarray,
    title: str,
) -> Dict[str, Any]:
    fig = plt.figure(figsize=(16, 7), dpi=170)
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(1, 4, width_ratios=[1.0, 0.06, 1.0, 0.06], wspace=0.18)

    ax1 = fig.add_subplot(gs[0, 0])
    cax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])
    cax2 = fig.add_subplot(gs[0, 3])

    metrics_out: Dict[str, Any] = {}

    if b10_x.size >= 2:
        hb1 = plot_hexbin(ax1, b10_x, b10_y, "L8 Radiance (B10)", "L9 Radiance (B10)")
        fig.colorbar(hb1, cax=cax1, label="log10(count)")
        ax1.set_title("Combined B10")
        metrics_out["B10"] = compute_xy_metrics(b10_x, b10_y)
    else:
        ax1.text(0.5, 0.5, "No valid B10 data", ha="center", va="center")
        ax1.set_axis_off()
        cax1.set_axis_off()
        metrics_out["B10"] = None

    if b11_x.size >= 2:
        hb2 = plot_hexbin(ax2, b11_x, b11_y, "L8 Radiance (B11)", "L9 Radiance (B11)")
        fig.colorbar(hb2, cax=cax2, label="log10(count)")
        ax2.set_title("Combined B11")
        metrics_out["B11"] = compute_xy_metrics(b11_x, b11_y)
    else:
        ax2.text(0.5, 0.5, "No valid B11 data", ha="center", va="center")
        ax2.set_axis_off()
        cax2.set_axis_off()
        metrics_out["B11"] = None

    fig.suptitle(title, fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return metrics_out


def bandmetrics_to_row(label: str, bm) -> Dict[str, Any]:
    if bm is None:
        return {"band": label}
    d = {
        "band": label,
        "n": bm.n,
        "r": bm.r,
        "r2": bm.r2,
        "ols_slope": bm.ols_slope,
        "ols_intercept": bm.ols_intercept,
        "rma_slope": bm.rma_slope,
        "rma_intercept": bm.rma_intercept,
        "bias": bm.bias,
        "rmsd": bm.rmsd,
        "norm_rmsd": bm.norm_rmsd,
        "x_min": bm.x_min,
        "x_max": bm.x_max,
        "y_min": bm.y_min,
        "y_max": bm.y_max,
    }
    return d


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Aggregate all underfly scene-pair comparison points into one combined plot using cached TIFFs."
    )
    ap.add_argument("--csv", required=True, help="Input CSV in the same format as L8_L9_underfly.csv")
    ap.add_argument("--out-root", required=True, help="Root directory that already contains _scene_cache")
    ap.add_argument("--scale", type=float, default=210, help="Cached TIFF scale in meters")
    ap.add_argument("--mask-max", type=int, default=getattr(HELPER, "MASK_MAX_DEFAULT", 65535))
    ap.add_argument("--water-erode-px", type=int, default=getattr(HELPER, "DEFAULT_WATER_ERODE_PX", 50))
    ap.add_argument("--cloud-dilate-px", type=int, default=getattr(HELPER, "DEFAULT_CLOUD_DILATE_PX", 100))
    ap.add_argument("--bin", type=int, default=getattr(HELPER, "DEFAULT_BIN", 7))
    ap.add_argument("--bin-valid-frac", type=float, default=getattr(HELPER, "DEFAULT_BIN_VALID_FRAC", 0.70))
    ap.add_argument("--limit", type=int, default=0, help="Optional limit for quick tests. 0 = all rows")
    ap.add_argument(
        "--use-filtered-csv",
        help="Optional filtered CSV to restrict aggregation to a previously accepted subset instead of all input rows.",
    )
    args = ap.parse_args()

    header, rows = read_csv_rows(args.use_filtered_csv or args.csv)
    if not rows:
        raise RuntimeError("No rows found in input CSV.")
    if args.limit > 0:
        rows = rows[: args.limit]

    for col in ("l8_id", "l9_id"):
        if col not in header:
            raise RuntimeError(f"Input CSV must contain column '{col}'")

    out_root = Path(args.out_root)
    scene_cache = out_root / SCENE_CACHE_DIRNAME
    if not scene_cache.exists():
        raise RuntimeError(f"Scene cache does not exist: {scene_cache}")

    combined_dir = out_root / "combined_all_pairs"
    combined_dir.mkdir(parents=True, exist_ok=True)

    b10_x_parts: List[np.ndarray] = []
    b10_y_parts: List[np.ndarray] = []
    b11_x_parts: List[np.ndarray] = []
    b11_y_parts: List[np.ndarray] = []
    contribution_rows: List[Dict[str, Any]] = []

    for idx, row in enumerate(rows, start=1):
        l8_raw = str(row["l8_id"]).strip()
        l9_raw = str(row["l9_id"]).strip()
        log("pair", f"[{idx}/{len(rows)}] {l8_raw} | {l9_raw}")

        rec: Dict[str, Any] = dict(row)
        rec.update(
            {
                "status": "ERROR",
                "l8_cached_pid": "",
                "l9_cached_pid": "",
                "l8_tif": "",
                "l9_tif": "",
                "n_b10": 0,
                "n_b11": 0,
                "error": "",
            }
        )

        try:
            l8_tif, l8_pid_l1 = locate_cached_tif(scene_cache, l8_raw, args.scale)
            l9_tif, l9_pid_l1 = locate_cached_tif(scene_cache, l9_raw, args.scale)
            rec["l8_cached_pid"] = l8_pid_l1
            rec["l9_cached_pid"] = l9_pid_l1
            rec["l8_tif"] = str(l8_tif)
            rec["l9_tif"] = str(l9_tif)

            for band_index in (1, 2):
                _p8, _p9, x, y, metrics = analyze_overlap_arrays(
                    str(l8_tif),
                    str(l9_tif),
                    mask_max=args.mask_max,
                    water_erode_px=args.water_erode_px,
                    cloud_dilate_px=args.cloud_dilate_px,
                    bin_sz=args.bin,
                    bin_valid_frac=args.bin_valid_frac,
                    rad_band_index=band_index,
                )
                if band_index == 1:
                    b10_x_parts.append(x)
                    b10_y_parts.append(y)
                    rec["n_b10"] = int(metrics.n)
                    rec["r_b10"] = float(metrics.r)
                    rec["r2_b10"] = float(metrics.r2)
                    rec["rma_slope_b10"] = float(metrics.rma_slope)
                    rec["norm_rmsd_b10"] = float(metrics.norm_rmsd)
                else:
                    b11_x_parts.append(x)
                    b11_y_parts.append(y)
                    rec["n_b11"] = int(metrics.n)
                    rec["r_b11"] = float(metrics.r)
                    rec["r2_b11"] = float(metrics.r2)
                    rec["rma_slope_b11"] = float(metrics.rma_slope)
                    rec["norm_rmsd_b11"] = float(metrics.norm_rmsd)

            rec["status"] = "OK"
            rec["error"] = ""
            log(
                "keep",
                f"[{idx}/{len(rows)}] added B10 N={rec['n_b10']:,}, B11 N={rec['n_b11']:,}",
            )

        except Exception as e:
            rec["status"] = "ERROR"
            rec["error"] = str(e)
            log("warn", f"[{idx}/{len(rows)}] skip -> {e}")

        contribution_rows.append(rec)

    b10_x = _concat_or_empty(b10_x_parts)
    b10_y = _concat_or_empty(b10_y_parts)
    b11_x = _concat_or_empty(b11_x_parts)
    b11_y = _concat_or_empty(b11_y_parts)

    if b10_x.size == 0 and b11_x.size == 0:
        raise RuntimeError("No valid aggregated points were found. Check cache paths and masking/binning settings.")

    plot_path = combined_dir / "combined_underfly_hexbin.png"
    metrics_map = write_combined_plot(
        plot_path,
        b10_x,
        b10_y,
        b11_x,
        b11_y,
        title=f"Combined Underfly L8/L9 1:1 Plot ({len(rows)} input rows)",
    )

    metrics_csv = combined_dir / "combined_band_metrics.csv"
    with open(metrics_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "band",
                "n",
                "r",
                "r2",
                "ols_slope",
                "ols_intercept",
                "rma_slope",
                "rma_intercept",
                "bias",
                "rmsd",
                "norm_rmsd",
                "x_min",
                "x_max",
                "y_min",
                "y_max",
            ],
        )
        writer.writeheader()
        writer.writerow(bandmetrics_to_row("B10", metrics_map.get("B10")))
        writer.writerow(bandmetrics_to_row("B11", metrics_map.get("B11")))

    contrib_csv = combined_dir / "combined_scene_contributions.csv"
    contrib_fields: List[str] = []
    seen = set()
    for row in contribution_rows:
        for k in row.keys():
            if k not in seen:
                seen.add(k)
                contrib_fields.append(k)
    with open(contrib_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=contrib_fields)
        writer.writeheader()
        writer.writerows(contribution_rows)

    npz_path = combined_dir / "combined_points.npz"
    np.savez_compressed(npz_path, b10_x=b10_x, b10_y=b10_y, b11_x=b11_x, b11_y=b11_y)

    ok_rows = sum(1 for r in contribution_rows if r.get("status") == "OK")
    log("write", f"plot -> {plot_path}")
    log("write", f"metrics -> {metrics_csv}")
    log("write", f"scene contributions -> {contrib_csv}")
    log("write", f"points -> {npz_path}")
    log(
        "done",
        f"Processed {len(rows)} rows, successfully aggregated {ok_rows} scenes. "
        f"B10 N={b10_x.size:,}, B11 N={b11_x.size:,}. Helper={HELPER_PATH.name}",
    )


if __name__ == "__main__":
    main()
