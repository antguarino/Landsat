#!/usr/bin/env python3
"""
Step 2: Process an existing CSV of Landsat underfly pairs.

The CSV only needs two product ID columns per row. Header names do not need to be perfect;
core_underfly.py searches each row for Landsat product IDs.

Example:
    python process_pairs.py --csv example_L8_L9_underfly.csv --out-root outputs/L8_L9 --scale 210
"""

import argparse
import sys
import core_underfly as core
from config import DEFAULT_SCALE_M, MASK_MAX, WATER_ERODE_PX, CLOUD_DILATE_PX, BIN_SIZE, BIN_VALID_FRAC


def main() -> None:
    ap = argparse.ArgumentParser(description="Process a CSV of Landsat underfly pairs.")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--scale", type=float, default=DEFAULT_SCALE_M)
    ap.add_argument("--mask-max", type=int, default=MASK_MAX)
    ap.add_argument("--water-erode-px", type=int, default=WATER_ERODE_PX)
    ap.add_argument("--cloud-dilate-px", type=int, default=CLOUD_DILATE_PX)
    ap.add_argument("--bin", type=int, default=BIN_SIZE)
    ap.add_argument("--bin-valid-frac", type=float, default=BIN_VALID_FRAC)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    sys.argv = [
        "core_underfly.py",
        "--csv", args.csv,
        "--out-root", args.out_root,
        "--scale", str(args.scale),
        "--mask-max", str(args.mask_max),
        "--water-erode-px", str(args.water_erode_px),
        "--cloud-dilate-px", str(args.cloud_dilate_px),
        "--bin", str(args.bin),
        "--bin-valid-frac", str(args.bin_valid_frac),
    ]
    if args.overwrite:
        sys.argv.append("--overwrite")
    core.main()


if __name__ == "__main__":
    main()
