#!/usr/bin/env python3
"""
Step 1: Search Earth Engine for candidate same-path/row Landsat underfly pairs.

Example:
    python search_pairs.py --sensor-a L8 --sensor-b L9 --start-date 2021-11-01 --end-date 2021-11-30 --out-root outputs/L8_L9
"""

import argparse
import core_underfly as core
from config import DEFAULT_SCALE_M, MAX_PAIRS


def main() -> None:
    ap = argparse.ArgumentParser(description="Search for candidate Landsat underfly pairs.")
    ap.add_argument("--sensor-a", required=True, choices=["L4", "L5", "L7", "L8"])
    ap.add_argument("--sensor-b", required=True, choices=["L4", "L5", "L7", "L8"])
    ap.add_argument("--start-date", required=True, help="YYYY-MM-DD")
    ap.add_argument("--end-date", required=True, help="YYYY-MM-DD")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--scale", type=float, default=DEFAULT_SCALE_M)
    ap.add_argument("--max-pairs", type=int, default=MAX_PAIRS)
    args = ap.parse_args()

    # core_underfly's search mode both discovers pairs and processes them.
    # For this project, that is useful because it immediately creates the plots/output.
    import sys
    sys.argv = [
        "core_underfly.py",
        "--search",
        "--sensor-a", args.sensor_a,
        "--sensor-b", args.sensor_b,
        "--start-date", args.start_date,
        "--end-date", args.end_date,
        "--out-root", args.out_root,
        "--scale", str(args.scale),
        "--max-pairs", str(args.max_pairs),
    ]
    core.main()


if __name__ == "__main__":
    main()
