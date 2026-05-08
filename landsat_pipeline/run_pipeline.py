#!/usr/bin/env python3
"""
One clean entry point for the underfly workflow.

Typical use:
    python run_pipeline.py process --csv example_L8_L9_underfly.csv --out-root outputs/L8_L9 --scale 210
    python run_pipeline.py combine --csv example_L8_L9_underfly.csv --out-root outputs/L8_L9 --scale 210
    python run_pipeline.py pdf --png-dir outputs/L8_L9 --out outputs/L8_L9_report.pdf
"""

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(script: str, extra_args: list[str]) -> None:
    cmd = [sys.executable, str(HERE / script)] + extra_args
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the Landsat underfly workflow part by part.")
    sub = ap.add_subparsers(dest="command", required=True)

    s = sub.add_parser("search", help="Search for and process candidate pairs from a date window.")
    s.add_argument("--sensor-a", required=True, choices=["L4", "L5", "L7", "L8"])
    s.add_argument("--sensor-b", required=True, choices=["L4", "L5", "L7", "L8"])
    s.add_argument("--start-date", required=True)
    s.add_argument("--end-date", required=True)
    s.add_argument("--out-root", required=True)
    s.add_argument("--scale", default="210")
    s.add_argument("--max-pairs", default="100")

    p = sub.add_parser("process", help="Process an existing pair CSV.")
    p.add_argument("--csv", required=True)
    p.add_argument("--out-root", required=True)
    p.add_argument("--scale", default="210")
    p.add_argument("--water-erode-px", default="50")
    p.add_argument("--cloud-dilate-px", default="100")
    p.add_argument("--bin", default="1")
    p.add_argument("--bin-valid-frac", default="0.70")
    p.add_argument("--overwrite", action="store_true")

    c = sub.add_parser("combine", help="Create combined B10/B11 plots from cached pair outputs.")
    c.add_argument("--csv", required=True)
    c.add_argument("--out-root", required=True)
    c.add_argument("--scale", default="210")

    pdf = sub.add_parser("pdf", help="Collect PNGs into one PDF.")
    pdf.add_argument("--png-dir", required=True)
    pdf.add_argument("--out", required=True)

    args = ap.parse_args()

    if args.command == "search":
        run("search_pairs.py", [
            "--sensor-a", args.sensor_a,
            "--sensor-b", args.sensor_b,
            "--start-date", args.start_date,
            "--end-date", args.end_date,
            "--out-root", args.out_root,
            "--scale", args.scale,
            "--max-pairs", args.max_pairs,
        ])
    elif args.command == "process":
        extra = [
            "--csv", args.csv,
            "--out-root", args.out_root,
            "--scale", args.scale,
            "--water-erode-px", args.water_erode_px,
            "--cloud-dilate-px", args.cloud_dilate_px,
            "--bin", args.bin,
            "--bin-valid-frac", args.bin_valid_frac,
        ]
        if args.overwrite:
            extra.append("--overwrite")
        run("process_pairs.py", extra)
    elif args.command == "combine":
        run("combine_pairs.py", [
            "--csv", args.csv,
            "--out-root", args.out_root,
            "--scale", args.scale,
        ])
    elif args.command == "pdf":
        run("make_pdf.py", [args.png_dir, args.out])


if __name__ == "__main__":
    main()
