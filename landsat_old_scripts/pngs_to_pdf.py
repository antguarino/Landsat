#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
pngs_to_pdf.py
ag4933

python pngs_to_pdf.py water_output_7 water_output_7.pdf

Take all of the images in a directory and save them as a single pdf.
"""

import os
import sys
from PIL import Image


def find_pngs(root):
    pngs = []
    for path, _, files in os.walk(root):
        for f in files:
            if f.lower().endswith(".png"):
                pngs.append(os.path.join(path, f))
    pngs.sort()
    return pngs


def pngs_to_pdf(input_dir, output_pdf):

    png_files = find_pngs(input_dir)

    if not png_files:
        raise RuntimeError("No PNG files found.")

    print(f"Found {len(png_files)} PNG files")

    images = []

    for f in png_files:
        img = Image.open(f).convert("RGB")
        images.append(img)

    first = images[0]
    rest = images[1:]

    first.save(
        output_pdf,
        save_all=True,
        append_images=rest
    )

    print(f"Saved PDF -> {output_pdf}")


def main():

    if len(sys.argv) != 3:
        print("Usage: python pngs_to_pdf.py input_folder output.pdf")
        sys.exit(1)

    input_dir = sys.argv[1]
    output_pdf = sys.argv[2]

    if not os.path.isdir(input_dir):
        raise RuntimeError(f"Folder not found: {input_dir}")

    pngs_to_pdf(input_dir, output_pdf)


if __name__ == "__main__":
    main()