# Landsat Underfly Refactor

This folder is a part-by-part version of the Landsat underfly project.
The heavy processing code lives in `core_underfly.py`; the smaller scripts are simple entry points so the workflow is easier to run and debug.

## Install

```bash
pip install -r requirements.txt
earthengine authenticate
```

Then edit `config.py` if your Earth Engine project ID or default settings are different.

## Recommended workflow

### 1. Process an existing CSV

```bash
python run_pipeline.py process --csv example_L8_L9_underfly.csv --out-root outputs/L8_L9 --scale 210
```

For L7/L8:

```bash
python run_pipeline.py process --csv example_L7_L8_underfly.csv --out-root outputs/L7_L8 --scale 210
```

### 2. Search for new pairs from Earth Engine

```bash
python run_pipeline.py search --sensor-a L8 --sensor-b L9 --start-date 2021-11-01 --end-date 2021-11-30 --out-root outputs/L8_L9 --scale 210
```

### 3. Combine cached outputs into one summary figure

```bash
python run_pipeline.py combine --csv example_L8_L9_underfly.csv --out-root outputs/L8_L9 --scale 210 --out-name combined_L8_L9
```

### 4. Convert all PNG plots into one PDF

```bash
python run_pipeline.py pdf --png-dir outputs/L8_L9 --out outputs/L8_L9_report.pdf
```

## Files

- `config.py`: central values to edit first.
- `core_underfly.py`: main processing engine, adapted from the working all-sensor script.
- `search_pairs.py`: searches and processes new sensor pairs from a date range.
- `process_pairs.py`: processes an existing CSV of pairs.
- `combine_pairs.py`: combines cached outputs into summary B10/B11 plots.
- `make_pdf.py`: converts PNG outputs to one PDF.
- `run_pipeline.py`: simple command-line wrapper for the above steps.

## Notes

Start with `--scale 210` while testing. Once the workflow is confirmed, rerun with `--scale 30` for higher-resolution output.
