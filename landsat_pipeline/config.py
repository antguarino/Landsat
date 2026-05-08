"""
Central settings for the Landsat underfly workflow.
Edit these values first before running the scripts.
"""

PROJECT_ID = "ee-landsat-472417"

# Use 210 for quick testing and report plots. Use 30 for final full-resolution work.
DEFAULT_SCALE_M = 210

# Main output folders.
OUTPUT_ROOT_L7_L8 = "outputs/L7_L8"
OUTPUT_ROOT_L8_L9 = "outputs/L8_L9"

# Mask/morphology settings.
MASK_MAX = 65535
WATER_ERODE_PX = 50
CLOUD_DILATE_PX = 100
BIN_SIZE = 1
BIN_VALID_FRAC = 0.70

# Search settings.
MAX_PAIRS = 100
