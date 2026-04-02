"""
Configurable parameters for the Smart Traffic Light Control System.

Adjust these values to fit your camera/video and intersection setup.
"""

# --- Video/Input ---
# Use 0 for default webcam, or provide a path string to a video file
VIDEO_SOURCE: str = "C:/Users/Soura/OneDrive/Desktop/Project1/Vehicle Dataset Sample 1.mp4"

# Number of lanes to monitor (the frame will be split into equal vertical regions)
NUM_LANES: int = 3

# Desired number of clusters for unsupervised density classification
K_CLUSTERS: int = 3

# --- Timing (in seconds) ---
# Base green duration per lane before scaling by density
BASE_GREEN_TIME: float = 8.0

# Yellow time between lane switches
YELLOW_TIME: float = 2.5

# Density multiplier applied to BASE_GREEN_TIME per lane
# Higher density should lead to a higher multiplier
DENSITY_MULTIPLIER: dict[str, float] = {
    "low": 0.8,
    "medium": 1.0,
    "high": 1.5,
}

# Safeguards for green durations
MIN_GREEN_TIME: float = 5.0
MAX_GREEN_TIME: float = 25.0

# --- Detection parameters ---
# Minimum contour area (in pixels) to be considered a vehicle
MIN_CONTOUR_AREA: int = 900

# Morphology kernel sizes for cleanup
MORPH_KERNEL_OPEN: int = 3
MORPH_KERNEL_CLOSE: int = 7

# Optional ROI vertical crop to ignore top/bottom (0.0-1.0 removed from each side)
TOP_CROP_RATIO: float = 0.05
BOTTOM_CROP_RATIO: float = 0.10

# --- Output/Debug ---
SHOW_DEBUG: bool = True
SHOW_FPS: bool = True

# Store vehicle counts and densities to CSV for later analysis
SAVE_CSV: bool = True
CSV_PATH: str = "counts_log.csv"

# Visualization options
WINDOW_NAME: str = "Smart Traffic Light Control"
FONT_SCALE: float = 0.6
FONT_THICKNESS: int = 2


