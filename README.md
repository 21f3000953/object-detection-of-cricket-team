# Cricket Player Detection and Tracking with Bird's Eye View

## Objective
The objective of this project is to implement a computer vision pipeline capable of detecting most of the players in cricket match footage and assigning consistent, unique IDs to each across the entire video sequence. The solution addresses real-world challenges such as occlusion, motion blur, and similar uniforms. Additionally, the project includes mapping player positions to a top-down view of the field for spatial analysis.

## Key Features
- Player Detection: Uses the YOLO11L model to detect players with high accuracy, optimized for distant subjects using high-resolution inference (imgsz=1280).
- Multi-Object Tracking: Implements BoT-SORT with Re-Identification (ReID) to maintain identity stability and minimize ID switches.
- Bird's Eye View Projection: Maps 2D video coordinates to a top-down ground map using homography-based coordinate transformation.
- Analytics Visualization: Generates positional heatmaps and side-by-side videos showing the original camera view and the projected top view.

## Performance Comparison
The implementation of Re-Identification (ReID) significantly improved the stability of the tracking pipeline. Below is a comparison of the results over a 500-frame sequence:

| Metric | Before (No ReID) | After (With ReID) | Improvement |
| :--- | :--- | :--- | :--- |
| Total Unique IDs | 104 | 23 | 77% reduction |
| Estimated ID Switches | ~90 | 8 | 91% reduction |
| Max Players/Frame | 12-13 | 14 | Improved |
| Avg Players/Frame | ~10.5 | 11.67 | Improved |

### Analysis of Results
- The reduction to 23 unique IDs for 15 expected players indicates that only approximately 8 ID switches occurred throughout the 500-frame test set.
- Achieving a peak of 14 players detected (out of the expected 15) demonstrates high recall for most of the ground.
- Heatmap visualizations show an accurate distribution of player occupancy around the pitch and field.

### Remaining Gaps
- Consistent detection of all 15 players remains a challenge; distant players on the boundary are occasionally missed.
- While significantly reduced, 8 ID switches still occur. Further improvements could involve VLM-based (Vision Language Model) validation.

## Technical Approach

### 1. Detection Model (YOLO11L)
YOLO11 Large was selected to handle the small scale of players in wide-angle cricket footage.
- Configuration: imgsz=1280, conf=0.15, iou=0.4.
- High-resolution inference ensures that players at the far end of the ground are captured more reliably than at standard resolutions.

### 2. Tracking Algorithm (BoT-SORT + ReID)
Initial tracking using purely motion-based association resulted in frequent ID switches.
- Solution: Enabled Deep Re-Identification (ReID).
- The tracker now extracts visual embeddings for each player, allowing identity to be maintained based on appearance when motion patterns or IoU become ambiguous.

### 3. Coordinate Mapping (Homography)
To project player positions onto the Ground Image:
1. Precise coordinates for the pitch corners were identified in the video frame.
2. Corresponding destination points were mapped to the top-down Ground Image.
3. A homography matrix was calculated to transform every (cx, cy) point from the video into (tx, ty) coordinates on the map.

## Project Structure
- 1.ipynb: Main Jupyter notebook for environment setup and pipeline execution.
- cricket_tracker.py: Core module containing detection and tracking logic.
- generate_visualizations.py: Scripts for generating heatmaps and side-by-side BEV videos.
- calibrate_homography.py: Utility to identify and test pitch corner coordinates.
- analyze_tracking.py: CLI tool to calculate ID switches and tracking metrics.

## Installation and Setup

### 1. Install Dependencies
```bash
pip install uv
pip install ultralytics opencv-python lapx pandas numpy matplotlib seaborn
```

## Usage
1. Open bot-sort-ReID.ipynb to run the full pipeline from environment verification to final visualization.
2. Use generate_visualizations.py to regenerate heatmaps or videos from existing tracking CSVs.
3. For new video files, use calibrate_homography.py to determine the correct pitch corners for mapping.

## Future Improvements
- VLM Integration: Incorporating models like Florence-2 or Moondream 2 to validate IDs through natural language descriptions (e.g., "fielder in red cap").
- Segmentation-Driven Tracking: Implementing SAM 2 for more precise tracking of overlapping players.
- Automatic Team Classification: Clustering detections by jersey color to automatically distinguish between batting and fielding teams.
