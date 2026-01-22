"""
Cricket Player Detection & Tracking Module
==========================================
Optimized for detecting all 15 players on a cricket field with stable ID tracking.

Key Improvements:
- ReID enabled for stable player tracking across frames
- Lower confidence threshold to detect distant players
- Optimized tracker parameters to reduce ID switching
- Proper coordinate extraction for Bird's Eye View analysis
"""

import cv2
import csv
import os
import logging
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import numpy as np

# Setup Logger
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - [%(name)s] - %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger("CricketTracker")


# ============================================================================
# TRACKER CONFIGURATION
# ============================================================================

# Optimized BoT-SORT config with ReID ENABLED for stable tracking
# NOTE: 'model: auto' is REQUIRED when with_reid is True (ultralytics 8.3+)
BOTSORT_REID_CONFIG = """
tracker_type: botsort
track_high_thresh: 0.25
track_low_thresh: 0.1
new_track_thresh: 0.2
track_buffer: 60       # Reduced: Don't hold lost IDs too long (prevents cross-field jumps)
match_thresh: 0.8      # Slightly stricter
gmc_method: sparseOptFlow
proximity_thresh: 0.4  # Strict: Only match if VERY close to previous location
appearance_thresh: 0.2 # Strict: Only match if appearance is very similar
with_reid: True
model: auto
fuse_score: True
"""

# ByteTrack config - Alternative for faster processing
BYTETRACK_CONFIG = """
tracker_type: bytetrack
track_high_thresh: 0.25
track_low_thresh: 0.1
new_track_thresh: 0.2
track_buffer: 90
match_thresh: 0.8
fuse_score: True
"""

# Detection parameters optimized for cricket field
DETECTION_CONFIG = {
    'imgsz': 1280,       # High resolution for distant players
    'conf': 0.1,        # 0.15 is balanced for distant players without excessive noise
    'iou': 0.4,          # Balanced IoU for overlapping detections
    'classes': [0],      # Person class only
}


def create_tracker_config(config_name: str = "botsort_reid") -> str:
    """
    Create tracker configuration file.
    
    Args:
        config_name: 'botsort_reid' (recommended) or 'bytetrack'
        
    Returns:
        Path to created config file
    """
    configs = {
        'botsort_reid': BOTSORT_REID_CONFIG,
        'bytetrack': BYTETRACK_CONFIG,
    }
    
    config_content = configs.get(config_name, BOTSORT_REID_CONFIG)
    config_path = f"{config_name}_tracker.yaml"
    
    with open(config_path, "w") as f:
        f.write(config_content)
    
    logger.info(f"Created tracker config: {config_path}")
    return config_path


# ============================================================================
# VIDEO UTILITIES
# ============================================================================

def get_video_profile(video_path: str) -> Dict:
    """
    Extract comprehensive video metadata.
    
    Args:
        video_path: Path to video file
        
    Returns:
        Dictionary with video properties
    """
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration_sec = frame_count / fps if fps > 0 else 0
    
    # Codec
    fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
    fourcc = "".join([chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4)])
    
    # File metrics
    file_size_bytes = os.path.getsize(video_path) if os.path.exists(video_path) else 0
    file_size_mb = round(file_size_bytes / (1024 * 1024), 2)
    
    profile = {
        "fps": round(fps, 2),
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "resolution": f"{width}x{height}",
        "duration_sec": round(duration_sec, 2),
        "duration_min": round(duration_sec / 60, 2),
        "codec": fourcc,
        "file_size_mb": file_size_mb,
    }
    
    cap.release()
    return profile


# ============================================================================
# MAIN TRACKING PIPELINE
# ============================================================================

def run_tracking_pipeline(
    video_path: str,
    output_dir: str = "output",
    skip_rate: int = 0,
    max_frames: int = 500,
    tracker_type: str = "botsort_reid",
    model_path: str = "yolo11l.pt",
    save_video: bool = True,
    verbose: bool = True
) -> Tuple[str, List[Dict]]:
    """
    Run the complete player detection and tracking pipeline.
    
    Args:
        video_path: Path to input video
        output_dir: Directory for outputs
        skip_rate: Frame skip rate (0 = process all)
        max_frames: Maximum frames to process
        tracker_type: 'botsort_reid' (recommended) or 'bytetrack'
        model_path: Path to YOLO model
        save_video: Whether to save annotated video
        verbose: Enable detailed logging
        
    Returns:
        Tuple of (output_path, tracking_data)
    """
    # Lazy import to avoid loading YOLO until needed
    from ultralytics import YOLO
    
    # Validation
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")
    
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(output_dir, f"run_{timestamp}")
    os.makedirs(output_path, exist_ok=True)
    logger.info(f"Output directory: {output_path}")
    
    # Create tracker config
    tracker_config_path = create_tracker_config(tracker_type)
    
    # Initialize model
    logger.info(f"Loading model: {model_path}")
    model = YOLO(model_path)
    
    # Video setup
    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    # Output paths
    video_output_path = os.path.join(output_path, 'tracking_output.mp4')
    csv_output_path = os.path.join(output_path, 'tracking_results.csv')
    
    # Video writer
    out = None
    if save_video:
        out = cv2.VideoWriter(
            video_output_path,
            cv2.VideoWriter_fourcc(*'mp4v'),
            fps,
            (width, height)
        )
    
    # Tracking data storage
    tracking_data = []
    total_frames_read = 0
    processed_frames = 0
    
    # Detection stats
    max_players_detected = 0
    detection_counts = []
    
    logger.info(f"Starting Pipeline | Tracker: {tracker_type} | Skip Rate: {skip_rate}")
    logger.info(f"Detection Config: imgsz={DETECTION_CONFIG['imgsz']}, conf={DETECTION_CONFIG['conf']}, iou={DETECTION_CONFIG['iou']}")
    
    while cap.isOpened():
        ret, frame = cap.read()
        
        # STOP CONDITION: Stop when we reach max_frames in the video OR end of file
        if not ret or total_frames_read >= max_frames:
            break
        
        current_frame_index = total_frames_read
        total_frames_read += 1
        
        # Skip logic
        if current_frame_index % (skip_rate + 1) != 0:
            continue
        
        processed_frames += 1
        
        # Run tracking with optimized parameters
        results = model.track(
            frame,
            persist=True,
            tracker=tracker_config_path,
            classes=DETECTION_CONFIG['classes'],
            imgsz=DETECTION_CONFIG['imgsz'],
            conf=DETECTION_CONFIG['conf'],
            iou=DETECTION_CONFIG['iou'],
            verbose=False
        )
        
        current_player_count = 0
        
        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.int().cpu().tolist()
            track_ids = results[0].boxes.id.int().cpu().tolist()
            confidences = results[0].boxes.conf.cpu().tolist()
            current_player_count = len(track_ids)
            
            for box, track_id, conf in zip(boxes, track_ids, confidences):
                x1, y1, x2, y2 = box
                
                # Calculate center and feet position for BEV
                cx = int((x1 + x2) / 2)
                cy = int(y2)  # Bottom of bounding box = feet position
                
                # Store tracking data
                tracking_data.append({
                    'frame_index': current_frame_index,
                    'track_id': track_id,
                    'confidence': round(conf, 3),
                    'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                    'cx': cx, 'cy': cy,
                    'width': x2 - x1,
                    'height': y2 - y1
                })
                
                # Draw visuals
                if save_video:
                    color = get_color_for_id(track_id)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
                    cv2.putText(
                        frame, f"ID:{track_id}",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
                    )
        
        # Update stats
        detection_counts.append(current_player_count)
        max_players_detected = max(max_players_detected, current_player_count)
        
        # Draw frame stats
        if save_video:
            cv2.putText(frame, f"Frame: {current_frame_index}", (20, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(frame, f"Players: {current_player_count}", (20, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            out.write(frame)
        
        # Logging
        if verbose and processed_frames % 20 == 0:
            logger.info(f"Video Frame {current_frame_index} (Done {processed_frames} detections): {current_player_count} players found")
    
    # Save CSV
    if tracking_data:
        save_tracking_csv(tracking_data, csv_output_path)
        logger.info(f"CSV saved: {csv_output_path} ({len(tracking_data)} detections)")
    
    # Cleanup
    cap.release()
    if out:
        out.release()
        logger.info(f"Video saved: {video_output_path}")
    
    # Summary statistics
    unique_ids = set(d['track_id'] for d in tracking_data)
    avg_players = sum(detection_counts) / len(detection_counts) if detection_counts else 0
    
    logger.info("=" * 50)
    logger.info("TRACKING SUMMARY")
    logger.info("=" * 50)
    logger.info(f"Total Frames Processed: {processed_frames}")
    logger.info(f"Total Unique IDs: {len(unique_ids)}")
    logger.info(f"Max Players in Single Frame: {max_players_detected}")
    logger.info(f"Average Players per Frame: {avg_players:.1f}")
    logger.info(f"Output Directory: {output_path}")
    logger.info("=" * 50)
    
    return output_path, tracking_data


def get_color_for_id(track_id: int) -> Tuple[int, int, int]:
    """Generate consistent color for a track ID."""
    np.random.seed(track_id)
    return tuple(np.random.randint(50, 255, 3).tolist())


def save_tracking_csv(tracking_data: List[Dict], output_path: str) -> None:
    """Save tracking data to CSV file."""
    if not tracking_data:
        return
    
    keys = tracking_data[0].keys()
    with open(output_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(tracking_data)


# ============================================================================
# ANALYSIS FUNCTIONS
# ============================================================================

def analyze_tracking_results(csv_path: str) -> Dict:
    """
    Analyze tracking results CSV for ID switching and detection quality.
    
    Args:
        csv_path: Path to tracking results CSV
        
    Returns:
        Dictionary with analysis results
    """
    import pandas as pd
    
    df = pd.read_csv(csv_path)
    
    unique_ids = sorted(df['track_id'].unique())
    num_unique_ids = len(unique_ids)
    
    # Players per frame analysis
    players_per_frame = df.groupby('frame_index')['track_id'].count()
    
    # ID lifespan analysis
    id_lifespans = df.groupby('track_id')['frame_index'].agg(['min', 'max', 'count'])
    id_lifespans['duration'] = id_lifespans['max'] - id_lifespans['min'] + 1
    
    # ID switching detection
    # New IDs appearing after frame 0 indicate potential switches
    new_ids_after_start = [tid for tid in unique_ids if id_lifespans.loc[tid, 'min'] > 0]
    
    analysis = {
        'total_unique_ids': num_unique_ids,
        'expected_ids': 15,  # Cricket: 11 fielders + 2 batsmen + 2 umpires
        'id_switch_count': max(0, num_unique_ids - 15),
        'max_players_per_frame': players_per_frame.max(),
        'avg_players_per_frame': round(players_per_frame.mean(), 2),
        'min_players_per_frame': players_per_frame.min(),
        'new_ids_after_start': new_ids_after_start,
        'id_lifespans': id_lifespans.to_dict(),
    }
    
    # Print analysis
    print("\n" + "=" * 60)
    print("TRACKING ANALYSIS REPORT")
    print("=" * 60)
    print(f"Total Unique IDs Tracked: {num_unique_ids}")
    print(f"Expected IDs (15 players): 15")
    print(f"Estimated ID Switches: {analysis['id_switch_count']}")
    print(f"\nDetection Stats:")
    print(f"  Max Players/Frame: {analysis['max_players_per_frame']}")
    print(f"  Avg Players/Frame: {analysis['avg_players_per_frame']}")
    print(f"  Min Players/Frame: {analysis['min_players_per_frame']}")
    
    if new_ids_after_start:
        print(f"\nIDs that appeared after frame 0 (potential switches):")
        for tid in new_ids_after_start[:10]:  # Show first 10
            first_frame = id_lifespans.loc[tid, 'min']
            print(f"  ID {tid} first appeared at frame {first_frame}")
        if len(new_ids_after_start) > 10:
            print(f"  ... and {len(new_ids_after_start) - 10} more")
    
    print("=" * 60)
    
    return analysis


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    # Example usage
    VIDEO_PATH = "2025-08-23 19-58-53.mp4"
    
    # Get video profile
    print("\n--- Video Profile ---")
    profile = get_video_profile(VIDEO_PATH)
    for key, value in profile.items():
        print(f"{key}: {value}")
    
    # Run tracking pipeline
    print("\n--- Running Tracking Pipeline ---")
    output_path, tracking_data = run_tracking_pipeline(
        video_path=VIDEO_PATH,
        output_dir="output_optimized",
        skip_rate=0,
        max_frames=500,
        tracker_type="botsort_reid",  # ReID enabled for stable tracking
        model_path="yolo11l.pt",
        save_video=True,
        verbose=True
    )
    
    # Analyze results
    csv_path = os.path.join(output_path, 'tracking_results.csv')
    if os.path.exists(csv_path):
        analyze_tracking_results(csv_path)
