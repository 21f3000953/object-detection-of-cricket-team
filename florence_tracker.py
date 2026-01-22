"""
Florence-2 Enhanced Cricket Player Tracking Pipeline
=====================================================
This module combines YOLO detection + BoT-SORT tracking with Florence-2 VLM
for improved re-identification and consistent ID tracking.

Key Features:
- YOLO11L for player detection
- BoT-SORT with ReID for initial tracking
- Florence-2 visual embeddings for enhanced ID validation
- Region descriptions for semantic player identification
- Optimized for CPU with first 100 frames test

Usage:
    python florence_tracker.py --video path/to/video.mp4 --max_frames 100
"""

import cv2
import csv
import os
import logging
import argparse
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import time

# Import Florence-2 ReID module
from florence_reid import Florence2ReID, Florence2TrackerIntegration

# Setup Logger
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - [%(name)s] - %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger("FlorenceTracker")


# ============================================================================
# TRACKER CONFIGURATION (from cricket_tracker.py)
# ============================================================================

# BoT-SORT config with ReID ENABLED
BOTSORT_REID_CONFIG = """
tracker_type: botsort
track_high_thresh: 0.25
track_low_thresh: 0.1
new_track_thresh: 0.2
track_buffer: 90
match_thresh: 0.8
gmc_method: sparseOptFlow
proximity_thresh: 0.5
appearance_thresh: 0.25
with_reid: True
model: auto
fuse_score: True
"""

# Detection parameters optimized for cricket field
DETECTION_CONFIG = {
    'imgsz': 1280,       # High resolution for distant players
    'conf': 0.15,        # Lower confidence to catch all players
    'iou': 0.4,          # Balanced IoU for overlapping detections
    'classes': [0],      # Person class only
}


def create_tracker_config() -> str:
    """Create tracker configuration file."""
    config_path = "botsort_reid_tracker.yaml"
    with open(config_path, "w") as f:
        f.write(BOTSORT_REID_CONFIG)
    return config_path


def get_color_for_id(track_id: int) -> Tuple[int, int, int]:
    """Generate consistent color for a track ID."""
    np.random.seed(track_id)
    return tuple(np.random.randint(50, 255, 3).tolist())


def get_video_profile(video_path: str) -> Dict:
    """Extract video metadata."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    
    profile = {
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    return profile


# ============================================================================
# FLORENCE-2 ENHANCED TRACKING PIPELINE (DYNAMIC TRIGGERING)
# ============================================================================

# Dynamic triggering configuration
DYNAMIC_TRIGGER_CONFIG = {
    'expected_players': 15,      # Cricket: 11 fielders + 2 batsmen + 2 umpires
    'new_id_trigger': True,      # Trigger on new IDs above expected
    'id_gap_frames': 50,         # Trigger if ID reappears after 50 frames (1 sec at 50fps)
    'low_confidence_trigger': 0.20,  # Trigger on very low confidence
    'count_change_trigger': 2,   # Trigger if player count changes by 2+
}

def run_florence_tracking_pipeline(
    video_path: str,
    output_dir: str = "output_florence",
    max_frames: int = 100,
    model_path: str = "yolo11l.pt",
    save_video: bool = True,
    skip_rate: int = 1,
    florence_threshold: float = 0.75,
    expected_players: int = 15,
    verbose: bool = True,
    # Legacy parameter (ignored, using dynamic triggering now)
    florence_process_interval: int = 5,
) -> Tuple[str, List[Dict], Dict]:
    """
    Run the enhanced tracking pipeline with DYNAMIC Florence-2 ReID.
    
    This version uses event-triggered Florence-2 processing instead of 
    fixed intervals. Florence-2 runs only when:
    - First frame (baseline embeddings)
    - New ID appears (> expected_players)
    - ID reappears after long gap
    - Very low confidence detection
    
    Args:
        video_path: Path to input video
        output_dir: Directory for outputs
        max_frames: Maximum frames to process
        model_path: Path to YOLO model
        save_video: Whether to save annotated video
        skip_rate: Process every Nth frame (1 = all, 2 = every 2nd, etc.)
        florence_threshold: Similarity threshold for Florence-2 matching
        expected_players: Expected number of players (for trigger detection)
        verbose: Enable detailed logging
        
    Returns:
        Tuple of (output_path, tracking_data, stats)
    """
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
    tracker_config_path = create_tracker_config()
    
    # Initialize YOLO model
    logger.info(f"Loading YOLO model: {model_path}")
    yolo_model = YOLO(model_path)
    
    # Initialize Florence-2 ReID (for dynamic triggering)
    logger.info("Initializing Florence-2 ReID module (dynamic triggering)...")
    florence_reid = Florence2ReID(device="cpu", cache_embeddings=True)
    
    logger.info(f"  - Skip rate: {skip_rate} (process every {skip_rate} frame(s))")
    logger.info(f"  - Expected players: {expected_players}")
    logger.info(f"  - Dynamic triggering: ON")
    logger.info(f"  - Florence threshold: {florence_threshold}")
    
    # Video setup
    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Adjust FPS for output video based on skip rate
    output_fps = fps // skip_rate
    
    logger.info(f"Video: {width}x{height} @ {fps}fps, {total_frames} total frames")
    logger.info(f"Processing {max_frames} frames with skip_rate={skip_rate}")
    logger.info(f"Effective frames to process: ~{max_frames // skip_rate}")
    
    # Output paths
    video_output_path = os.path.join(output_path, 'tracking_output.mp4')
    csv_output_path = os.path.join(output_path, 'tracking_results.csv')
    csv_florence_path = os.path.join(output_path, 'tracking_results_florence_corrected.csv')
    
    # Video writer
    out = None
    if save_video:
        out = cv2.VideoWriter(
            video_output_path,
            cv2.VideoWriter_fourcc(*'mp4v'),
            output_fps,
            (width, height)
        )
    
    # Tracking data storage
    tracking_data = []
    tracking_data_corrected = []
    
    # Dynamic triggering state
    known_ids = set()           # All IDs we've seen and have embeddings for
    id_last_seen = {}           # {track_id: last_frame_seen}
    previous_count = 0          # Previous frame player count
    baseline_established = False
    
    # Statistics
    stats = {
        "start_time": time.time(),
        "frames_processed": 0,
        "frames_skipped": 0,
        "yolo_inference_time": 0,
        "florence_inference_time": 0,
        "florence_triggers": 0,
        "florence_trigger_reasons": [],
        "id_corrections": 0,
        "detection_counts": [],
        "new_ids_detected": [],
    }
    
    frame_idx = 0
    processed_count = 0
    
    logger.info("=" * 60)
    logger.info("STARTING DYNAMIC FLORENCE-2 TRACKING")
    logger.info("=" * 60)
    
    while cap.isOpened() and frame_idx < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Skip frames based on skip_rate
        if frame_idx % skip_rate != 0:
            frame_idx += 1
            stats["frames_skipped"] += 1
            continue
        
        processed_count += 1
        frame_start = time.time()
        
        # YOLO Detection + BoT-SORT Tracking
        yolo_start = time.time()
        results = yolo_model.track(
            frame,
            persist=True,
            tracker=tracker_config_path,
            classes=DETECTION_CONFIG['classes'],
            imgsz=DETECTION_CONFIG['imgsz'],
            conf=DETECTION_CONFIG['conf'],
            iou=DETECTION_CONFIG['iou'],
            verbose=False
        )
        yolo_time = time.time() - yolo_start
        stats["yolo_inference_time"] += yolo_time
        
        # Process detections
        detections = []
        current_ids = set()
        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.int().cpu().tolist()
            track_ids = results[0].boxes.id.int().cpu().tolist()
            confidences = results[0].boxes.conf.cpu().tolist()
            
            for box, track_id, conf in zip(boxes, track_ids, confidences):
                x1, y1, x2, y2 = box
                cx = int((x1 + x2) / 2)
                cy = int(y2)  # Feet position
                
                detections.append({
                    'frame_index': frame_idx,
                    'track_id': track_id,
                    'confidence': round(conf, 3),
                    'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                    'cx': cx, 'cy': cy,
                    'width': x2 - x1,
                    'height': y2 - y1
                })
                current_ids.add(track_id)
        
        current_count = len(detections)
        ids_list = sorted(list(current_ids))
        
        # Log frame
        logger.info(f"")
        logger.info(f"{'='*60}")
        logger.info(f"FRAME {frame_idx + 1}/{max_frames} (processed: {processed_count})")
        logger.info(f"{'='*60}")
        logger.info(f"  [YOLO] {current_count} players detected ({yolo_time:.2f}s)")
        logger.info(f"         Track IDs: {ids_list}")
        
        # Store original tracking data
        tracking_data.extend(detections)
        stats["detection_counts"].append(current_count)
        
        # ================================================================
        # DYNAMIC FLORENCE-2 TRIGGERING LOGIC
        # ================================================================
        trigger_florence = False
        trigger_reason = ""
        ids_to_process = []
        
        # TRIGGER 1: First frame - establish baseline
        if not baseline_established:
            trigger_florence = True
            trigger_reason = "BASELINE (first frame)"
            ids_to_process = list(current_ids)
            baseline_established = True
        
        # TRIGGER 2: New ID appeared (potential ID switch)
        new_ids = current_ids - known_ids
        if new_ids and not trigger_florence:
            # Check if any new ID is suspicious (above expected)
            suspicious_new = [tid for tid in new_ids if tid > expected_players]
            if suspicious_new:
                trigger_florence = True
                trigger_reason = f"NEW_ID: {suspicious_new} (above expected {expected_players})"
                ids_to_process = list(suspicious_new)
                stats["new_ids_detected"].extend(suspicious_new)
            else:
                # New IDs within expected range - just track them
                ids_to_process = list(new_ids)
        
        # TRIGGER 3: ID reappeared after long gap
        if not trigger_florence:
            for tid in current_ids:
                if tid in id_last_seen:
                    gap = frame_idx - id_last_seen[tid]
                    if gap > DYNAMIC_TRIGGER_CONFIG['id_gap_frames']:
                        trigger_florence = True
                        trigger_reason = f"ID_REAPPEAR: ID {tid} after {gap} frames"
                        ids_to_process = [tid]
                        break
        
        # TRIGGER 4: Player count changed significantly
        if not trigger_florence and abs(current_count - previous_count) >= DYNAMIC_TRIGGER_CONFIG['count_change_trigger']:
            if current_count > previous_count:
                # New players appeared - process the new ones
                new_players = current_ids - set(id_last_seen.keys())
                if new_players:
                    trigger_florence = True
                    trigger_reason = f"COUNT_CHANGE: {previous_count} -> {current_count}"
                    ids_to_process = list(new_players)
        
        # TRIGGER 5: Very low confidence detection
        if not trigger_florence:
            low_conf_ids = [d['track_id'] for d in detections 
                          if d['confidence'] < DYNAMIC_TRIGGER_CONFIG['low_confidence_trigger']]
            if low_conf_ids:
                trigger_florence = True
                trigger_reason = f"LOW_CONF: IDs {low_conf_ids}"
                ids_to_process = low_conf_ids
        
        # ================================================================
        # FLORENCE-2 PROCESSING (only if triggered)
        # ================================================================
        corrected_detections = []
        florence_time = 0
        
        if trigger_florence and ids_to_process:
            stats["florence_triggers"] += 1
            stats["florence_trigger_reasons"].append({
                "frame": frame_idx,
                "reason": trigger_reason,
                "ids": ids_to_process
            })
            
            logger.info(f"  [TRIGGER] {trigger_reason}")
            logger.info(f"  [FLORENCE] Processing IDs: {ids_to_process}")
            
            florence_start = time.time()
            
            # Filter detections to only process triggered IDs
            dets_to_process = [d for d in detections if d['track_id'] in ids_to_process]
            bboxes = [(d['x1'], d['y1'], d['x2'], d['y2']) for d in dets_to_process]
            tids = [d['track_id'] for d in dets_to_process]
            
            # Extract embeddings only for triggered IDs
            embeddings = florence_reid.extract_embeddings_batch(frame, bboxes, tids)
            
            florence_time = time.time() - florence_start
            stats["florence_inference_time"] += florence_time
            
            logger.info(f"  [FLORENCE] Done ({florence_time:.2f}s)")
            
            # Try to match new IDs to known players
            for det in detections:
                det_copy = det.copy()
                tid = det['track_id']
                
                if tid in embeddings and tid in ids_to_process:
                    # Check if this new ID matches a known player
                    best_match, score = florence_reid.find_best_match(
                        embeddings[tid],
                        threshold=florence_threshold
                    )
                    
                    if best_match is not None and best_match != tid and score >= florence_threshold:
                        logger.info(f"  [REID] ID {tid} -> matched to ID {best_match} (score={score:.3f})")
                        det_copy['original_track_id'] = tid
                        det_copy['track_id'] = best_match
                        det_copy['reid_score'] = round(score, 3)
                        stats["id_corrections"] += 1
                    else:
                        # New player - add to known IDs
                        known_ids.add(tid)
                
                corrected_detections.append(det_copy)
        else:
            # No Florence trigger - just copy detections
            corrected_detections = [d.copy() for d in detections]
            logger.info(f"  [SKIP] No Florence trigger")
        
        # Update tracking state
        for tid in current_ids:
            id_last_seen[tid] = frame_idx
            known_ids.add(tid)
        previous_count = current_count
        
        tracking_data_corrected.extend(corrected_detections)
        
        # Draw visuals
        if save_video:
            for det in corrected_detections:
                x1, y1, x2, y2 = det['x1'], det['y1'], det['x2'], det['y2']
                tid = det['track_id']
                color = get_color_for_id(tid)
                cx, cy = det['cx'], det['cy']
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
                
                # Show ID (and original if corrected)
                label = f"ID:{tid}"
                if 'original_track_id' in det:
                    label += f" (was:{det['original_track_id']})"
                
                cv2.putText(
                    frame, label,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
                )
            
            # Frame stats
            cv2.putText(frame, f"Frame: {frame_idx}", (20, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(frame, f"Players: {current_count}", (20, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(frame, f"Dynamic Florence-2", (20, 130),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 165, 0), 2)
            
            out.write(frame)
        
        frame_idx += 1
        stats["frames_processed"] = processed_count
        
        # Frame summary
        frame_total_time = time.time() - frame_start
        elapsed_total = time.time() - stats["start_time"]
        remaining_frames = (max_frames - frame_idx) // skip_rate
        if processed_count > 0:
            avg_frame_time = elapsed_total / processed_count
            eta_seconds = remaining_frames * avg_frame_time
            eta_min = int(eta_seconds // 60)
            eta_sec = int(eta_seconds % 60)
            logger.info(f"  [TIME] Frame: {frame_total_time:.2f}s | ETA: {eta_min}m {eta_sec}s")
    
    # Finalize
    cap.release()
    if out:
        out.release()
    
    # Save CSVs
    if tracking_data:
        save_tracking_csv(tracking_data, csv_output_path)
        save_tracking_csv(tracking_data_corrected, csv_florence_path)
    
    # Calculate final stats
    stats["end_time"] = time.time()
    stats["total_time"] = stats["end_time"] - stats["start_time"]
    stats["avg_yolo_time"] = stats["yolo_inference_time"] / max(1, processed_count)
    stats["avg_florence_time"] = stats["florence_inference_time"] / max(1, stats["florence_triggers"]) if stats["florence_triggers"] > 0 else 0
    
    # Unique IDs analysis
    original_ids = set(d['track_id'] for d in tracking_data)
    corrected_ids = set(d['track_id'] for d in tracking_data_corrected)
    
    stats["original_unique_ids"] = len(original_ids)
    stats["corrected_unique_ids"] = len(corrected_ids)
    stats["max_players_per_frame"] = max(stats["detection_counts"]) if stats["detection_counts"] else 0
    stats["avg_players_per_frame"] = sum(stats["detection_counts"]) / len(stats["detection_counts"]) if stats["detection_counts"] else 0
    stats["skip_rate"] = skip_rate
    
    # Print summary
    print_summary_dynamic(stats, output_path, csv_output_path, csv_florence_path, video_output_path)
    
    return output_path, tracking_data_corrected, stats


def print_summary_dynamic(stats: Dict, output_path: str, csv_path: str, csv_florence_path: str, video_path: str):
    """Print tracking summary for dynamic triggering."""
    print("\n" + "=" * 70)
    print("DYNAMIC FLORENCE-2 TRACKING SUMMARY")
    print("=" * 70)
    
    print(f"\n[STATS] Processing Stats:")
    print(f"   Frames Processed: {stats['frames_processed']}")
    print(f"   Frames Skipped: {stats['frames_skipped']}")
    print(f"   Skip Rate: {stats['skip_rate']}")
    print(f"   Total Time: {stats['total_time']:.1f}s")
    print(f"   Avg FPS: {stats['frames_processed'] / stats['total_time']:.2f}")
    
    print(f"\n[PERF] Inference Time:")
    print(f"   Avg YOLO: {stats['avg_yolo_time']*1000:.0f}ms/frame")
    print(f"   Avg Florence per trigger: {stats['avg_florence_time']*1000:.0f}ms")
    
    print(f"\n[TRIGGER] Dynamic Florence-2 Triggers:")
    print(f"   Total Triggers: {stats['florence_triggers']}")
    print(f"   Total Florence Time: {stats['florence_inference_time']:.1f}s")
    if stats['florence_trigger_reasons']:
        print(f"   Trigger Details:")
        for tr in stats['florence_trigger_reasons'][:5]:  # Show first 5
            print(f"      Frame {tr['frame']}: {tr['reason']}")
        if len(stats['florence_trigger_reasons']) > 5:
            print(f"      ... and {len(stats['florence_trigger_reasons']) - 5} more")
    
    print(f"\n[DETECT] Detection Stats:")
    print(f"   Max Players/Frame: {stats['max_players_per_frame']}")
    print(f"   Avg Players/Frame: {stats['avg_players_per_frame']:.1f}")
    
    print(f"\n[REID] ID Tracking:")
    print(f"   Original Unique IDs: {stats['original_unique_ids']}")
    print(f"   Corrected Unique IDs: {stats['corrected_unique_ids']}")
    print(f"   ID Corrections Made: {stats['id_corrections']}")
    if stats['new_ids_detected']:
        print(f"   New Suspicious IDs: {stats['new_ids_detected']}")
    
    print(f"\n[OUTPUT] Files:")
    print(f"   Directory: {output_path}")
    print(f"   Original Tracking: {csv_path}")
    print(f"   Florence Corrected: {csv_florence_path}")
    print(f"   Video: {video_path}")
    
    print("\n" + "=" * 70)


def save_tracking_csv(tracking_data: List[Dict], output_path: str) -> None:
    """Save tracking data to CSV file."""
    if not tracking_data:
        return
    
    # Collect all possible keys from all rows
    all_keys = set()
    for row in tracking_data:
        all_keys.update(row.keys())
    
    # Define preferred order for keys
    preferred_order = ['frame_index', 'track_id', 'original_track_id', 'reid_score', 
                       'confidence', 'x1', 'y1', 'x2', 'y2', 'cx', 'cy', 'width', 'height']
    
    # Sort keys: preferred first, then alphabetical for any extras
    keys = [k for k in preferred_order if k in all_keys]
    keys += sorted([k for k in all_keys if k not in preferred_order])
    
    with open(output_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(tracking_data)
    
    logger.info(f"Saved: {output_path}")


def print_summary(stats: Dict, output_path: str, csv_path: str, csv_florence_path: str, video_path: str):
    """Print tracking summary."""
    print("\n" + "=" * 70)
    print("FLORENCE-2 ENHANCED TRACKING SUMMARY")
    print("=" * 70)
    
    print(f"\n[STATS] Processing Stats:")
    print(f"   Frames Processed: {stats['frames_processed']}")
    print(f"   Total Time: {stats['total_time']:.1f}s")
    print(f"   Avg FPS: {stats['frames_processed'] / stats['total_time']:.2f}")
    
    print(f"\n[PERF] Inference Time:")
    print(f"   Avg YOLO: {stats['avg_yolo_time']*1000:.0f}ms/frame")
    print(f"   Avg Florence-2: {stats['avg_florence_time']*1000:.0f}ms/frame")
    
    print(f"\n[DETECT] Detection Stats:")
    print(f"   Max Players/Frame: {stats['max_players_per_frame']}")
    print(f"   Avg Players/Frame: {stats['avg_players_per_frame']:.1f}")
    
    print(f"\n[REID] ID Tracking (BEFORE vs AFTER Florence-2):")
    print(f"   Original Unique IDs: {stats['original_unique_ids']}")
    print(f"   Corrected Unique IDs: {stats['corrected_unique_ids']}")
    print(f"   ID Corrections Made: {stats['id_corrections']}")
    
    improvement = stats['original_unique_ids'] - stats['corrected_unique_ids']
    if improvement > 0:
        print(f"   [OK] ID Reduction: {improvement} IDs ({improvement / stats['original_unique_ids'] * 100:.1f}%)")
    
    print(f"\n[OUTPUT] Files:")
    print(f"   Directory: {output_path}")
    print(f"   Original Tracking: {csv_path}")
    print(f"   Florence Corrected: {csv_florence_path}")
    print(f"   Video: {video_path}")
    
    print("\n" + "=" * 70)


def compare_tracking_results(csv_original: str, csv_florence: str):
    """
    Compare original vs Florence-2 corrected tracking results.
    
    Args:
        csv_original: Path to original tracking CSV
        csv_florence: Path to Florence-corrected tracking CSV
    """
    import pandas as pd
    
    df_original = pd.read_csv(csv_original)
    df_florence = pd.read_csv(csv_florence)
    
    print("\n" + "=" * 60)
    print("COMPARISON: Original vs Florence-2 Corrected")
    print("=" * 60)
    
    orig_ids = df_original['track_id'].unique()
    florence_ids = df_florence['track_id'].unique()
    
    print(f"\nUnique IDs:")
    print(f"  Original:  {len(orig_ids)} IDs")
    print(f"  Florence:  {len(florence_ids)} IDs")
    print(f"  Reduction: {len(orig_ids) - len(florence_ids)} IDs")
    
    # Per-frame analysis
    orig_per_frame = df_original.groupby('frame_index')['track_id'].count()
    florence_per_frame = df_florence.groupby('frame_index')['track_id'].count()
    
    print(f"\nPlayers per Frame:")
    print(f"  Original:  avg={orig_per_frame.mean():.1f}, max={orig_per_frame.max()}")
    print(f"  Florence:  avg={florence_per_frame.mean():.1f}, max={florence_per_frame.max()}")
    
    # ID switches estimation
    orig_switches = max(0, len(orig_ids) - 15)
    florence_switches = max(0, len(florence_ids) - 15)
    
    print(f"\nEstimated ID Switches (assuming 15 players):")
    print(f"  Original:  ~{orig_switches}")
    print(f"  Florence:  ~{florence_switches}")
    if orig_switches > florence_switches:
        improvement = (orig_switches - florence_switches) / max(1, orig_switches) * 100
        print(f"  ✅ Improvement: {improvement:.1f}% reduction in ID switches")
    
    print("=" * 60)


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Florence-2 Dynamic Triggered Cricket Tracking Pipeline"
    )
    parser.add_argument(
        "--video",
        type=str,
        default="2025-08-23 19-58-53.mp4",
        help="Path to input video"
    )
    parser.add_argument(
        "--max_frames",
        type=int,
        default=100,
        help="Maximum frames to process (default: 100)"
    )
    parser.add_argument(
        "--skip_rate",
        type=int,
        default=1,
        help="Process every Nth frame (1=all, 2=every 2nd, 5=every 5th, etc.)"
    )
    parser.add_argument(
        "--expected_players",
        type=int,
        default=15,
        help="Expected number of players (for dynamic trigger detection)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="output_florence",
        help="Output directory"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolo11l.pt",
        help="YOLO model path"
    )
    parser.add_argument(
        "--florence_threshold",
        type=float,
        default=0.75,
        help="Florence-2 similarity threshold for ID matching"
    )
    parser.add_argument(
        "--no_video",
        action="store_true",
        help="Skip video output"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=True,
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    print("\n" + "=" * 60)
    print("DYNAMIC FLORENCE-2 CRICKET PLAYER TRACKING")
    print("=" * 60)
    print(f"\nConfiguration:")
    print(f"  Video: {args.video}")
    print(f"  Max Frames: {args.max_frames}")
    print(f"  Skip Rate: {args.skip_rate} (process every {args.skip_rate} frame)")
    print(f"  Expected Players: {args.expected_players}")
    print(f"  YOLO Model: {args.model}")
    print(f"  Florence Threshold: {args.florence_threshold}")
    print(f"  Dynamic Triggering: ON")
    print(f"    - Trigger on new IDs > {args.expected_players}")
    print(f"    - Trigger on ID reappear after 50+ frames")
    print(f"    - Trigger on confidence < 0.20")
    
    # Check video exists
    if not os.path.exists(args.video):
        print(f"\n[ERROR] Video not found: {args.video}")
        print("Please provide a valid video path with --video")
        exit(1)
    
    # Run pipeline
    try:
        output_path, tracking_data, stats = run_florence_tracking_pipeline(
            video_path=args.video,
            output_dir=args.output_dir,
            max_frames=args.max_frames,
            model_path=args.model,
            save_video=not args.no_video,
            skip_rate=args.skip_rate,
            expected_players=args.expected_players,
            florence_threshold=args.florence_threshold,
            verbose=args.verbose
        )
        
        print("\n[OK] Pipeline completed successfully!")
        print(f"     Results saved to: {output_path}")
        
    except Exception as e:
        logger.exception(f"Pipeline failed: {e}")
        raise
