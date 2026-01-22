"""
Generate Visualizations for Cricket Player Tracking
====================================================
Creates:
1. Heatmap on original video frame (camera perspective)
2. Heatmap on Ground Image (bird's eye view)
3. Side-by-side video (Camera + BEV)
"""

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os


def extract_sample_frame(video_path, frame_num=100):
    """Extract a specific frame from the video."""
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
    ret, frame = cap.read()
    cap.release()
    return frame if ret else None


def generate_camera_view_heatmap(csv_path, video_path, output_path, frame_num=100):
    """
    Generate a heatmap overlaid on the original camera view.
    Uses player positions (cx, cy) directly without perspective transform.
    """
    # Load tracking data
    df = pd.read_csv(csv_path)
    
    # Get sample frame from video
    frame = extract_sample_frame(video_path, frame_num)
    if frame is None:
        print("Could not extract frame from video")
        return
    
    height, width = frame.shape[:2]
    
    # Create figure
    fig, ax = plt.subplots(figsize=(16, 9))
    
    # Show the video frame
    ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    
    # Overlay heatmap using cx, cy coordinates (camera perspective)
    if 'cx' in df.columns and 'cy' in df.columns:
        sns.kdeplot(
            x=df['cx'], 
            y=df['cy'], 
            fill=True, 
            cmap="Reds", 
            alpha=0.5, 
            levels=15, 
            thresh=0.1,
            ax=ax
        )
    
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)  # Invert Y axis for image coordinates
    ax.axis('off')
    ax.set_title("Player Occupancy Heatmap (Camera View)", fontsize=14)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved camera view heatmap: {output_path}")
    plt.close()


def generate_bev_heatmap(csv_path, ground_image_path, output_path, video_pitch_corners=None):
    """
    Generate a heatmap on the bird's eye view ground image.
    Requires perspective transform from video to ground image.
    """
    # Load tracking data
    df = pd.read_csv(csv_path)
    
    # Load ground image
    ground_img = cv2.imread(ground_image_path)
    if ground_img is None:
        print(f"Could not load ground image: {ground_image_path}")
        return
    
    height, width = ground_img.shape[:2]
    
    # Default video pitch corners (UPDATE THESE based on your video)
    if video_pitch_corners is None:
        # Estimated based on video - pitch is in lower-center of frame
        # The pitch is viewed from an angle, so it appears as a trapezoid
        video_pitch_corners = np.float32([
            [870, 580],   # Top-Left of pitch (bowler's end, appears smaller due to perspective)
            [920, 580],   # Top-Right
            [1050, 800],  # Bottom-Right (batsman's end, closer to camera)
            [750, 800]    # Bottom-Left
        ])
    
    # Destination corners on ground image (center pitch area)
    cx, cy = width // 2, height // 2
    pitch_w, pitch_h = 40, 200
    dst_pts = np.float32([
        [cx - pitch_w // 2, cy - pitch_h // 2],
        [cx + pitch_w // 2, cy - pitch_h // 2],
        [cx + pitch_w // 2, cy + pitch_h // 2],
        [cx - pitch_w // 2, cy + pitch_h // 2]
    ])
    
    # Compute homography
    H_matrix, _ = cv2.findHomography(video_pitch_corners, dst_pts)
    
    # Transform all points
    t_points = []
    for _, row in df.iterrows():
        pt = np.array([[[row['cx'], row['cy']]]], dtype='float32')
        dst = cv2.perspectiveTransform(pt, H_matrix)
        tx, ty = int(dst[0][0][0]), int(dst[0][0][1])
        if 0 < tx < width and 0 < ty < height:
            t_points.append({'tx': tx, 'ty': ty})
    
    df_trans = pd.DataFrame(t_points)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(cv2.cvtColor(ground_img, cv2.COLOR_BGR2RGB))
    
    if len(df_trans) > 0:
        sns.kdeplot(
            x=df_trans['tx'], 
            y=df_trans['ty'], 
            fill=True, 
            cmap="Reds", 
            alpha=0.5, 
            levels=15, 
            thresh=0.1,
            ax=ax
        )
    
    ax.axis('off')
    ax.set_title("Player Occupancy Heatmap (Bird's Eye View)", fontsize=14)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved BEV heatmap: {output_path}")
    plt.close()


def generate_tracking_video_camera_view(csv_path, video_path, output_path, max_frames=500):
    """
    Generate a video with tracking overlay in original camera perspective.
    """
    # Load tracking data
    df = pd.read_csv(csv_path)
    
    # Video setup
    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    
    frame_idx = 0
    while cap.isOpened() and frame_idx < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Get tracking data for this frame
        frame_data = df[df['frame_index'] == frame_idx]
        
        for _, row in frame_data.iterrows():
            cx, cy = int(row['cx']), int(row['cy'])
            x1, y1, x2, y2 = int(row['x1']), int(row['y1']), int(row['x2']), int(row['y2'])
            track_id = int(row['track_id'])
            
            # Draw bounding box
            color = get_color_for_id(track_id)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw feet point
            cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
            
            # Draw ID
            cv2.putText(frame, f"ID:{track_id}", (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Draw frame info
        cv2.putText(frame, f"Frame: {frame_idx}", (20, 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(frame, f"Players: {len(frame_data)}", (20, 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        out.write(frame)
        frame_idx += 1
    
    cap.release()
    out.release()
    print(f"Saved tracking video (camera view): {output_path}")


def generate_side_by_side_video(csv_path, video_path, ground_image_path, output_path, 
                                 video_pitch_corners=None, max_frames=500):
    """
    Generate side-by-side video: Camera view (left) + Bird's eye view (right).
    Similar to the Top View.png reference image.
    """
    # Load tracking data
    df = pd.read_csv(csv_path)
    
    # Load ground image
    ground_img = cv2.imread(ground_image_path)
    if ground_img is None:
        print(f"Could not load ground image: {ground_image_path}")
        return
    
    g_height, g_width = ground_img.shape[:2]
    
    # Video setup
    cap = cv2.VideoCapture(video_path)
    v_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    v_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    # Resize ground image to match video height
    scale = v_height / g_height
    new_g_width = int(g_width * scale)
    ground_img_scaled = cv2.resize(ground_img, (new_g_width, v_height))
    
    # Output dimensions
    out_width = v_width + new_g_width
    out_height = v_height
    
    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (out_width, out_height))
    
    # Default video pitch corners - calibrated for this specific video
    if video_pitch_corners is None:
        video_pitch_corners = np.float32([
            [870, 580],   # Top-Left
            [920, 580],   # Top-Right
            [1050, 800],  # Bottom-Right
            [750, 800]    # Bottom-Left
        ])
    
    # Destination corners on scaled ground image
    cx, cy = new_g_width // 2, v_height // 2
    pitch_w, pitch_h = int(40 * scale), int(200 * scale)
    dst_pts = np.float32([
        [cx - pitch_w // 2, cy - pitch_h // 2],
        [cx + pitch_w // 2, cy - pitch_h // 2],
        [cx + pitch_w // 2, cy + pitch_h // 2],
        [cx - pitch_w // 2, cy + pitch_h // 2]
    ])
    
    # Compute homography
    H_matrix, _ = cv2.findHomography(video_pitch_corners, dst_pts)
    
    frame_idx = 0
    while cap.isOpened() and frame_idx < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Get tracking data for this frame
        frame_data = df[df['frame_index'] == frame_idx]
        
        # Create BEV frame
        bev_frame = ground_img_scaled.copy()
        
        for _, row in frame_data.iterrows():
            cx_player, cy_player = int(row['cx']), int(row['cy'])
            x1, y1, x2, y2 = int(row['x1']), int(row['y1']), int(row['x2']), int(row['y2'])
            track_id = int(row['track_id'])
            color = get_color_for_id(track_id)
            
            # Draw on camera view
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.circle(frame, (cx_player, cy_player), 5, (0, 0, 255), -1)
            cv2.putText(frame, f"ID:{track_id}", (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            # Transform to BEV
            pt = np.array([[[cx_player, cy_player]]], dtype='float32')
            dst = cv2.perspectiveTransform(pt, H_matrix)
            tx, ty = int(dst[0][0][0]), int(dst[0][0][1])
            
            # Draw on BEV
            if 0 < tx < new_g_width and 0 < ty < v_height:
                cv2.circle(bev_frame, (tx, ty), 8, (0, 0, 255), -1)
                cv2.putText(bev_frame, str(track_id), (tx + 10, ty),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        # Draw frame info on both views
        cv2.putText(frame, f"Frame: {frame_idx}", (20, 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(frame, f"Players: {len(frame_data)}", (20, 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        cv2.putText(bev_frame, f"BEV - Frame: {frame_idx}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Combine side by side
        combined = np.hstack([frame, bev_frame])
        out.write(combined)
        
        frame_idx += 1
    
    cap.release()
    out.release()
    print(f"Saved side-by-side video: {output_path}")


def get_color_for_id(track_id):
    """Generate consistent color for a track ID."""
    np.random.seed(track_id)
    return tuple(np.random.randint(50, 255, 3).tolist())


if __name__ == "__main__":
    # Paths
    VIDEO_PATH = "2025-08-23 19-58-53.mp4"
    GROUND_IMAGE_PATH = "Ground Image.png"
    CSV_PATH = "output_optimized/run_20260119_185551/tracking_results.csv"
    OUTPUT_DIR = "output_optimized/run_20260119_185551"
    
    # Check if files exist
    if not os.path.exists(CSV_PATH):
        print(f"CSV not found: {CSV_PATH}")
        exit()
    
    # Generate visualizations
    print("\n--- Generating Visualizations ---\n")
    
    # 1. Camera view heatmap
    generate_camera_view_heatmap(
        csv_path=CSV_PATH,
        video_path=VIDEO_PATH,
        output_path=os.path.join(OUTPUT_DIR, "heatmap_camera_view.png"),
        frame_num=100
    )
    
    # 2. BEV heatmap on ground image
    generate_bev_heatmap(
        csv_path=CSV_PATH,
        ground_image_path=GROUND_IMAGE_PATH,
        output_path=os.path.join(OUTPUT_DIR, "heatmap_bev.png")
    )
    
    # 3. Side-by-side video (like Top View.png)
    generate_side_by_side_video(
        csv_path=CSV_PATH,
        video_path=VIDEO_PATH,
        ground_image_path=GROUND_IMAGE_PATH,
        output_path=os.path.join(OUTPUT_DIR, "side_by_side_tracking.mp4"),
        max_frames=500
    )
    
    print("\n--- All visualizations generated! ---")
