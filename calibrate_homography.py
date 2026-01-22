"""
Homography Calibration Tool for Cricket Field
==============================================
This script helps you identify the 4 pitch corners in your video frame
to properly calibrate the perspective transform.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt


def extract_and_show_frame(video_path, frame_num=0):
    """
    Extract a frame and display it with a grid to help identify pitch corners.
    """
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        print("Could not read frame")
        return None
    
    height, width = frame.shape[:2]
    
    # Create figure with grid
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    
    # Draw grid lines to help identify coordinates
    for x in range(0, width, 100):
        ax.axvline(x=x, color='white', alpha=0.3, linewidth=0.5)
        ax.text(x, 30, str(x), color='yellow', fontsize=8)
    
    for y in range(0, height, 100):
        ax.axhline(y=y, color='white', alpha=0.3, linewidth=0.5)
        ax.text(10, y, str(y), color='yellow', fontsize=8)
    
    ax.set_title(f"Frame {frame_num} - Use grid to identify pitch corners\n" +
                 "Identify: TL (Top-Left), TR (Top-Right), BR (Bottom-Right), BL (Bottom-Left) of the pitch",
                 fontsize=12)
    
    plt.tight_layout()
    plt.savefig("calibration_frame.png", dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n=== CALIBRATION GUIDE ===")
    print("1. Look at the saved 'calibration_frame.png'")
    print("2. Identify the 4 corners of the PITCH (the tan/brown rectangle in center)")
    print("3. Note down the [x, y] coordinates")
    print("4. Enter them in the order: TL, TR, BR, BL")
    print("\nExample format:")
    print("video_pitch_corners = np.float32([")
    print("    [x1, y1],  # Top-Left")
    print("    [x2, y2],  # Top-Right")
    print("    [x3, y3],  # Bottom-Right")
    print("    [x4, y4]   # Bottom-Left")
    print("])")
    
    return frame


def test_homography(video_path, ground_image_path, video_pitch_corners, frame_num=0):
    """
    Test the homography with the given pitch corners.
    """
    # Extract video frame
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        print("Could not read frame")
        return
    
    # Load ground image
    ground_img = cv2.imread(ground_image_path)
    if ground_img is None:
        print("Could not load ground image")
        return
    
    g_height, g_width = ground_img.shape[:2]
    v_height, v_width = frame.shape[:2]
    
    # Scale ground image to match video height
    scale = v_height / g_height
    new_g_width = int(g_width * scale)
    ground_img_scaled = cv2.resize(ground_img, (new_g_width, v_height))
    
    # Destination corners on scaled ground image (center of the pitch area)
    # The Ground Image has the pitch in the center
    cx, cy = new_g_width // 2, v_height // 2
    pitch_w, pitch_h = int(40 * scale), int(200 * scale)
    
    dst_pts = np.float32([
        [cx - pitch_w // 2, cy - pitch_h // 2],  # Top-Left
        [cx + pitch_w // 2, cy - pitch_h // 2],  # Top-Right
        [cx + pitch_w // 2, cy + pitch_h // 2],  # Bottom-Right
        [cx - pitch_w // 2, cy + pitch_h // 2]   # Bottom-Left
    ])
    
    # Compute homography
    H_matrix, _ = cv2.findHomography(video_pitch_corners, dst_pts)
    
    # Draw pitch corners on video frame
    frame_copy = frame.copy()
    pts = video_pitch_corners.astype(int)
    cv2.polylines(frame_copy, [pts], True, (0, 255, 0), 2)
    for i, pt in enumerate(pts):
        cv2.circle(frame_copy, tuple(pt), 8, (0, 0, 255), -1)
        cv2.putText(frame_copy, f"{i+1}", (pt[0]+10, pt[1]), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Draw destination corners on ground image
    ground_copy = ground_img_scaled.copy()
    dst_int = dst_pts.astype(int)
    cv2.polylines(ground_copy, [dst_int], True, (0, 255, 0), 2)
    for i, pt in enumerate(dst_int):
        cv2.circle(ground_copy, tuple(pt), 8, (0, 0, 255), -1)
    
    # Combine side by side
    combined = np.hstack([frame_copy, ground_copy])
    
    # Save and show
    cv2.imwrite("calibration_test.png", combined)
    
    plt.figure(figsize=(16, 6))
    plt.imshow(cv2.cvtColor(combined, cv2.COLOR_BGR2RGB))
    plt.title("Calibration Test - Green polygon shows pitch mapping")
    plt.axis('off')
    plt.tight_layout()
    plt.savefig("calibration_test_result.png", dpi=150)
    plt.show()
    
    print("\nCalibration test saved to 'calibration_test_result.png'")
    print("The green polygon should outline the pitch in both views.")
    
    return H_matrix


if __name__ == "__main__":
    VIDEO_PATH = "2025-08-23 19-58-53.mp4"
    GROUND_IMAGE_PATH = "Ground Image.png"
    
    # Step 1: Extract frame for calibration
    print("=== Step 1: Extract frame for calibration ===")
    extract_and_show_frame(VIDEO_PATH, frame_num=0)
    
    # Step 2: After you identify the corners, test them here
    # Looking at your video, the pitch appears to be roughly:
    # You need to update these values based on your actual video!
    
    # Estimated corners based on the video screenshot you shared:
    # The pitch is the tan/brown rectangle in the center of the field
    video_pitch_corners = np.float32([
        [870, 580],   # Top-Left of pitch (closer to bowler's end)
        [920, 580],   # Top-Right
        [1050, 800],  # Bottom-Right (closer to batsman)
        [750, 800]    # Bottom-Left
    ])
    
    print("\n=== Step 2: Testing homography with estimated corners ===")
    test_homography(VIDEO_PATH, GROUND_IMAGE_PATH, video_pitch_corners, frame_num=0)
