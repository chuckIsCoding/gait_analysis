"""
Step 1: Pose Extraction
Loads a video, runs MediaPipe Pose on each frame,
extracts 33 body landmarks, and saves the results.
"""

import cv2
import mediapipe as mp
import numpy as np
import json
import os

# MediaPipe setup
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles


def extract_pose_from_video(video_path, output_dir="output", visualize=True):
    """
    Process a single video file through MediaPipe Pose.

    Args:
        video_path: path to input .mp4 video
        output_dir: where to save results
        visualize: if True, saves an annotated output video

    Returns:
        List of frame data dicts with landmark coordinates
    """
    os.makedirs(output_dir, exist_ok=True)
    video_name = os.path.splitext(os.path.basename(video_path))[0]

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: could not open {video_path}")
        return None

    fps = cap.get(cv2.CAP_PROP_FPS)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"Video: {video_name}")
    print(f"  Resolution: {width}x{height} @ {fps:.1f} fps")
    print(f"  Total frames: {total_frames}")

    # Output video writer (annotated)
    if visualize:
        out_path = os.path.join(output_dir, f"{video_name}_annotated.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

    all_frames = []

    with mp_pose.Pose(
        static_image_mode=False,       # video mode (tracks across frames)
        model_complexity=2,            # 0=lite, 1=full, 2=heavy (most accurate)
        smooth_landmarks=True,         # temporal smoothing built in
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as pose:

        frame_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # MediaPipe needs RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(frame_rgb)

            frame_data = {
                "frame": frame_idx,
                "timestamp_sec": frame_idx / fps,
                "landmarks": None
            }

            if results.pose_landmarks:
                # Extract all 33 landmarks
                landmarks = []
                for lm in results.pose_landmarks.landmark:
                    landmarks.append({
                        "x": lm.x,          # normalized 0-1 (left to right)
                        "y": lm.y,          # normalized 0-1 (top to bottom)
                        "z": lm.z,          # depth relative to hips
                        "visibility": lm.visibility  # confidence 0-1
                    })
                frame_data["landmarks"] = landmarks

                # Draw skeleton on frame
                if visualize:
                    mp_drawing.draw_landmarks(
                        frame,
                        results.pose_landmarks,
                        mp_pose.POSE_CONNECTIONS,
                        landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style()
                    )

            all_frames.append(frame_data)

            if visualize:
                # Add frame counter
                cv2.putText(frame, f"Frame: {frame_idx}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                writer.write(frame)

            frame_idx += 1
            if frame_idx % 30 == 0:
                print(f"  Processed {frame_idx}/{total_frames} frames...")

    cap.release()
    if visualize:
        writer.release()
        print(f"  Annotated video saved to: {out_path}")

    # Save landmark data to JSON
    json_path = os.path.join(output_dir, f"{video_name}_landmarks.json")
    with open(json_path, "w") as f:
        json.dump({
            "video": video_name,
            "fps": fps,
            "width": width,
            "height": height,
            "total_frames": len(all_frames),
            "frames": all_frames
        }, f)
    print(f"  Landmark data saved to: {json_path}")

    return all_frames


def process_all_videos(video_dir="videos", output_dir="output"):
    """
    Process every .mp4 in a folder.
    """
    video_files = [f for f in os.listdir(video_dir) if f.endswith(".mp4")]
    print(f"Found {len(video_files)} videos in '{video_dir}'\n")

    for video_file in video_files:
        video_path = os.path.join(video_dir, video_file)
        extract_pose_from_video(video_path, output_dir=output_dir)
        print()


# Key landmark indices (MediaPipe's 33-point model)
LANDMARKS = {
    "nose": 0,
    "left_shoulder": 11,  "right_shoulder": 12,
    "left_elbow": 13,     "right_elbow": 14,
    "left_wrist": 15,     "right_wrist": 16,
    "left_hip": 23,       "right_hip": 24,
    "left_knee": 25,      "right_knee": 26,
    "left_ankle": 27,     "right_ankle": 28,
    "left_heel": 29,      "right_heel": 30,
    "left_foot_index": 31, "right_foot_index": 32,
}


if __name__ == "__main__":
    # To process a single video:
    extract_pose_from_video("videos/runner_01.mp4")

    # To process all videos in a folder:
    # process_all_videos(video_dir="videos", output_dir="output")
