import os

import cv2
import numpy as np
import os, argparse

def parse_args():
    parser = argparse.ArgumentParser(description="Extract frames from videos in a directory.")
    parser.add_argument("--data_dir", type=str, required=True, help="Directory with one subfolder per scene, each holding Day.mp4 and Night.mp4")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save extracted frames (<output_dir>/<scene_id>/{Day,Night}/frame_XXXX.jpg)")
    parser.add_argument("--desired_fps", type=int, required=False, default=2, help="Desired FPS for extraction (default: 2)")
    return parser.parse_args()

def extract_uniform_frames(video_path, base_output_dir, desired_fps=2):
    # Extract frames using a fixed FPS (frames per second)
    # Set your desired FPS here
    if not os.path.exists(video_path):
        print(f"Video path does not exist: {video_path}")
        return
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    output_dir = os.path.join(base_output_dir, video_name)
    os.makedirs(output_dir, exist_ok=True)
    print(f"Extracting frames from: {video_path}")
    print(f"Saving to: {output_dir}")
    cap = cv2.VideoCapture(video_path)
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / video_fps if video_fps > 0 else 0
    if video_fps <= 0:
        print("Could not determine video FPS. Exiting.")
        cap.release()
        return
    print(f"Video FPS: {video_fps}, Duration: {duration:.2f}s, Total frames: {total_frames}")
    # Calculate frame indices to extract at the fixed FPS
    frame_times = np.arange(0, duration, 1.0 / desired_fps)
    frame_indices = (frame_times * video_fps).astype(int)
    frame_indices = np.clip(frame_indices, 0, total_frames - 1)
    frame_indices = np.unique(frame_indices)  # Remove duplicates
    print(f"Extracting {len(frame_indices)} frames at indices: {frame_indices}")
    extracted = 1
    current_index = 0
    next_extract = frame_indices[current_index] if len(frame_indices) > 0 else None
    for i in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            break
        if next_extract is not None and i == next_extract:
            frame_name = f"frame_{extracted:04d}.jpg"
            cv2.imwrite(os.path.join(output_dir, frame_name), frame)
            extracted += 1
            current_index += 1
            if current_index < len(frame_indices):
                next_extract = frame_indices[current_index]
            else:
                next_extract = None  # No more frames to extract

    cap.release()
    print(f"✅ Done! Extracted {extracted - 1} frames to {output_dir}\n")
    
if __name__ == "__main__":
    args = parse_args()

    data_dir = args.data_dir
    output_dir = args.output_dir
    desired_fps = args.desired_fps
    scene_ids = [scene_id for scene_id in os.listdir(data_dir) if (not scene_id.startswith(".") and ".zip" not in scene_id)]
    print(f"Found {len(scene_ids)} scenes")
    for scene_id in scene_ids:
        # Day and Night directories
        day_video_path = os.path.join(data_dir, scene_id, "Day.mp4")
        night_video_path = os.path.join(data_dir, scene_id, "Night.mp4")
        scene_out_dir = os.path.join(output_dir, scene_id)
        extract_uniform_frames(day_video_path, scene_out_dir, desired_fps=desired_fps)
        extract_uniform_frames(night_video_path, scene_out_dir, desired_fps=desired_fps)
