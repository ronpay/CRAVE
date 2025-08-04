import pandas as pd
from pathlib import Path
import sys
from tqdm import tqdm
import shutil

# Set dataset and paths
dataset = 'HateMM'
frame_path = Path(f'data/{dataset}/frames_32')

def verify_and_complete_frames(frame_dir, required_frames=32, threshold=28):
    """
    Verify that each video directory contains the required number of frames.
    If the number of frames is between `threshold` and `required_frames - 1`,
    duplicate the last frame to reach `required_frames`.
    If the number of frames is less than `threshold`, log an error.
    
    Args:
        frame_dir (Path): Path to the directory containing video frame subdirectories.
        required_frames (int): The exact number of frames required per video.
        threshold (int): Minimum number of frames to attempt completion.
        
    Returns:
        None
    """
    # Define the pattern for frame files
    frame_pattern = 'frame_*.jpg'
    
    # Iterate through each video subdirectory
    video_dirs = [d for d in frame_dir.iterdir() if d.is_dir()]
    
    if not video_dirs:
        print(f"Error: No video frame directories found in {frame_dir}.")
        sys.exit(1)
    
    for video_dir in tqdm(video_dirs, desc="Verifying Frames", unit="video"):
        # List and sort all frame files
        frames = sorted(video_dir.glob(frame_pattern))
        num_frames = len(frames)
        
        if num_frames == required_frames:
            continue  # No action needed
        elif threshold <= num_frames < required_frames:
            # Duplicate the last frame to reach the required number
            last_frame = frames[-1]
            for i in range(num_frames, required_frames):
                new_frame = video_dir / f'frame_{i:03}.jpg'
                try:
                    shutil.copy(last_frame, new_frame)
                    frames.append(new_frame)
                except Exception as e:
                    print(f"Error: Failed to copy frame for {video_dir.name}.\n{e}")
                    break
        elif num_frames < threshold:
            print(f"Error: Video '{video_dir.name}' has only {num_frames} frames, which is below the threshold of {threshold}.")
        else:
            # If there are more than required_frames, you might want to handle it
            # For now, we'll print a warning and optionally remove extra frames
            print(f"Warning: Video '{video_dir.name}' has {num_frames} frames, exceeding the required {required_frames}. Extra frames will be ignored.")
            # Optionally remove extra frames:
            # for extra_frame in frames[required_frames:]:
            #     extra_frame.unlink()

def main():
    verify_and_complete_frames(frame_path)

if __name__ == "__main__":
    main()