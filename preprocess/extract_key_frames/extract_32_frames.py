import pandas as pd
from pathlib import Path
import subprocess
import sys
from tqdm import tqdm

# Define configurations for multiple datasets
config = [
    ['HateMM'],
    ['MHClipEN'],
    ['FakeTT'],
    ['FVC']
]

def extract_frames(video_file, output_dir, num_frames=32):
    """
    Extract a specified number of frames from a single video file using ffmpeg.
    Frames are saved as frame_000.jpg to frame_031.jpg.
    
    Args:
        video_file (Path): Path to the video file.
        output_dir (Path): Directory to save the extracted frames.
        num_frames (int): Number of frames to extract.
        
    Returns:
        bool: True if extraction is successful and exactly `num_frames` frames are extracted, False otherwise.
    """
    try:
        # Get video duration using ffprobe
        cmd = [
            'ffprobe',
            '-v', 'error',
            '-select_streams', 'v:0',
            '-show_entries', 'format=duration',
            '-of', 'default=noprint_wrappers=1:nokey=1',
            str(video_file)
        ]
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        duration = float(result.stdout.strip())
        if duration <= 0:
            print(f"Warning: Video {video_file} has a duration of 0 seconds. Skipping.")
            return False
    except subprocess.CalledProcessError as e:
        print(f"Error: Failed to get duration for video {video_file}.\n{e.stderr}")
        return False
    except ValueError:
        print(f"Error: Unable to parse duration for video {video_file}.")
        return False

    # Calculate frames per second to extract the desired number of frames
    fps = num_frames / duration

    # Create a subdirectory for the current video's frames
    video_stem = video_file.stem
    video_output_dir = output_dir / video_stem
    video_output_dir.mkdir(parents=True, exist_ok=True)

    # Define the temporary output pattern
    temp_output_pattern = video_output_dir / 'temp_frame_%03d.jpg'

    # Use ffmpeg to extract frames
    ffmpeg_cmd = [
        'ffmpeg',
        '-i', str(video_file),
        '-vf', f'fps={fps}',
        '-q:v', '2',  # Quality parameter: lower is better (1-31)
        str(temp_output_pattern)
    ]

    try:
        subprocess.run(ffmpeg_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error: Failed to extract frames from video {video_file}.\n{e.stderr}")
        return False

    # Retrieve all extracted frames
    extracted_frames = sorted(video_output_dir.glob('temp_frame_*.jpg'))

    if len(extracted_frames) < num_frames:
        print(f"Warning: Video {video_file} only extracted {len(extracted_frames)} frames.")
        return False

    # Rename frames to frame_000.jpg to frame_031.jpg
    for i in range(num_frames):
        src = extracted_frames[i]
        dst = video_output_dir / f'frame_{i:03}.jpg'
        src.rename(dst)

    # Remove any extra frames beyond the desired number
    for extra_frame in extracted_frames[num_frames:]:
        extra_frame.unlink()

    # Final check to ensure exactly `num_frames` frames are present
    final_frames = list(video_output_dir.glob('frame_*.jpg'))
    if len(final_frames) != num_frames:
        print(f"Error: Video {video_file} has {len(final_frames)} frames after extraction, expected {num_frames}.")
        return False

    return True

def main():
    # Define supported video file extensions
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv']
    
    # Process each dataset
    for dataset_config in config:
        dataset = dataset_config[0]
        print(f"Processing dataset: {dataset}")
        
        # Set dataset paths
        video_path = Path(f'data/{dataset}/videos')
        frame_path = Path(f'data/{dataset}/frames_32')
        
        # Create the directory to save frames
        frame_path.mkdir(parents=True, exist_ok=True)
        
        # Gather all video files in the video directory
        videos = [f for f in video_path.iterdir() if f.suffix.lower() in video_extensions]

        if not videos:
            print(f"Warning: No video files found in directory {video_path}. Skipping {dataset}.")
            continue

        # Process each video file with a progress bar
        for video in tqdm(videos, desc=f"Processing {dataset} Videos", unit="video"):
            success = extract_frames(video, frame_path, num_frames=32)
            if not success:
                print(f"Error: Failed to process video {video} or insufficient frames extracted.")

if __name__ == "__main__":
    main()