import transformers
import os
from pathlib import Path
import pandas as pd
from tqdm import tqdm
import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import numpy as np
from sklearn.cluster import KMeans
import shutil

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Define configurations for multiple datasets
config = [
    ['HateMM'],
    ['MHClipEN'],
    ['FakeTT'],
    ['FVC']
]

# Load CLIP model and processor once to avoid reloading for each dataset
model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14")
model.to(device)
model.eval()
processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")

# Function to extract features from frames
def extract_features(model, processor, device, frame_path, video_id, frame_files):
    images = []
    valid_frame_files = []
    
    for frame_file in frame_files:
        frame_full_path = frame_path / video_id / frame_file
        try:
            image = Image.open(frame_full_path).convert("RGB")
            images.append(image)
            valid_frame_files.append(frame_file)
        except Exception as e:
            print(f"Error loading {frame_full_path}: {e}")
    
    if not images:
        return None, None
    
    inputs = processor(images=images, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.vision_model(**inputs)
        # Use the output from [CLS] token as features
        features = outputs.last_hidden_state[:, 0, :].cpu().numpy()
    
    return features, valid_frame_files

# Function to select keyframes using KMeans clustering
def select_keyframes(features, frame_files, num_keyframes=10):
    if len(features) < num_keyframes:
        num_keyframes = len(features)
    
    kmeans = KMeans(n_clusters=num_keyframes, random_state=0)
    kmeans.fit(features)
    centers = kmeans.cluster_centers_
    
    keyframe_indices = []
    for center in centers:
        # Calculate the distance of each feature to the cluster center
        distances = np.linalg.norm(features - center, axis=1)
        closest_index = np.argmin(distances)
        keyframe_indices.append(closest_index)
    
    # Remove duplicates while preserving order
    keyframe_indices = list(dict.fromkeys(keyframe_indices))
    
    return [frame_files[i] for i in keyframe_indices]

# Iterate over each dataset in the config
for cfg in config:
    dataset = cfg[0]
    print(f"\nProcessing dataset: {dataset}")
    
    # Define paths for the current dataset
    video_path = Path(f'data/{dataset}/videos')
    frame_path = Path(f'data/{dataset}/frames_32')
    output_path = Path(f'data/{dataset}/keyframes_10')
    fea_path = Path(f'data/{dataset}/fea/keyframes_10') / "features.pth"
    
    # Create necessary directories
    output_path.mkdir(parents=True, exist_ok=True)
    fea_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Dictionary to store features for all videos in the current dataset
    features_dict = {}
    
    def save_features_dict(features_dict, fea_path):
        torch.save(features_dict, fea_path)
    
    def load_features_dict(fea_path):
        if fea_path.exists():
            return torch.load(fea_path)
        else:
            return {}
    
    # Load existing features dictionary (if available) for the current dataset
    features_dict = load_features_dict(fea_path)
    
    # Get all video IDs
    if not frame_path.exists():
        print(f"Frame path {frame_path} does not exist. Skipping dataset {dataset}.")
        continue

    video_ids = [d.name for d in frame_path.iterdir() if d.is_dir()]
    
    if not video_ids:
        print(f"No videos found in {frame_path}. Skipping dataset {dataset}.")
        continue
    
    # Process each video in the current dataset
    for video_id in tqdm(video_ids, desc=f"Processing videos in {dataset}"):
        # Get all frame files for the video
        frames_dir = frame_path / video_id
        frame_files = sorted([f.name for f in frames_dir.glob("*.jpg")])
        
        if not frame_files:
            print(f"No frames found for video {video_id} in dataset {dataset}")
            continue
        
        # Check if the features for this video are already extracted
        if video_id not in features_dict:
            # Extract features
            features, valid_frame_files = extract_features(model, processor, device, frame_path, video_id, frame_files)
            if features is None:
                print(f"No valid frames for video {video_id} in dataset {dataset}")
                continue
            # Store features in the dictionary
            features_dict[video_id] = features
            # Save the updated features dictionary to file
            save_features_dict(features_dict, fea_path)
        else:
            # If features already exist, assume all frames are valid
            valid_frame_files = frame_files
        
        # Select keyframes
        keyframe_files = select_keyframes(features_dict[video_id], valid_frame_files, num_keyframes=10)
        
        # Create the target directory for keyframes
        keyframe_output_dir = output_path / video_id
        keyframe_output_dir.mkdir(parents=True, exist_ok=True)
        
        # Copy the selected keyframes to the target directory
        for keyframe in keyframe_files:
            src = frame_path / video_id / keyframe
            dst = keyframe_output_dir / keyframe
            try:
                shutil.copy(src, dst)
            except Exception as e:
                print(f"Error copying {src} to {dst}: {e}")
    
    print(f"Keyframe extraction completed for dataset: {dataset}")

print("\nAll datasets processed successfully.")