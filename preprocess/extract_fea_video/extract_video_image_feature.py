from regex import F
from transformers import AutoModel, AutoProcessor, AutoImageProcessor
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm import tqdm
import os
import torch
import numpy as np


config = [
    ['MHClipEN', 'fea_frames_16_clip-vit-large-patch14.pt', 'openai/clip-vit-large-patch14'],
    ['HateMM', 'fea_frames_16_clip-vit-large-patch14.pt', 'openai/clip-vit-large-patch14'],
    ['FakeTT', 'fea_frames_16_clip-vit-large-patch14.pt', 'openai/clip-vit-large-patch14'],
    ['FVC', 'fea_frames_16_clip-vit-large-patch14.pt', 'openai/clip-vit-large-patch14']
]

dataset_dir_base = 'data'  
frames_path = 'frames_16'

class MyDataset(Dataset):
    def __init__(self, dataset_dir):
        vid_file = os.path.join(dataset_dir, 'vids.csv')
        with open(vid_file, 'r') as f:
            self.vids = [line.strip() for line in f]
    
    def __len__(self):
        return len(self.vids)
    
    def __getitem__(self, idx):
        vid = self.vids[idx]
        frames = []
        for i in range(16):  
            frame_path = os.path.join(dataset_dir, frames_path, f'{vid}', f'frame_{i:03d}.jpg')
            if os.path.exists(frame_path):
                frame = Image.open(frame_path).convert('RGB')
                frames.append(frame)
            else:


                frames.append(Image.new('RGB', (224, 224), color='black'))
        return vid, frames

def collate_fn(batch):
    vids, all_frames = zip(*batch)
    all_frames = [frame for frames in all_frames for frame in frames]
    processed_frames = processor(images=all_frames, return_tensors="pt", padding=True)
    return vids, processed_frames


for cfg in config:
    dataset_name, output_filename, model_id = cfg
    print(f"Processing dataset: {dataset_name}")
    

    dataset_dir = os.path.join(dataset_dir_base, dataset_name)
    output_file = os.path.join(dataset_dir, 'fea', output_filename)
    

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    

    print(f"Loading model: {model_id}")
    model = AutoModel.from_pretrained(model_id, device_map='cuda' if torch.cuda.is_available() else 'cpu')
    if hasattr(model, 'vision_model'):
        model = model.vision_model
    processor = AutoProcessor.from_pretrained(model_id)
    

    dataset = MyDataset(dataset_dir)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=False, collate_fn=collate_fn, num_workers=8)
    
    features = {}
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    
    with torch.no_grad():
        for vids, processed_frames in tqdm(dataloader, desc=f"Extracting features for {dataset_name}"):
            bs = len(vids)
            inputs = {k: v.to(device) for k, v in processed_frames.items()}
            outputs = model(**inputs)
            


            hidden_states = outputs.last_hidden_state  # Shape: (batch_size * 16, seq_len, hidden_dim)
            

            cls_features = hidden_states[:, 0, :]  # Shape: (batch_size * 16, hidden_dim)
            

            cls_features = cls_features.view(bs, 16, -1)  # Shape: (batch_size, 16, hidden_dim)
            

            for i, vid in enumerate(vids):
                features[vid] = cls_features[i].cpu()


    

    print(f"Saving features to {output_file}")
    torch.save(features, output_file)
    print(f"Finished processing dataset: {dataset_name}\n")