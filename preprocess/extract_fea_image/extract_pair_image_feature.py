from transformers import AutoModel, AutoProcessor
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm import tqdm
import os
import torch
import numpy as np
from pathlib import Path
import pandas as pd


config = [
    ['FHM', 'fea_img_google-vit-base-16-224.pt', 'google/vit-base-patch16-224'],
    ['Fakeddit', 'fea_img_google-vit-base-16-224.pt', 'google/vit-base-patch16-224'],
    ['Fakeddit', 'fea_img_clip-vit-large-patch14.pt', 'openai/clip-vit-large-patch14'],
    ['FHM', 'fea_img_clip-vit-large-patch14.pt', 'openai/clip-vit-large-patch14'],
]

class MyDataset(Dataset):
    def __init__(self, dataset_dir):
        self.data_df = pd.read_json(Path(dataset_dir) / 'data.jsonl', lines=True)
        self.img_path = dataset_dir / 'img'
    
    def __len__(self):
        return len(self.data_df)
    
    def __getitem__(self, idx):
        mid = self.data_df.iloc[idx]['id']
        if isinstance(mid, np.integer):
            mid = int(mid)
        if isinstance(mid, str):
            img_path = f'{self.img_path}/{mid}.jpg'
        else:
            img_path = f'{self.img_path}/{(int(mid)):05d}.png'
        img = Image.open(img_path).convert('RGB')
        return mid, img

class CollateFn:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, batch):
        vids, imgs = zip(*batch)
        processed_imgs = self.processor(images=imgs, return_tensors="pt")
        return vids, processed_imgs

for dataset_name, fea_filename, model_id in config:
    dataset_dir = Path(f'data/{dataset_name}')
    output_file = dataset_dir / f'fea/{fea_filename}'
    
    
    model = AutoModel.from_pretrained(model_id, device_map='cuda')
    if hasattr(model, 'vision_model'):
        model = model.vision_model
    
    
    dataset = MyDataset(dataset_dir)
    collate_fn = CollateFn(AutoProcessor.from_pretrained(model_id))
    dataloader = DataLoader(dataset, batch_size=8, shuffle=False, collate_fn=collate_fn, num_workers=8)
    
    features = {}

    
    with torch.no_grad():
        for vids, processed_frames in tqdm(dataloader):
            bs = len(vids)
            inputs = {k: v.to('cuda') for k, v in processed_frames.items()}
            outputs = model(**inputs)['pooler_output']
            
            for i, vid in enumerate(vids):
                vid = str(vid)
                features[vid] = outputs[i].detach().cpu()

    
    os.makedirs(output_file.parent, exist_ok=True)  
    torch.save(features, output_file)
    print(f"Features saved for {dataset_name} in {output_file}")
