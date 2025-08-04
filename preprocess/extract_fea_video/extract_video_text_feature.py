from transformers import CLIPTextModel, CLIPTokenizer
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from PIL import Image
from tqdm import tqdm
import os
import numpy as np
import torch
import torch.nn as nn


config = [
    ['MHClipEN', 'fea_text_clip-text-vit-large-patch14.pt', 'openai/clip-vit-large-patch14', 77],
    ['HateMM', 'fea_text_clip-text-vit-large-patch14.pt', 'openai/clip-vit-large-patch14', 256],
    ['FakeTT', 'fea_text_clip-text-vit-large-patch14.pt', 'openai/clip-vit-large-patch14', 256],
    ['FVC', 'fea_text_clip-text-vit-large-patch14.pt', 'openai/clip-vit-large-patch14', 256]
]

dataset_dir_base = 'data/'

class MyTextDataset(Dataset):
    def __init__(self, dataset_dir):
        self.data_df = pd.read_json(os.path.join(dataset_dir, 'data.jsonl'), lines=True, dtype={'vid': 'str'})

    def __len__(self):
        return len(self.data_df)

    def __getitem__(self, index):
        vid = self.data_df.loc[index, 'vid']
        
        title = self.data_df.loc[index, 'title']
        trans = self.data_df.loc[index, 'transcript']
        ocr = self.data_df.loc[index, 'ocr']
        

        texts = [title, trans, ocr]
        return vid, texts

def collate_fn(batch):
    vids, texts = zip(*batch)


    titles = [text[0] for text in texts]
    trans = [text[1] for text in texts]
    ocr = [text[2] for text in texts]
    
    return vids, titles, trans, ocr


for cfg in config:
    dataset_name, output_filename, model_id, max_length = cfg
    print(f"Processing dataset: {dataset_name}")
    

    dataset_dir = os.path.join(dataset_dir_base, dataset_name)
    output_file = os.path.join(dataset_dir, 'fea', output_filename)
    

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    

    print(f"Loading model: {model_id}")
    tokenizer = CLIPTokenizer.from_pretrained(model_id)
    model = CLIPTextModel.from_pretrained(model_id, device_map='cuda' if torch.cuda.is_available() else 'cpu')

    ori_embedding_weight = model.text_model.embeddings.position_embedding.weight
    if max_length > 77:
        interpolated_weight = torch.nn.functional.interpolate(
            ori_embedding_weight.view(1, 1, 77, 768),
            size=(max_length, 768), mode='bilinear').squeeze(0).squeeze(0)

        model.text_model.embeddings.position_ids = torch.arange(max_length).unsqueeze(0)
        model.text_model.embeddings.position_embedding = nn.Embedding.from_pretrained(interpolated_weight, freeze=False)
    


    dataset = MyTextDataset(dataset_dir)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=False, collate_fn=collate_fn, num_workers=8)
    
    features = {}
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc=f"Encoding texts for {dataset_name}"):
            vids, titles, trans, ocr = batch

            inputs_title = tokenizer(titles, padding='max_length', truncation=True, return_tensors='pt', max_length=max_length).to(device)
            inputs_trans = tokenizer(trans, padding='max_length', truncation=True, return_tensors='pt', max_length=max_length).to(device)
            inputs_ocr = tokenizer(ocr, padding='max_length', truncation=True, return_tensors='pt', max_length=max_length).to(device)

            outputs_title = model(**inputs_title)
            outputs_trans = model(**inputs_trans)
            outputs_ocr = model(**inputs_ocr)
            




            cls_title = outputs_title.pooler_output
            cls_trans = outputs_trans.pooler_output
            cls_ocr = outputs_ocr.pooler_output
            

            cls_combined = torch.stack([cls_title, cls_trans, cls_ocr], dim=1)  # Shape: (batch_size, 3, hidden_dim)
            cls_combined = cls_combined.cpu()
            

            for i, vid in enumerate(vids):
                features[vid] = cls_combined[i]


    

    print(f"Saving features to {output_file}")
    torch.save(features, output_file)
    print(f"Finished processing dataset: {dataset_name}\n")