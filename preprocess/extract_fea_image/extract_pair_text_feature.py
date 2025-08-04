from transformers import AutoModel, AutoTokenizer
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from tqdm import tqdm
import os
import torch
from pathlib import Path
import numpy as np


config = [
    ['FHM', 'fea_text_bert-base-uncased.pt', 'google-bert/bert-base-uncased'],
    ['Fakeddit', 'fea_text_bert-base-uncased.pt', 'google-bert/bert-base-uncased'],
    ['Fakeddit', 'fea_text_clip-vit-large-patch14.pt', 'openai/clip-vit-large-patch14'],
    ['FHM', 'fea_text_clip-vit-large-patch14.pt', 'openai/clip-vit-large-patch14'],
]

class MyDataset(Dataset):
    def __init__(self, dataset_dir):
        self.data_df = pd.read_json(Path(dataset_dir) / 'data.jsonl', lines=True)

    def __len__(self):
        return len(self.data_df)

    def __getitem__(self, index):
        mid = self.data_df.iloc[index]['id']
        if isinstance(mid, np.integer):
            mid = int(mid)
        text = self.data_df[self.data_df['id'] == mid]['text'].values[0]
        return mid, text

class CollateFn:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, batch):
        vids, texts = zip(*batch)
        inputs = self.processor(texts, padding='max_length', truncation=True, return_tensors='pt', max_length=77)
        return vids, inputs


for cfg in config:
    dataset_dir = os.path.join('data', cfg[0]) 
    output_file = os.path.join(dataset_dir, 'fea', cfg[1])
    model_id = cfg[2]

    print(f'Processing dataset: {dataset_dir}')
    print(f'Using model: {model_id}')
    print(f'Output will be saved to: {output_file}')


    model = AutoModel.from_pretrained(model_id, device_map='cuda')
    if hasattr(model, 'text_model'):
        model = model.text_model
    processor = AutoTokenizer.from_pretrained(model_id)
    collate_fn = CollateFn(processor)


    dataloader = DataLoader(MyDataset(dataset_dir), batch_size=16, collate_fn=collate_fn, num_workers=4, shuffle=True)


    model.eval()
    save_dict = {}
    for batch in tqdm(dataloader):
        with torch.no_grad():
            vids, inputs = batch
            inputs = inputs.to('cuda')

            pooler_output = model(**inputs)['pooler_output']
            pooler_output = pooler_output.detach().cpu()


            for i, vid in enumerate(vids):
                vid = str(vid)
                save_dict[vid] = pooler_output[i]


    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    torch.save(save_dict, output_file)
    print(f'Finished processing for {dataset_dir}. Results saved to {output_file}.\n')