import transformers
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import requests
from io import BytesIO
from transformers import AutoModel, CLIPModel, AutoProcessor, AutoTokenizer, AutoImageProcessor
from tqdm import tqdm
import torch
from pathlib import Path
import os

from utils import TextModel, VisionModel

# Define your configurations here
config = [
    # ['HateMM'],
    # ['MHClipEN'],
    # ['FakeTT'],
    ['FVC']
    # Add more configurations as needed, e.g., ['Dataset2'], ['Dataset3'], etc.
]

# Initialize models once since they are likely shared across configurations
text_model_id = 'openai/clip-vit-large-patch14'
image_model_id = 'openai/clip-vit-large-patch14'

text_model = TextModel(text_model_id)
image_model = VisionModel(image_model_id)

# Loop through each configuration
for cfg in config:
    dataset_name = cfg[0]
    print(f"Processing dataset: {dataset_name}")
    
    # Define paths based on the current configuration
    data_path = Path(f'data/{dataset_name}/')
    fea_path = data_path / 'fea/retrieval'
    
    # Ensure the feature directory exists
    os.makedirs(fea_path, exist_ok=True)
    
    class MemeDataset(Dataset):
        def __init__(self):
            try:
                self.title_df = pd.read_json(data_path / 'title.jsonl', lines=True, dtype={'vid': str})
            except ValueError:
                self.title_df = None
            self.ocr_df = pd.read_json(data_path / 'key_frames_text.jsonl', lines=True, dtype={'vid': str})
            self.transcript_df = pd.read_json(data_path / 'key_frames_transcript_text.jsonl', lines=True, dtype={'vid': str})
            self.frame_10_path = data_path / 'keyframes_10'
            self.vids = pd.read_csv(data_path / 'vids.csv', header=None, dtype=str)[0].tolist()
    
        def __len__(self):
            return len(self.vids)
    
        def __getitem__(self, idx):
            vid = self.vids[idx]
            
            if self.title_df is not None:
                title_text = self.title_df.loc[self.title_df['vid'] == vid, 'text'].values[0]
            else:
                title_text = ''
            key_frame_list = []
            vid_frame_path = self.frame_10_path / f'{vid}'
            # iterate over the frames in Path
            for frame_path in vid_frame_path.iterdir():
                key_frame_list.append(Image.open(frame_path).convert('RGB'))
            
            try:
                ocr_text_list = self.ocr_df.loc[self.ocr_df['vid'] == vid, 'text'].values[0]
            except IndexError:
                ocr_text_list = ['' for _ in range(len(key_frame_list))]
            try:
                transcript_text_list = self.transcript_df.loc[self.transcript_df['vid'] == vid, 'text'].values[0]
            except IndexError:
                transcript_text_list = ['' for _ in range(len(ocr_text_list))]
            
            # ensure the length of key_frame_list, ocr_text_list, transcript_text_list are the same
            if len(key_frame_list) < 10:
                key_frame_list.extend([Image.new('RGB', (224, 224), (0, 0, 0))] * (10 - len(key_frame_list)))
                ocr_text_list.extend([''] * (10 - len(ocr_text_list)))
                transcript_text_list.extend([''] * (10 - len(transcript_text_list)))
            title_text_list = [title_text] * 10
            
            # Concatenate title, ocr, and transcript texts for each frame
            concatenated_text_list = [
                f"{title} {ocr} {transcript}" 
                for title, ocr, transcript in zip(title_text_list, ocr_text_list, transcript_text_list)
            ]
            
            return vid, key_frame_list, concatenated_text_list
    
    def collate_fn(batch):
        vids, key_frame_lists, concatenated_texts = zip(*batch)
        # Tokenize the concatenated texts
        concatenated_texts = [text for key_texts in concatenated_texts for text in key_texts]
        text_inputs = text_model.tokenize(concatenated_texts)
        imgs = [img for key_frames in key_frame_lists for img in key_frames]
        image_inputs = image_model.preprocess(imgs)
        return vids, text_inputs, image_inputs
    
    # Initialize the dataset and dataloader for the current configuration
    dataset = MemeDataset()
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=2, collate_fn=collate_fn)
    
    # Initialize dictionaries to store features
    save_dict_text = {}
    save_dict_image = {}
    save_dict_combine = {}
    
    # Process the data without tracking gradients
    with torch.no_grad():
        for batch in tqdm(dataloader, desc=f"Encoding {dataset_name}"):
            vids, text_inputs, image_inputs = batch
            # Move inputs to GPU if available
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            text_inputs = text_inputs.to(device)
            image_inputs = image_inputs.to(device)
            
            # Encode text and images
            text_outputs = text_model.encode(text_inputs)
            image_outputs = image_model.encode(image_inputs)
            # Assuming each data point has 10 frames, reshape accordingly
            num_frames = 10
            image_outputs = image_outputs.view(len(vids), num_frames, -1)  # Average over frames
            text_outputs = text_outputs.view(len(vids), num_frames, -1)    # Average over frames
            # print shape of the first item in text_outputs and image_outputs

            # Store the features in dictionaries
            for i, vid in enumerate(vids):
                save_dict_image[vid] = image_outputs[i].detach().cpu()
                save_dict_text[vid] = text_outputs[i].detach().cpu()
                # If you still want to save combined features, you can concatenate them
                save_dict_combine[vid] = torch.cat([image_outputs[i], text_outputs[i]], dim=-1).detach().cpu()
    
    # Save the features to disk
    torch.save(save_dict_image, fea_path / 'clip_image_features.pt')
    torch.save(save_dict_text, fea_path / 'clip_text_features.pt')
    torch.save(save_dict_combine, fea_path / 'clip_combine_features.pt')
    
    print(f"Finished processing dataset: {dataset_name}")
    print(f"Features saved to: {fea_path}\n")

print("All configurations have been processed.")