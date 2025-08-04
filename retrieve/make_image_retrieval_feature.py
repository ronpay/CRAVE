import transformers
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm import tqdm
import torch
import os
from pathlib import Path

from utils import TextModel, VisionModel  # Ensure that TextModel and VisionModel classes are included in the utils module

# Define a configuration list, each configuration contains only the base_name
config = [
    ['FHM'],
    ['Fakeddit'],
]

def process_dataset(cfg):
    """
    Process a single dataset based on the provided configuration, extract text and image features and save them.

    Args:
        cfg (list): Configuration list containing a single element base_name.
    """
    base_name = cfg[0]
    print(f"\nProcessing dataset: {base_name}")

    # Define model IDs (can be modified as needed)
    text_model_id = 'openai/clip-vit-large-patch14'
    vision_model_id = 'openai/clip-vit-large-patch14'

    # Initialize models
    text_model = TextModel(text_model_id)
    vision_model = VisionModel(vision_model_id)

    # Define the feature saving path
    fea_path = Path(f'data/{base_name}/fea/retrieval')
    os.makedirs(fea_path, exist_ok=True)  # Create the path if it doesn't exist

    class MemeDataset(Dataset):
        def __init__(self):
            self.data_df = pd.read_json(f'data/{base_name}/data.jsonl', lines=True, dtype={'id': str})
            self.img_path = f'data/{base_name}/img'

        def __len__(self):
            return len(self.data_df)

        def __getitem__(self, idx):
            mid = self.data_df.iloc[idx]['id']
            # If mid can be converted to int, convert it to int
            match base_name:
                case 'FHM':
                    img_path = f'{self.img_path}/{int(mid):05d}.png'
                case 'Fakeddit':
                    img_path = f'{self.img_path}/{mid}.jpg'
                case _:
                    raise ValueError(f'Unknown dataset: {base_name}')

            text = self.data_df.loc[self.data_df['id'] == mid]['text'].values[0]

            # Read the image
            try:
                img = Image.open(img_path).convert('RGB')
            except FileNotFoundError:
                print(f'Image file not found: {img_path}')
                # If the image file doesn't exist, create a white image as a replacement
                img = Image.new('RGB', (224, 224), color=(255, 255, 255))

            return mid, img, text

    def collate_fn(batch):
        mids, imgs, texts = zip(*batch)
        text_inputs = text_model.tokenize(texts)
        image_inputs = vision_model.preprocess(imgs)
        return mids, text_inputs, image_inputs

    # Define DataLoader parameters
    batch_size = 12
    num_workers = 4

    # Initialize the DataLoader
    dataloader = DataLoader(
        MemeDataset(),
        batch_size=batch_size,
        shuffle=False,  # If random shuffling is needed, set this to True
        num_workers=num_workers,
        collate_fn=collate_fn
    )

    # Initialize dictionaries to save features
    save_dict_text = {}
    save_dict_image = {}
    save_dict_combine = {}

    # Move models to GPU (if available)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    with torch.no_grad():
        for batch in tqdm(dataloader, desc=f"Processing {base_name}"):
            mids, text_inputs, image_inputs = batch
            text_inputs = text_inputs.to(device)
            image_inputs = image_inputs.to(device)

            # Encode text and image
            text_outputs = text_model.encode(text_inputs)
            image_outputs = vision_model.encode(image_inputs)

            # Save features
            for i, mid in enumerate(mids):
                mid = str(mid)
                save_dict_image[mid] = image_outputs[i].detach().cpu()
                save_dict_text[mid] = text_outputs[i].detach().cpu()
                # Concatenate image and text features
                save_dict_combine[mid] = torch.cat([image_outputs[i], text_outputs[i]], dim=-1).detach().cpu()

    # Save feature dictionaries to disk
    torch.save(save_dict_image, fea_path / 'clip_image_features.pt')
    torch.save(save_dict_text, fea_path / 'clip_text_features.pt')
    torch.save(save_dict_combine, fea_path / 'clip_combine_features.pt')

    print(f"Features have been saved to {fea_path}")
    print('----------------------------')


if __name__ == "__main__":
    for cfg in config:
        process_dataset(cfg)