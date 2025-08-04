import pandas as pd
import torch
from transformers import AutoTokenizer, AutoProcessor, CLIPTokenizer, CLIPImageProcessor, AutoImageProcessor
from pathlib import Path
from PIL import Image
import os
from loguru import logger

from ..Base.base_data import Base_Dataset, HateMM_Dataset, MHClipEN_Dataset, MHClipZH_Dataset, FakeSV_Dataset, FakeTT_Dataset, FVC_Dataset


class CRAVE_Dataset(Base_Dataset):
    def __init__(self, fold: int, split: str, task: str, num_pos: int=30, num_neg: int=30, ablation='No', robust=None, eff=False, **kargs):
        super().__init__()
        # self.base_name = 'FHM'
        base_fea_path = Path(f'data/{self.base_name}/fea')
        sim_path = self.data_path / 'retrieve' / self.base_name
        fea_path = self.data_path / 'fea'
        
        self.data = self._get_data(fold, split, task)
        self.mfcc_fea = torch.load(fea_path / 'fea_audio_mfcc.pt', weights_only=True)
        self.text_fea = torch.load(fea_path / 'fea_text_clip-text-vit-large-patch14.pt', weights_only=True)
        self.frame_fea = torch.load(fea_path / 'fea_frames_16_clip-vit-large-patch14.pt', weights_only=True)
        
        # if eff:
        #     self.text_df = pd.read_json(self.data_path / 'data.jsonl', lines=True, dtype={'vid': str})
        #     self.frame_path = Path(f'{self.data_path}/frames_16')
        
        self.base_text_fea = torch.load(base_fea_path / 'fea_text_clip-vit-large-patch14.pt', weights_only=True)
        self.base_vision_fea = torch.load(base_fea_path / 'fea_img_clip-vit-large-patch14.pt', weights_only=True)

        if ablation == 'direct-retrieval':
            logger.info('ABLATION:Using direct retrieval')
            self.combined_sim = pd.read_json(sim_path / 'video_direct_modal.jsonl', lines=True, dtype={'vid': str})
        else:
            self.combined_sim = pd.read_json(sim_path / 'combined_modal.jsonl', lines=True, dtype={'vid': str})
        self.num_pos = num_pos
        self.num_neg = num_neg
        
        if split == 'train' and robust is not None:
            self.data = self.data.sample(frac=robust, random_state=2024)
            
        # self.eff = eff
        
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data.iloc[idx]
        
        label = item['label']
        vid = item['vid']
        
        # if self.eff:
        #     row = self.text_df[self.text_df['vid'] == vid].iloc[0]
        #     text = row['title'] + row['ocr'] + row['transcript']
        #     frames = []
        #     for i in range(16):
        #         frame_path = self.frame_path / vid / f'frame_{i:03d}.jpg'
        #         frame = Image.open(frame_path).convert('RGB')
        #         frames.append(frame)

        text_fea = self.text_fea[vid]
        vision_fea = self.frame_fea[vid]
        audio_fea = self.mfcc_fea[vid]
        
        num_pos = self.num_pos
        num_neg = self.num_neg
        
        combined_sim_pos_vids = [str(v) for v in self.combined_sim[self.combined_sim['vid'] == vid].iloc[0]['similarities'][1]['vid'][:num_pos]]
        combined_sim_neg_vids = [str(v) for v in self.combined_sim[self.combined_sim['vid'] == vid].iloc[0]['similarities'][0]['vid'][:num_neg]]
        
        text_sim_pos_fea = torch.stack([self.base_text_fea[str(key)] for key in combined_sim_pos_vids])
        text_sim_neg_fea = torch.stack([self.base_text_fea[str(key)] for key in combined_sim_neg_vids])
        vision_sim_pos_fea = torch.stack([self.base_vision_fea[str(key)] for key in combined_sim_pos_vids])
        vision_sim_neg_fea = torch.stack([self.base_vision_fea[str(key)] for key in combined_sim_neg_vids])
        
        return {
            'vid': vid,
            'label': torch.tensor(label),
            'text_fea': text_fea,
            'vision_fea': vision_fea,
            'audio_fea': audio_fea,
            'text_sim_pos_fea': text_sim_pos_fea,
            'text_sim_neg_fea': text_sim_neg_fea,
            'vision_sim_pos_fea': vision_sim_pos_fea,
            'vision_sim_neg_fea': vision_sim_neg_fea,
            # 'text': text,
            # 'frames': frames,
        }

class CRAVE_Collator:
    def __init__(self, model_name='openai/clip-vit-large-patch14', eff=False, **kargs):
        # if eff:
        #     self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        #     self.image_processor = AutoImageProcessor.from_pretrained(model_name)
        # self.eff = eff
        pass

    def __call__(self, batch):
        vids = [item['vid'] for item in batch]
        labels = [item['label'] for item in batch]
        text_fea = [item['text_fea'] for item in batch]
        vision_fea = [item['vision_fea'] for item in batch]
        audio_fea = [item['audio_fea'] for item in batch]
        text_sim_pos_fea = [item['text_sim_pos_fea'] for item in batch]
        text_sim_neg_fea = [item['text_sim_neg_fea'] for item in batch]
        vision_sim_pos_fea = [item['vision_sim_pos_fea'] for item in batch]
        vision_sim_neg_fea = [item['vision_sim_neg_fea'] for item in batch]
        # text = [item['text'] for item in batch]
        # frames = [item['frames'] for item in batch]
        # frames = [frame for frame_list in frames for frame in frame_list]
        
        # if self.eff:
        #     text_inputs = self.tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=256)
        #     vision_inputs = self.image_processor(frames, return_tensors="pt")
        
        return {
            'vids': vids,
            'labels': torch.stack(labels),
            'text_fea': torch.stack(text_fea),
            'vision_fea': torch.stack(vision_fea),
            'audio_fea': torch.stack(audio_fea),
            'text_sim_pos_fea': torch.stack(text_sim_pos_fea),
            'text_sim_neg_fea': torch.stack(text_sim_neg_fea),
            'vision_sim_pos_fea': torch.stack(vision_sim_pos_fea),
            'vision_sim_neg_fea': torch.stack(vision_sim_neg_fea),
            # 'text_inputs': text_inputs,
            # 'vision_inputs': vision_inputs,
        }


class HateMM_CRAVE_Dataset(CRAVE_Dataset, HateMM_Dataset):
    def __init__(self, fold: int, split: str, task: str, num_pos: int=30, num_neg: int=30, **kargs):
        self.base_name = 'FHM'
        super().__init__(fold=fold, split=split, task=task, num_pos=num_pos, num_neg=num_neg, **kargs)
        
class HateMM_CRAVE_Collator(CRAVE_Collator):
    pass

class MHClipEN_CRAVE_Dataset(CRAVE_Dataset, MHClipEN_Dataset):
    def __init__(self, fold: int, split: str, task: str, num_pos: int=30, num_neg: int=30, **kargs):
        self.base_name = 'FHM'
        super().__init__(fold=fold, split=split, task=task, num_pos=num_pos, num_neg=num_neg, **kargs)


class MHClipEN_CRAVE_Collator(CRAVE_Collator):
    pass
        
class FakeTT_CRAVE_Dataset(CRAVE_Dataset, FakeTT_Dataset):
    def __init__(self, fold: int, split: str, task: str, num_pos: int=30, num_neg: int=30, **kargs):
        self.base_name = 'Fakeddit'
        super().__init__(fold=fold, split=split, task=task, num_pos=num_pos, num_neg=num_neg, **kargs)

class FakeTT_CRAVE_Collator(CRAVE_Collator):
    pass


class FVC_CRAVE_Dataset(CRAVE_Dataset, FVC_Dataset):
    def __init__(self, fold: int, split: str, task: str, num_pos: int=30, num_neg: int=30, **kargs):
        self.base_name = 'Fakeddit'
        super().__init__(fold=fold, split=split, task=task, num_pos=num_pos, num_neg=num_neg, **kargs)

class FVC_CRAVE_Collator(CRAVE_Collator):
    pass