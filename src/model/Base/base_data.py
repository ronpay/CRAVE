from torch.utils.data import Dataset
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import train_test_split
from pathlib import Path


class Base_Dataset(Dataset):
    def __init__(self, **kargs):
        super().__init__()
        self.data_path = Path('data')

    def _get_data(self, fold: int, split: str, task: str='binary'):
        raise NotImplementedError

class HateMM_Dataset(Base_Dataset):
    def __init__(self, **kargs):
        super().__init__()
        self.data_path = Path('data/HateMM')

    def _get_data(self, fold: int, split: str, task: str):
        data = pd.read_csv('data/HateMM/HateMM_annotation.csv')
        # remove corrupt data
        # remove colume when video_file_name == hate_video_147.mp4 or hate_video_292.mp4
        if task == 'binary':
            pass
        else:
            raise NotImplementedError(f"Invalid task: {task}")
        replace_vaule = {
            'Hate': 1,
            'Non Hate': 0,
        }
        data['label'] = data['label'].replace(replace_vaule)
        data['Video_ID'] = data['video_file_name'].str.split('.').str[0]
        data['vid'] = data['Video_ID']
        if fold in [1, 2, 3, 4, 5]:
            data = self._get_fold_data(data, fold, split)
        elif fold in ['default']:
            data = self._get_default_data(data, split)
        else:
            raise NotImplementedError(f"Invalid fold: {fold}")
        return data

    def _get_default_data(self, data, split):
        vid_file = f'data/HateMM/vids/{split}.csv'
        vids = pd.read_csv(vid_file, header=None)[0].tolist()
        data = data[data['vid'].isin(vids)]
        return data

    def _get_fold_data(self, data, fold: int, split: str):
        train_size, val_size, test_size = 0.7, 0.1, 0.2
        seed = 2024
        target_column = 'label'
        data_split = {}
        X = data.drop(columns=[target_column])
        y = data[target_column]
        y = y.astype('category')
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        fold = fold - 1
        for i, (train_val_idx, test_idx) in enumerate(skf.split(X, y)):
            if i == fold:
                train_val_data = data.iloc[train_val_idx]
                data_split['test'] = data.iloc[test_idx]
                
                data_split['train'], data_split['valid'] = train_test_split(
                    train_val_data, 
                    test_size=val_size/(1-test_size),
                    stratify=train_val_data[target_column], 
                    random_state=seed
                )
                break
        data = data_split[split]
        return data


class MHClipEN_Dataset(Base_Dataset):
    def __init__(self, **kargs):
        super(MHClipEN_Dataset, self).__init__()
        self.data_path = Path('data/MHClipEN')

    def _get_data(self, fold: int, split: str, task: str):
        if task == 'ternary':
            return self._get_data_ternary(fold, split, task)
        # Video_ID	Majority_Voting	Label	Target_Victim	Component	Duration
        data = f'data/MHClipEN/data/annotation/{split}.tsv'
        data = pd.read_csv(data, sep='\t')
        data['vid'] = data['Video_ID']
        if task == 'binary':
            replace_value = {
                'Normal': 0,
                'Offensive': 1,
                'Hateful': 1,        
            }
        elif task == 'ternary':
            replace_value = {
                'Normal': 0,
                'Offensive': 1,
                'Hateful': 2,
            }
        else:
            raise NotImplementedError(f"Invalid task: {task}")
        data['label'] = data['Majority_Voting'].replace(replace_value)
        return data

    def _get_data_ternary(self, fold: int, split: str, task: str):
        if split == 'train':
            data = f'data/MHClipEN/data/annotation/{split}.tsv'
            data = pd.read_csv(data, sep='\t')
        elif split == 'test':
            data_valid = 'data/MHClipEN/data/annotation/valid.tsv'
            data_test = 'data/MHClipEN/data/annotation/test.tsv'
            # merge data_valid and data_test
            data_valid = pd.read_csv(data_valid, sep='\t')
            data_test = pd.read_csv(data_test, sep='\t')
            data = pd.concat([data_valid, data_test])
        else:
            raise ValueError(f'Invalid split: {split}')
        
        replace_value = {
            'Normal': 0,
            'Offensive': 1,
            'Hateful': 2,
        }
        data['label'] = data['Majority_Voting'].replace(replace_value)
        return data


class FakeTT_Dataset(Base_Dataset):
    def __init__(self, **kargs):
        super(FakeTT_Dataset, self).__init__()
        self.data_path = Path('data/FakeTT')
    
    def _get_complete_data(self):
        data = pd.read_json('data/FakeTT/data_complete.jsonl', orient='records', lines=True, dtype={'video_id': 'str'})
        replace_values = {'fake': 1, 'real': 0}
        data['label'] = data['annotation'].replace(replace_values)
        data['event'], _ = pd.factorize(data['event'])
        data['vid'] = data['video_id']
        # set type of video_id to str
        return data
    
    def _get_data(self, fold, split, task='binary'):
        if fold in ['temporal', 'default']:
            data = self._get_temporal_data(split)
        elif fold in [1, 2, 3, 4, 5]:
            data = self._get_fold_data(fold, split)
        else:
            raise NotImplementedError(f"Invalid fold: {fold}")
        return data
    
    def _get_fold_data(self, fold, split):
        if split == 'train':
            vid_path = f'data/FakeTT/vids/vid_fold_no_{fold}.txt'
        elif split == 'test':
            vid_path = f'data/FakeTT/vids/vid_fold_{fold}.txt'
        else:
            raise ValueError(f"Invalid split: {split}")
        with open(vid_path, "r") as fr:
            vids = [line.strip() for line in fr.readlines()]
        data = self._get_complete_data()
        data = data[data['video_id'].isin(vids)]
        return data

    def _get_temporal_data(self, split: str):
        vid_path = f'data/FakeTT/vids/vid_time3_{split}.txt'
        with open(vid_path, "r") as fr:
            vids = [line.strip() for line in fr.readlines()]
        data = self._get_complete_data()
        data = data[data['video_id'].isin(vids)]
        return data


class FVC_Dataset(Base_Dataset):
    def __init__(self, **kargs):
        super(FVC_Dataset, self).__init__()
        self.data_path = Path('data/FVC')
    
    def _get_complete_data(self):
        data = pd.read_json('data/FVC/data_complete.jsonl', orient='records', lines=True, dtype={'vid': 'str'})
        data = data[data['label'].isin(['fake', 'real'])]
        replace_values = {'fake': 1, 'real': 0}
        data['label'] = data['label'].replace(replace_values)
        data['event'], _ = pd.factorize(data['event_id'])
        data['video_id'] = data['vid']
        return data
    
    def _get_data(self, fold, split, task='binary'):
        if fold in ['temporal', 'default']:
            data = self._get_temporal_data(split)
        elif fold in [1, 2, 3, 4, 5]:
            data = self._get_fold_data(fold, split)
        else:
            raise NotImplementedError(f"Invalid fold: {fold}")
        return data
    
    def _get_fold_data(self, fold, split):
        if split == 'train':
            vid_path = f'data/FVC/vids/vid_fold_no_{fold}.txt'
        elif split == 'test':
            vid_path = f'data/FVC/vids/vid_fold_{fold}.txt'
        else:
            raise ValueError(f"Invalid split: {split}")
        with open(vid_path, "r") as fr:
            vids = [line.strip() for line in fr.readlines()]
        data = self._get_complete_data()
        data = data[data['vid'].isin(vids)]
        return data

    def _get_temporal_data(self, split: str):
        vid_path = f'data/FVC/vids/vid_time3_{split}.txt'
        with open(vid_path, "r") as fr:
            vids = [line.strip() for line in fr.readlines()]
        data = self._get_complete_data()
        data = data[data['vid'].isin(vids)]
        return data