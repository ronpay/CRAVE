import torch
import torch.nn.functional as F
import numpy as np
import json
from pathlib import Path
from datetime import datetime
import pandas as pd


def save_tsne_tensor(dataset, model_name, vids, labels, outputs, ablation):
    fea = outputs['fea']
    fea_shared = outputs['shared_fea']
    fea_specific = outputs['specific_fea']
    fea_shared_retrieval = outputs['shared_fea_retrieval'].mean(1)
    fea_specific_retrieval = outputs['specific_fea_retrieval'].mean(1)
    
    new_data = {}

    # Iterate through vids, labels, and tensors
    for vid, label, fea_, fea_s, fea_s_r, fea_sp, fea_sp_r in zip(vids, labels, fea, fea_shared, fea_shared_retrieval, fea_specific, fea_specific_retrieval):
        # Store the data for each video
        new_data[vid] = {
            "label": label,
            "tensor_shared": fea_s.detach().cpu(),
            "tensor_shared_retrieval": fea_s_r.detach().cpu(),
            "tensor_specific": fea_sp.detach().cpu(),
            "tensor_specific_retrieval": fea_sp_r.detach().cpu(),
            "tensor": fea_.detach().cpu(),
        }

    # Define the output file path
    output_path = Path(f"statis/data/tsne_tensors_{dataset}_{model_name}.pt")
    
    if ablation == 'w/o-contrastive':
        output_path = Path(f"statis/data/tsne_tensors_{dataset}_{model_name}_wo-contrastive.pt")

    # Ensure the directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Check if the file already exists
    if output_path.exists():
        # Load existing data
        existing_data = torch.load(output_path)
        
        # Merge existing data with new data
        existing_data.update(new_data)
        
        # Save the merged data
        torch.save(existing_data, output_path)
    else:
        # Save the new data as a torch tensor
        torch.save(new_data, output_path)

    print(f"Data saved/updated in {output_path}")
    
def get_model_params(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Convert to M (millions)
    def to_millions(num):
        return num / 1_000_000

    total_params_m = to_millions(total_params)
    trainable_params_m = to_millions(trainable_params)

    # Return total and trainable in M
    return total_params_m, trainable_params_m