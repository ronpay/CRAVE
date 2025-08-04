import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, GATv2Conv
from einops import rearrange
from loguru import logger
from transformers import AutoModel

from .fusion import ModalityLinear, ModalityRetrievalLinear
from .loss_fn import orthogonal_loss, kl_divergence, l1_loss, l2_loss, contrastive_loss


class ModalitySharedEncoder(nn.Module):
    def __init__(self, fea_dim=256):
        super().__init__()
        self.linear = nn.Linear(fea_dim, fea_dim)
        
    def forward(self, x):
        return self.linear(x)

class ModalitySpecificEncoder(nn.Module):
    def __init__(self, fea_dim=256):
        super().__init__()
        self.linear = nn.Linear(fea_dim, fea_dim)
        
    def forward(self, x):
        return self.linear(x)

class ModalityDisentangledEncoder(nn.Module):
    def __init__(self, fea_dim=256):
        super().__init__()
        self.shared_encoder = ModalitySharedEncoder(fea_dim)
        self.specific_encoder = ModalitySpecificEncoder(fea_dim)
        self.specific_encoder_retrieval = ModalitySpecificEncoder(fea_dim)
        
    def forward(self, fea, pos_fea, neg_fea):
        retrieval_fea = torch.cat([pos_fea, neg_fea], dim=1)
        shared_fea = self.shared_encoder(fea)
        shared_fea_retrieval = self.shared_encoder(retrieval_fea)
        specific_fea = self.specific_encoder(fea)
        specific_fea_retrieval = self.specific_encoder_retrieval(retrieval_fea)
        
        return shared_fea, shared_fea_retrieval, specific_fea, specific_fea_retrieval

class CRAVE(nn.Module):
    def __init__(self, fea_dim=256, dropout=0.2, ablation='No', loss='No', lambd=1.0, gamma=1.0, omega=1.0, l_align='KL', l_dis='Orth', model_name='openai/clip-vit-large-patch14', eff=False, **kargs):
        super(CRAVE, self).__init__()
        
        self.text_linear = ModalityLinear(fea_dim)
        self.vision_linear = ModalityLinear(fea_dim)
        
        self.retrieval_text_linear = ModalityRetrievalLinear(fea_dim)
        self.retrieval_vision_linear = ModalityRetrievalLinear(fea_dim)
        
        self.text_disentangled_encoder = ModalityDisentangledEncoder(fea_dim)
        self.vision_disentangled_encoder = ModalityDisentangledEncoder(fea_dim)
        
        self.classifier = nn.Sequential(nn.LazyLinear(200), nn.ReLU(), nn.Dropout(dropout), nn.Linear(200, 2))
        
        if l_dis == 'CE':
            self.specific_domain_classifier = nn.Sequential(nn.LazyLinear(200), nn.ReLU(), nn.Dropout(dropout), nn.Linear(200, 2))
            self.retrieval_specific_domain_classifier = nn.Sequential(nn.LazyLinear(200), nn.ReLU(), nn.Dropout(dropout), nn.Linear(200, 2))
        if l_align == 'CE':
            self.shared_domain_classifier = nn.Sequential(nn.LazyLinear(200), nn.ReLU(), nn.Dropout(dropout), nn.Linear(200, 2))
        
        self.lambd = lambd
        self.gamma = gamma
        self.omega = omega
        
        self.l_align = l_align
        self.l_dis = l_dis
        
        self.num_pos = None
        self.num_neg = None
    
    def forward(self, **inputs):
        text_fea = inputs['text_fea']
        vision_fea = inputs['vision_fea']
        
        text_sim_pos_fea = inputs['text_sim_pos_fea']
        text_sim_neg_fea = inputs['text_sim_neg_fea']
        vision_sim_pos_fea = inputs['vision_sim_pos_fea']
        vision_sim_neg_fea = inputs['vision_sim_neg_fea']
        
        if not self.num_pos:
            self.num_pos = text_sim_pos_fea.size(1)
            self.num_neg = text_sim_neg_fea.size(1)
        
        text_fea = self.text_linear(text_fea).mean(1)
        vision_fea = self.vision_linear(vision_fea).mean(1)
        
        text_sim_pos_fea = self.retrieval_text_linear(text_sim_pos_fea)
        text_sim_neg_fea = self.retrieval_text_linear(text_sim_neg_fea)
        vision_sim_pos_fea = self.retrieval_vision_linear(vision_sim_pos_fea)
        vision_sim_neg_fea = self.retrieval_vision_linear(vision_sim_neg_fea)
        
        text_shared_fea, text_shared_fea_retrieval, text_specific_fea, text_specific_fea_retrieval = self.text_disentangled_encoder(text_fea, text_sim_pos_fea, text_sim_neg_fea)
        vision_shared_fea, vision_shared_fea_retrieval, vision_specific_fea, vision_specific_fea_retrieval = self.vision_disentangled_encoder(vision_fea, vision_sim_pos_fea, vision_sim_neg_fea)
        
        shared_fea = torch.stack([text_shared_fea, vision_shared_fea], dim=1).mean(1)
        specific_fea = torch.stack([text_specific_fea, vision_specific_fea], dim=1).mean(1)
        shared_fea_retrieval = torch.stack([text_shared_fea_retrieval, vision_shared_fea_retrieval], dim=1).mean(1)
        specific_fea_retrieval = torch.stack([text_specific_fea_retrieval, vision_specific_fea_retrieval], dim=1).mean(1)

        fea = torch.stack([shared_fea, specific_fea], dim=1).mean(1)
        pre = self.classifier(fea)
        
        return {
            'pred': pre,
            'shared_fea': shared_fea,
            'specific_fea': specific_fea,
            'shared_fea_retrieval': shared_fea_retrieval,
            'specific_fea_retrieval': specific_fea_retrieval,
            'fea': fea
        }

    def cal_loss(self, **kargs):
        shared_fea = kargs['shared_fea']
        specific_fea = kargs['specific_fea']
        shared_fea_retrieval = kargs['shared_fea_retrieval']
        specific_fea_retrieval = kargs['specific_fea_retrieval']
        shared_fea_retrieval_mean = shared_fea_retrieval.mean(1)
        specific_fea_retrieval_mean = specific_fea_retrieval.mean(1)
        pred = kargs['pred']
        label = kargs['label']
        
        loss_contrastive = contrastive_loss(shared_fea, shared_fea_retrieval[:, :self.num_pos, :], shared_fea_retrieval[:, self.num_pos:, :], label)
        
        match self.l_dis:
            case 'Orth':
                loss_dis = orthogonal_loss(shared_fea, specific_fea) + orthogonal_loss(shared_fea_retrieval_mean, specific_fea_retrieval_mean)
            case 'CE':
                specific_domain_pre = self.specific_domain_classifier(specific_fea)
                retrieval_specific_domain_pre = self.retrieval_specific_domain_classifier(specific_fea_retrieval_mean)
                label_0 = torch.zeros_like(label)
                label_1 = torch.ones_like(label)
                loss_dis = F.cross_entropy(specific_domain_pre, label_0) + F.cross_entropy(retrieval_specific_domain_pre, label_1)
            case 'Contrastive' | 'CL':
                margin = 1.0

                distances = torch.cdist(specific_fea, specific_fea_retrieval_mean, p=2)
                labels = torch.zeros_like(distances, device=specific_fea.device)

                loss_dis = torch.mean(
                    labels * (distances ** 2) +  # Positive pairs: minimize distance (not used here)
                    (1 - labels) * F.relu(margin - distances) ** 2  # Negative pairs: enforce margin
                )
            case _:
                raise NotImplementedError(f"Loss {self.l_dis} not implemented")
        
        match self.l_align:
            case 'KL':
                loss_align = kl_divergence(shared_fea, shared_fea_retrieval_mean)
            case 'L1':
                loss_align = F.l1_loss(shared_fea, shared_fea_retrieval_mean)
            case 'L2':
                loss_align = F.mse_loss(shared_fea, shared_fea_retrieval_mean)
            case 'CE':
                shared_pre = self.shared_domain_classifier(shared_fea)
                shared_pre_retrieval = self.shared_domain_classifier(shared_fea_retrieval_mean)
                shared_pre = torch.cat([shared_pre, shared_pre_retrieval], dim=0)
                uniform_target = torch.full_like(shared_pre, 0.5)
                shared_pre_log_prob = F.log_softmax(shared_pre, dim=1)
                loss_align = -torch.mean(torch.sum(uniform_target * shared_pre_log_prob, dim=1))
            case _:
                raise NotImplementedError(f"Loss {self.l_align} not implemented")
        
        loss_cls = F.cross_entropy(pred, label)
        
        lambda_cls = 1.0
        lambda_dis = self.gamma
        lambda_align = self.lambd
        lambda_contrastive = self.omega
        
        loss = (lambda_cls * loss_cls) + (lambda_dis * loss_dis) + (lambda_align * loss_align) + (lambda_contrastive * loss_contrastive)
        return loss, loss_cls