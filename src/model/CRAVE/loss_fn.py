import torch
import torch.nn as nn
import torch.nn.functional as F


def orthogonal_loss(A, B):
    """
    Calculate the orthogonal loss between each pair of vectors A and B in a batch and return the average.

    Parameters:
        A: Tensor of shape (batch_size, d)
        B: Tensor of shape (batch_size, d)

    Returns:
        A scalar representing the orthogonal loss
    """
    # Calculate the dot product for each pair of vectors, resulting in shape (batch_size,)
    dot_product = torch.sum(A * B, dim=1)
    
    # Calculate the square of each dot product, still of shape (batch_size,)
    dot_product_sq = dot_product ** 2
    
    # Take the average to obtain a scalar loss
    loss = torch.mean(dot_product_sq)
    return loss


def kl_divergence(p, q):
    """
    Computes the Kullback-Leibler (KL) divergence between two tensors.
    
    Args:
        p (torch.Tensor): The first tensor, representing the predicted distribution (shape: (bs, dim)).
        q (torch.Tensor): The second tensor, representing the target distribution (shape: (bs, dim)).

    Returns:
        torch.Tensor: The mean KL divergence between p and q across the batch.
    """
    # Apply log_softmax to p and softmax to q to ensure valid probability distributions
    p_log_softmax = F.log_softmax(p, dim=-1)
    q_softmax = F.softmax(q, dim=-1)
    
    # Compute the KL divergence
    kl_div = F.kl_div(p_log_softmax, q_softmax, reduction='batchmean')
    
    return kl_div

def l1_loss(p, q):
    """
    Computes the L1 loss between two tensors directly.
    
    Args:
        p (torch.Tensor): The first tensor (shape: (bs, dim)).
        q (torch.Tensor): The second tensor (shape: (bs, dim)).

    Returns:
        torch.Tensor: The mean L1 loss between p and q across the batch.
    """
    # Compute the L1 loss
    l1 = torch.mean(torch.abs(p - q))
    
    return l1

def l1_loss_softmax(p, q):
    """
    Computes the L1 loss between two tensors.
    
    Args:
        p (torch.Tensor): The first tensor, representing the predicted distribution (shape: (bs, dim)).
        q (torch.Tensor): The second tensor, representing the target distribution (shape: (bs, dim)).

    Returns:
        torch.Tensor: The mean L1 loss between p and q across the batch.
    """
    # Apply softmax to both p and q to ensure valid probability distributions
    p_softmax = F.softmax(p, dim=-1)
    q_softmax = F.softmax(q, dim=-1)
    
    # Compute the L1 loss
    l1 = torch.mean(torch.abs(p_softmax - q_softmax))
    
    return l1

def l2_loss_softmax(p, q):
    """
    Computes the L2 loss (Mean Squared Error) between two tensors.
    
    Args:
        p (torch.Tensor): The first tensor, representing the predicted distribution (shape: (bs, dim)).
        q (torch.Tensor): The second tensor, representing the target distribution (shape: (bs, dim)).

    Returns:
        torch.Tensor: The mean L2 loss between p and q across the batch.
    """
    # Apply softmax to both p and q to ensure valid probability distributions
    p_softmax = F.softmax(p, dim=-1)
    q_softmax = F.softmax(q, dim=-1)
    
    # Compute the L2 loss
    l2 = torch.mean((p_softmax - q_softmax) ** 2)
    
    return l2

def l2_loss(p, q):
    """
    Computes the L2 loss (Mean Squared Error) between two tensors directly.
    
    Args:
        p (torch.Tensor): The first tensor (shape: (bs, dim)).
        q (torch.Tensor): The second tensor (shape: (bs, dim)).

    Returns:
        torch.Tensor: The mean L2 loss between p and q across the batch.
    """
    # Compute the L2 loss
    l2 = torch.mean((p - q) ** 2)
    
    return l2


def contrastive_loss(anchor, positive, negative, labels, temperature=0.1, eps=1e-8):
    """
    Computes the contrastive loss between anchor, positive and negative samples.
    
    Args:
        anchor: Anchor features [batch_size, d]
        positive: Positive features [batch_size, num_pos, d]
        negative: Negative features [batch_size, num_neg, d]
        labels: Binary labels [batch_size] (1 for positive, 0 for negative)
        temperature: Temperature parameter for scaling similarities
        eps: Small constant for numerical stability
        
    Returns:
        torch.Tensor: Computed contrastive loss
    """
    bs, n_pos, d = positive.size()
    n_neg = negative.size(1)
    device = anchor.device

    # Calculate similarity between anchor and positive/negative samples
    anchor_expanded_pos = anchor.unsqueeze(1)  # [bs, 1, d]
    anchor_expanded_neg = anchor.unsqueeze(1)  # [bs, 1, d]
    pos_sim = torch.matmul(anchor_expanded_pos, positive.transpose(1, 2)).squeeze(1) / temperature  # [bs, n_pos]
    neg_sim = torch.matmul(anchor_expanded_neg, negative.transpose(1, 2)).squeeze(1) / temperature  # [bs, n_neg]

    # Separate loss calculation based on labels
    pos_mask = labels == 1  # [bs]
    neg_mask = labels == 0  # [bs]
    
    loss_pos = torch.tensor(0.0, device=device)
    loss_neg = torch.tensor(0.0, device=device)

    if pos_mask.sum() > 0:
        pos_exp = torch.exp(pos_sim[pos_mask])
        neg_exp = torch.exp(neg_sim[pos_mask]).sum(dim=1, keepdim=True)
        denominator = pos_exp + neg_exp + eps
        loss_pos = -torch.log((pos_exp / denominator) + eps).mean()
    
    if neg_mask.sum() > 0:
        # When label is 0, swap the roles of positive and negative
        pos_exp = torch.exp(neg_sim[neg_mask])
        neg_exp = torch.exp(pos_sim[neg_mask]).sum(dim=1, keepdim=True)
        denominator = pos_exp + neg_exp + eps
        loss_neg = -torch.log((pos_exp / denominator) + eps).mean()
    
    # Combine losses (by taking average)
    total_loss = (loss_pos + loss_neg) / 2
    return total_loss
