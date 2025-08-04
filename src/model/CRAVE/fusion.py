import torch.nn as nn
import torch
from einops import rearrange
from torch_geometric.nn import GCNConv, GATConv, GATv2Conv
import torch.nn.functional as F


class ModalityAttFusion(nn.Module):
    def __init__(self, hid_dim=128, num_head=8, dropout=0.2, alpha=0.5):
        super(ModalityAttFusion, self).__init__()
        self.pos_attn = nn.MultiheadAttention(embed_dim=hid_dim, num_heads=num_head, dropout=dropout, batch_first=True)
        self.neg_attn = nn.MultiheadAttention(embed_dim=hid_dim, num_heads=num_head, dropout=dropout, batch_first=True)
        
        self.alpha = alpha
    
    def forward(self, query, pos, neg):
        query = rearrange(query, 'b d -> b 1 d')
        # pos = rearrange(pos, 'b n l d -> b (n l) d')
        # neg = rearrange(neg, 'b n l d -> b (n l) d')
        
        pos_attn, _ = self.pos_attn(query, pos, pos)
        neg_attn, _ = self.neg_attn(query, neg, neg)
        
        ret = self.alpha * pos_attn + (1 - self.alpha) * neg_attn + query
        
        ret = rearrange(ret, 'b 1 d -> b d')
        return ret


class GNNExpertAggregator(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_experts, dropout=0.2):
        super(GNNExpertAggregator, self).__init__()
        self.conv1 = GATConv(in_channels, int(hidden_channels / 4), heads=4, dropout=dropout)
        # self.conv1 = GATConv(in_channels, hidden_channels, dropout=dropout)
        # self.conv2 = GATConv(hidden_channels, int(hidden_channels / 8), heads=8, dropout=dropout)
        self.conv2 = GATConv(hidden_channels, hidden_channels, dropout=dropout)
        # self.conv3 = GATConv(hidden_channels, hidden_channels, dropout=dropout)
        self.num_experts = num_experts
        self.hidden_channels = hidden_channels

        self.experts = nn.ModuleList([
            nn.Linear(hidden_channels, hidden_channels) for _ in range(num_experts)
        ])

    def forward(self, x, edge_index, center_node_idxs):
        mask = torch.ones(x.size(0), dtype=torch.bool, device=x.device)
        mask[center_node_idxs] = False
        
        origin_center_nodes = x[center_node_idxs]
        origin_expert_nodes = x[mask]
        
        # Apply GCN layers
        # x = F.dropout(x, p=0.4, training=self.training)
        x = self.conv1(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv2(x, edge_index)
        # x = F.elu(x)
        # x = F.dropout(x, p=0.6, training=self.training)
        # x = self.conv3(x, edge_index)

        # Gather the center nodes and expert nodes (exclude center nodes)
        center_nodes = x[center_node_idxs]  # Shape: [num_center_nodes, hidden_channels]

        # Create a mask to exclude center nodes from the expert set
        
        expert_nodes = x[mask]  # Shape: [num_expert_nodes, hidden_channels]

        # Compute attention scores between center nodes and expert nodes
        attention_scores = center_nodes @ expert_nodes.T  # Shape: [num_center_nodes, num_expert_nodes]
        attention_weights = F.softmax(attention_scores, dim=1)  # Normalize over expert nodes

        # Apply each expert transformation to expert nodes
        expert_outputs = torch.stack(
            [self.experts[i](origin_expert_nodes) for i in range(self.num_experts)],
            dim=0  # Shape: [num_experts, num_expert_nodes, hidden_channels]
        )

        # Compute weighted expert outputs
        weighted_expert_outputs = torch.einsum('cn,enh->ceh', attention_weights, expert_outputs)

        # Sum over experts to get the aggregated expert output
        aggregated_expert_output = weighted_expert_outputs.sum(dim=1)  # Shape: [num_center_nodes, hidden_channels]

        # Add the aggregated expert output to the corresponding center nodes
        center_node_output = origin_center_nodes + aggregated_expert_output  # Shape: [num_center_nodes, hidden_channels]

        return center_node_output


class ModalityGraphFusion(nn.Module):
    def __init__(self, hid_dim=128, num_head=1, dropout=0.2, alpha=0.5):
        super(ModalityGraphFusion, self).__init__()
        self.pos_gmoe = GNNExpertAggregator(hid_dim, hid_dim, num_head)
        self.neg_gmoe = GNNExpertAggregator(hid_dim, hid_dim, num_head)
        self.alpha = alpha

    def forward(self, query, pos, neg):
        # query (b, d)
        # pos (b, n, d)
        # neg (b, n, d)
        pos = rearrange(pos, 'b n d -> (b n) d')
        neg = rearrange(neg, 'b n d -> (b n) d')

        pos_x = torch.cat([query, pos], dim=0)
        neg_x = torch.cat([query, neg], dim=0)

        b, q_dim = query.shape
        n = pos.shape[0] // b  # Number of pos/neg samples per batch

        # Corrected edge_index for positive samples
        pos_edge_index = torch.cat([
            torch.stack([
                torch.full((n,), i, dtype=torch.long),  # Query node index i
                torch.arange(b + i * n, b + (i + 1) * n, dtype=torch.long)  # Adjusted indices for pos nodes
            ], dim=0)
            for i in range(b)
        ], dim=1).to(query.device)

        # Corrected edge_index for negative samples
        neg_edge_index = torch.cat([
            torch.stack([
                torch.full((n,), i, dtype=torch.long),  # Query node index i
                torch.arange(b + i * n, b + (i + 1) * n, dtype=torch.long)  # Adjusted indices for neg nodes
            ], dim=0)
            for i in range(b)
        ], dim=1).to(query.device)

        center_node_idx = torch.arange(query.size(0), dtype=torch.long).to(query.device)
        # print shape of pos_x, pos_edge_index, center_node_idx
        # print(pos_x.shape, pos_edge_index.shape, center_node_idx.shape)
        # print(pos_edge_index[0][:512])
        # print(pos_edge_index[1][:512])
        # exit()

        pos_ret = self.pos_gmoe(pos_x, pos_edge_index, center_node_idx)
        neg_ret = self.neg_gmoe(neg_x, neg_edge_index, center_node_idx)

        ret = self.alpha * pos_ret + (1 - self.alpha) * neg_ret + query

        return ret


class ModalityLinear(nn.Module):
    def __init__(self, fea_dim=128):
        super().__init__()
        # self.linear = nn.LazyLinear(fea_dim)
        self.linear = nn.Sequential(
            nn.LazyLinear(fea_dim),
            # nn.ReLU(),
            # nn.Linear(fea_dim, fea_dim)
        )
        
    def forward(self, x):
        return self.linear(x)

class ModalityRetrievalLinear(nn.Module):
    def __init__(self, fea_dim=128):
        super().__init__()
        # self.linear = nn.LazyLinear(fea_dim)
        self.linear = nn.Sequential(
            nn.LazyLinear(fea_dim),
            nn.ReLU(),
            nn.Linear(fea_dim, fea_dim)
        )
        
    def forward(self, x):
        return self.linear(x)


class ModalityShareLinear(nn.Module):
    def __init__(self, fea_dim=128):
        super().__init__()
        
        
    def forward(self, x):
        return self.linear(x)