import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class ContextAwareDynamicGraph(nn.Module):
    """
    Step 5: Context-Aware Dynamic Graph
      5.1 Node Representation (Learnable node embeddings E_node)
      5.2 Traffic Context (Temporal summary extracted from historical traffic X)
      5.3 Spatial Prior (Distance prior or learned static prior A_prior)
      5.4 Dynamic Relationship & Context Gating (Gated dynamic adjacency matrix computation)
      5.5 Top-K Graph (Sparsifying dynamic adjacency matrix via Top-K thresholding)
    """
    def __init__(self, num_nodes, in_dim, embed_dim, top_k=10):
        super().__init__()
        self.num_nodes = num_nodes
        self.embed_dim = embed_dim
        self.top_k = min(top_k, num_nodes)

        # 5.1 Node Representation
        self.node_embeddings = nn.Parameter(torch.randn(num_nodes, embed_dim))
        nn.init.xavier_uniform_(self.node_embeddings)

        # 5.2 Traffic Context Extractor
        self.traffic_proj = nn.Sequential(
            nn.Linear(in_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim)
        )

        # 5.3 Spatial Prior (Learnable static prior matrix)
        self.static_spatial_prior = nn.Parameter(torch.randn(num_nodes, num_nodes))
        nn.init.xavier_uniform_(self.static_spatial_prior)

        # 5.4 Context Gating
        self.gate_layer = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Sigmoid()
        )

        self.query_proj = nn.Linear(embed_dim, embed_dim)
        self.key_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x, external_prior=None):
        """
        Input:
            x: (B, T, N, in_dim) - Historical traffic window
            external_prior: Optional (N, N) static distance/adjacency prior
        Returns:
            A_dynamic: (B, N, N) - Context-aware sparse top-K dynamic adjacency matrix
        """
        B, T, N, C = x.shape

        # 5.2 Traffic Context (mean across temporal dimension T)
        x_summary = x.mean(dim=1)  # (B, N, in_dim)
        ctx_traffic = self.traffic_proj(x_summary)  # (B, N, embed_dim)

        # 5.1 Expand Node Embeddings to Batch: (B, N, embed_dim)
        node_rep = self.node_embeddings.unsqueeze(0).expand(B, -1, -1)

        # 5.4 Context Gating: Fuse Node Embeddings + Traffic Context
        concat_features = torch.cat([node_rep, ctx_traffic], dim=-1)  # (B, N, embed_dim * 2)
        gate = self.gate_layer(concat_features)  # (B, N, embed_dim)
        gated_node_rep = node_rep * gate + ctx_traffic * (1.0 - gate)  # (B, N, embed_dim)

        # Compute dynamic relationship matrix
        Q_dyn = self.query_proj(gated_node_rep)  # (B, N, embed_dim)
        K_dyn = self.key_proj(gated_node_rep)    # (B, N, embed_dim)

        # Raw dynamic adjacency scores: (B, N, N)
        A_raw = torch.matmul(Q_dyn, K_dyn.transpose(-1, -2)) / math.sqrt(self.embed_dim)

        # 5.3 Spatial Prior Integration
        if external_prior is not None:
            prior = external_prior.unsqueeze(0) if external_prior.dim() == 2 else external_prior
            A_raw = A_raw + prior
        else:
            A_raw = A_raw + self.static_spatial_prior.unsqueeze(0)

        # 5.5 Top-K Graph Sparsification
        topk_values, topk_indices = torch.topk(A_raw, k=self.top_k, dim=-1)
        
        # Mask out entries not in top-K with -inf
        mask = torch.full_like(A_raw, float('-inf'))
        mask.scatter_(-1, topk_indices, topk_values)

        # Softmax normalization across incoming connections (dim=-1)
        A_dynamic = F.softmax(mask, dim=-1)

        return A_dynamic
