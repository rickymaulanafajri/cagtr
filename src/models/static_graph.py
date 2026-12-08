import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class StaticGraph(nn.Module):
    """
    CAGTR-StaticGraph: Fixed Top-K Adjacency Matrix
    Replaces Context-Aware Dynamic Graph with a fixed Top-K adjacency matrix
    constructed from learnable node representations and static spatial prior,
    shared across inputs and graph layers.
    """
    def __init__(self, num_nodes, in_dim=1, embed_dim=64, top_k=10):
        super().__init__()
        self.num_nodes = num_nodes
        self.in_dim = in_dim
        self.embed_dim = embed_dim
        self.top_k = min(top_k, num_nodes)

        # Learnable node representations
        self.node_embeddings = nn.Parameter(torch.randn(num_nodes, embed_dim))
        nn.init.xavier_uniform_(self.node_embeddings)

        # Learnable static spatial prior matrix
        self.static_spatial_prior = nn.Parameter(torch.randn(num_nodes, num_nodes))
        nn.init.xavier_uniform_(self.static_spatial_prior)

        # Projections for static graph representation
        self.query_proj = nn.Linear(embed_dim, embed_dim)
        self.key_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x, external_prior=None):
        """
        Input:
            x: (B, T, N, in_dim) - Historical traffic window
            external_prior: Optional (N, N) static distance/adjacency prior
        Returns:
            A_static: (B, N, N) - Fixed sparse top-K adjacency matrix expanded to batch size
        """
        B, T, N, C = x.shape

        # Compute static node query/key projections
        Q_stat = self.query_proj(self.node_embeddings)  # (N, embed_dim)
        K_stat = self.key_proj(self.node_embeddings)    # (N, embed_dim)

        # Static adjacency raw scores: (N, N)
        A_raw = torch.matmul(Q_stat, K_stat.transpose(-1, -2)) / math.sqrt(self.embed_dim)

        # Spatial prior integration
        if external_prior is not None:
            prior = external_prior if external_prior.dim() == 2 else external_prior.squeeze(0)
            A_raw = A_raw + prior
        else:
            A_raw = A_raw + self.static_spatial_prior

        # Top-K Graph Sparsification
        topk_values, topk_indices = torch.topk(A_raw, k=self.top_k, dim=-1)

        # Mask out entries not in top-K with -inf
        mask = torch.full_like(A_raw, float('-inf'))
        mask.scatter_(-1, topk_indices, topk_values)

        # Softmax normalization across incoming connections (dim=-1)
        A_static_single = F.softmax(mask, dim=-1)  # (N, N)

        # Expand to batch dimension (B, N, N)
        A_static = A_static_single.unsqueeze(0).expand(B, -1, -1)

        return A_static
