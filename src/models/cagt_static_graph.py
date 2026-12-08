import torch
import torch.nn as nn
from .static_graph import StaticGraph
from .spatial_transformer import SpatialGraphTransformer
from .temporal_reasoning import MultiScaleTemporalReasoning
from .st_interaction import SpatioTemporalInteraction
from .prediction_head import PredictionHead

class CAGTRStaticGraphNet(nn.Module):
    """
    CAGTR-StaticGraph Network
    Ablation Model: CAGTR with Fixed Top-K Static Graph Adjacency Matrix
    
    Preserves SGT 2.0, MSTR, STIM, and Prediction Head completely unchanged.
    Replaces Context-Aware Dynamic Graph with StaticGraph.
    """
    def __init__(
        self,
        num_nodes,
        in_dim=1,
        embed_dim=64,
        top_k=10,
        num_heads=4,
        window_in=12,
        window_out=12,
        out_dim=1,
        dropout=0.1
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.in_dim = in_dim
        self.embed_dim = embed_dim
        self.window_in = window_in
        self.window_out = window_out

        # Step 5 (Ablation): Fixed Top-K Static Graph
        self.static_graph = StaticGraph(
            num_nodes=num_nodes,
            in_dim=in_dim,
            embed_dim=embed_dim,
            top_k=top_k
        )

        # Step 6: Spatial Graph Transformer (SGT 2.0)
        self.spatial_transformer = SpatialGraphTransformer(
            in_dim=in_dim,
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout
        )

        # Step 7: Multi-Scale Temporal Reasoning (MSTR)
        self.temporal_reasoning = MultiScaleTemporalReasoning(
            in_dim=in_dim,
            embed_dim=embed_dim,
            dropout=dropout
        )

        # Step 8: Spatio-Temporal Interaction (STIM)
        self.st_interaction = SpatioTemporalInteraction(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout
        )

        # Step 9: Prediction Head
        self.prediction_head = PredictionHead(
            embed_dim=embed_dim,
            window_in=window_in,
            window_out=window_out,
            out_dim=out_dim,
            dropout=dropout
        )

    def forward(self, x, spatial_prior=None):
        """
        Input:
            x: (B, window_in, N, in_dim) - Historical traffic window
            spatial_prior: Optional (N, N) distance prior matrix
        Returns:
            y_hat: (B, window_out, N, out_dim) - Multi-step future traffic forecast
        """
        # Step 5: Generate Fixed Top-K Static Adjacency Matrix
        A_static = self.static_graph(x, external_prior=spatial_prior)  # (B, N, N)

        # Step 6: Spatial Graph Transformer Processing (SGT 2.0)
        h_spatial = self.spatial_transformer(x, A_static)  # (B, window_in, N, embed_dim)

        # Step 7: Multi-Scale Temporal Reasoning Processing (MSTR)
        h_temporal = self.temporal_reasoning(x)             # (B, window_in, N, embed_dim)

        # Step 8: Spatio-Temporal Interaction (STIM)
        h_st = self.st_interaction(h_spatial, h_temporal)   # (B, window_in, N, embed_dim)

        # Step 9: Multi-Horizon Future Prediction Head
        y_hat = self.prediction_head(h_st)                  # (B, window_out, N, out_dim)

        return y_hat
