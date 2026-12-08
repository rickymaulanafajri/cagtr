import os
import sys
import torch
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.loader import StandardScaler, load_dataset, generate_sliding_window
from src.models.dynamic_graph import ContextAwareDynamicGraph
from src.models.spatial_transformer import SpatialGraphTransformer
from src.models.temporal_reasoning import MultiScaleTemporalReasoning
from src.models.st_interaction import SpatioTemporalInteraction
from src.models.prediction_head import PredictionHead
from src.models.cagt_mstr import CAGTMSTRNet
from src.utils.metrics import compute_all_metrics, masked_mae_np, masked_rmse_np, masked_mape_np

def test_scaler_and_sliding_window():
    dummy_data = np.random.randn(100, 10, 2)
    scaler = StandardScaler()
    scaler.fit(dummy_data)
    norm_data = scaler.transform(dummy_data)
    inv_data = scaler.inverse_transform(norm_data[..., :1])
    assert norm_data.shape == dummy_data.shape
    assert inv_data.shape == (100, 10, 1)

    X, Y = generate_sliding_window(dummy_data, window_in=12, window_out=12)
    assert X.shape == (77, 12, 10, 2)
    assert Y.shape == (77, 12, 10, 1)
    print("[PASS] Scaler & Sliding Window test passed.")


def test_step5_dynamic_graph():
    B, T, N, C, d = 4, 12, 20, 3, 32
    x = torch.randn(B, T, N, C)
    dyn_graph = ContextAwareDynamicGraph(num_nodes=N, in_dim=C, embed_dim=d, top_k=5)
    A_dyn = dyn_graph(x)
    assert A_dyn.shape == (B, N, N)
    # Check row-sum is approximately 1 (Softmax property)
    torch.testing.assert_close(A_dyn.sum(dim=-1), torch.ones(B, N), rtol=1e-3, atol=1e-3)
    print("[PASS] Step 5 Context-Aware Dynamic Graph test passed.")


def test_step6_spatial_transformer():
    B, T, N, d = 4, 12, 20, 32
    x = torch.randn(B, T, N, d)
    A_dyn = torch.softmax(torch.randn(B, N, N), dim=-1)
    st = SpatialGraphTransformer(in_dim=d, embed_dim=d, num_heads=4)
    h_spatial = st(x, A_dyn)
    assert h_spatial.shape == (B, T, N, d)
    print("[PASS] Step 6 Spatial Graph Transformer test passed.")


def test_step7_temporal_reasoning():
    B, T, N, C, d = 4, 12, 20, 3, 32
    x = torch.randn(B, T, N, C)
    tr = MultiScaleTemporalReasoning(in_dim=C, embed_dim=d)
    h_temp = tr(x)
    assert h_temp.shape == (B, T, N, d)
    print("[PASS] Step 7 Multi-Scale Temporal Reasoning test passed.")


def test_step8_st_interaction():
    B, T, N, d = 4, 12, 20, 32
    h_s = torch.randn(B, T, N, d)
    h_t = torch.randn(B, T, N, d)
    st_inter = SpatioTemporalInteraction(embed_dim=d, num_heads=4)
    h_st = st_inter(h_s, h_t)
    assert h_st.shape == (B, T, N, d)
    print("[PASS] Step 8 Spatio-Temporal Interaction test passed.")


def test_step9_prediction_head():
    B, T_in, T_out, N, d = 4, 12, 12, 20, 32
    h_st = torch.randn(B, T_in, N, d)
    pred_head = PredictionHead(embed_dim=d, window_in=T_in, window_out=T_out, out_dim=1)
    y_hat = pred_head(h_st)
    assert y_hat.shape == (B, T_out, N, 1)
    print("[PASS] Step 9 Prediction Head test passed.")


def test_cagt_mstr_end_to_end():
    B, T_in, T_out, N, C, d = 2, 12, 12, 15, 3, 32
    x = torch.randn(B, T_in, N, C)
    model = CAGTMSTRNet(
        num_nodes=N,
        in_dim=C,
        embed_dim=d,
        top_k=5,
        num_heads=2,
        window_in=T_in,
        window_out=T_out,
        out_dim=1
    )
    y_hat = model(x)
    assert y_hat.shape == (B, T_out, N, 1)
    print("[PASS] End-to-End CAGT-MSTR Network forward pass test passed.")


def test_step10_metrics():
    preds = np.array([[[10.0, 20.0], [30.0, 40.0]]])
    labels = np.array([[[12.0, 18.0], [33.0, 38.0]]])
    res = compute_all_metrics(preds, labels)
    assert "MAE" in res and "RMSE" in res and "MAPE" in res
    assert res["MAE"] > 0
    print("[PASS] Step 10 Evaluation Metrics test passed.")


if __name__ == "__main__":
    test_scaler_and_sliding_window()
    test_step5_dynamic_graph()
    test_step6_spatial_transformer()
    test_step7_temporal_reasoning()
    test_step8_st_interaction()
    test_step9_prediction_head()
    test_cagt_mstr_end_to_end()
    test_step10_metrics()
    print("\n[PASS] ALL UNIT TESTS PASSED SUCCESSFULLY!")
