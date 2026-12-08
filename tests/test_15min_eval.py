import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils.metrics import evaluate_15min_horizon
from eval_15min import save_txt_results

def test_15min_metrics_and_txt_export():
    # Dummy predictions and labels shape: (B=10, T_out=12, N=5, 1)
    preds = np.random.uniform(50.0, 100.0, (10, 12, 5, 1))
    labels = preds + np.random.normal(0, 2.0, (10, 12, 5, 1))

    res = evaluate_15min_horizon(preds, labels)
    
    assert "15min_horizon" in res
    assert "sub_horizons" in res
    assert "15min_window_avg" in res
    
    h15 = res["15min_horizon"]
    assert "MAE" in h15 and "RMSE" in h15 and "MAPE" in h15
    assert h15["MAE"] > 0
    assert h15["RMSE"] > 0
    assert h15["MAPE"] >= 0

    # Test saving text file report
    test_txt_path = "tests/scratch_15min_test.txt"
    save_txt_results(test_txt_path, "dummy_dataset.npz", res)
    
    assert os.path.exists(test_txt_path)
    with open(test_txt_path, "r", encoding="utf-8") as f:
        content = f.read()
    
    assert "CAGT-MSTR 15-Minute Traffic Forecasting Evaluation Results" in content
    assert "15-MINUTES PREDICTION RESULTS (HORIZON 3):" in content
    assert "MAE" in content and "RMSE" in content and "MAPE" in content

    # Cleanup
    if os.path.exists(test_txt_path):
        os.remove(test_txt_path)

    print("[PASS] 15-Minute Metrics & Text Export Test Passed!")

if __name__ == "__main__":
    test_15min_metrics_and_txt_export()
