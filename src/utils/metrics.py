import numpy as np
import torch

def masked_mae_np(preds, labels, null_val=0.0):
    """
    Step 10.1: Masked Mean Absolute Error (MAE)
    """
    if np.isnan(null_val):
        mask = ~np.isnan(labels)
    else:
        mask = (labels > null_val + 1e-5)
    mask = mask.astype(np.float32)
    mask_mean = np.mean(mask)
    if mask_mean > 0:
        mask /= mask_mean
    mask = np.where(np.isnan(mask), 0.0, mask)
    loss = np.abs(preds - labels)
    loss = loss * mask
    loss = np.where(np.isnan(loss), 0.0, loss)
    return float(np.mean(loss))


def masked_rmse_np(preds, labels, null_val=0.0):
    """
    Step 10.2: Masked Root Mean Squared Error (RMSE)
    """
    if np.isnan(null_val):
        mask = ~np.isnan(labels)
    else:
        mask = (labels > null_val + 1e-5)
    mask = mask.astype(np.float32)
    mask_mean = np.mean(mask)
    if mask_mean > 0:
        mask /= mask_mean
    mask = np.where(np.isnan(mask), 0.0, mask)
    loss = (preds - labels) ** 2
    loss = loss * mask
    loss = np.where(np.isnan(loss), 0.0, loss)
    return float(np.sqrt(np.mean(loss)))


def masked_mape_np(preds, labels, null_val=10.0):
    """
    Step 10.3: Masked Mean Absolute Percentage Error (MAPE)
    Standard traffic benchmark filtering: null_val=10.0 (filters zero/near-zero traffic values)
    """
    if np.isnan(null_val):
        mask = ~np.isnan(labels)
    else:
        mask = (labels > null_val + 1e-5)
    mask = mask.astype(np.float32)
    mask_mean = np.mean(mask)
    if mask_mean > 0:
        mask /= mask_mean
    mask = np.where(np.isnan(mask), 0.0, mask)
    loss = np.abs((preds - labels) / np.maximum(labels, 1e-5))
    loss = loss * mask
    loss = np.where(np.isnan(loss), 0.0, loss)
    return float(np.mean(loss) * 100.0)


def masked_mae_torch(preds, labels, scaler=None, null_val=0.0):
    """
    Masked MAE Loss for PyTorch training (evaluated in physical target units if scaler is provided)
    """
    if scaler is not None:
        ch = getattr(scaler, 'target_channel', 2)
        if isinstance(scaler.mean, np.ndarray):
            mean = torch.tensor(scaler.mean[..., ch:ch+1], device=preds.device, dtype=preds.dtype)
            std = torch.tensor(scaler.std[..., ch:ch+1], device=preds.device, dtype=preds.dtype)
        else:
            mean = scaler.mean
            std = scaler.std
        preds = preds * std + mean
        labels = labels * std + mean

    if torch.isnan(torch.tensor(null_val)):
        mask = ~torch.isnan(labels)
    else:
        mask = (labels > null_val + 1e-5)
    mask = mask.float()
    mask_mean = torch.mean(mask)
    mask = mask / (mask_mean + 1e-8)
    loss = torch.abs(preds - labels)
    loss = loss * mask
    loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
    return torch.mean(loss)


def compute_all_metrics(preds, labels, scaler=None, null_val=0.0, mape_null_val=10.0):
    """
    Step 10: Predictions evaluation across MAE, RMSE, and MAPE
    """
    if isinstance(preds, torch.Tensor):
        preds = preds.detach().cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.detach().cpu().numpy()

    if scaler is not None:
        preds = scaler.inverse_transform(preds)
        labels = scaler.inverse_transform(labels)

    mae = masked_mae_np(preds, labels, null_val=null_val)
    rmse = masked_rmse_np(preds, labels, null_val=null_val)
    mape = masked_mape_np(preds, labels, null_val=mape_null_val)

    return {"MAE": mae, "RMSE": rmse, "MAPE": mape}


def evaluate_15min_horizon(preds, labels, scaler=None, mape_null_val=10.0):
    """
    Evaluates sub-horizons for 15-minute traffic prediction:
      - Horizon 1 (5 Minutes Ahead)
      - Horizon 2 (10 Minutes Ahead)
      - Horizon 3 (15 Minutes Ahead - Primary Target)
      - Cumulative 15-Minute Average (Horizons 1-3)
    """
    if isinstance(preds, torch.Tensor):
        preds = preds.detach().cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.detach().cpu().numpy()

    if scaler is not None:
        preds = scaler.inverse_transform(preds)
        labels = scaler.inverse_transform(labels)

    # Extract sub-horizons (h=0: 5min, h=1: 10min, h=2: 15min)
    horizons_res = {}
    for h_idx in range(min(3, preds.shape[1])):
        h_name = f"Horizon {h_idx + 1} ({(h_idx + 1) * 5} Min)"
        pred_h = preds[:, h_idx:h_idx+1, :, :]
        label_h = labels[:, h_idx:h_idx+1, :, :]
        horizons_res[h_name] = {
            "MAE": masked_mae_np(pred_h, label_h),
            "RMSE": masked_rmse_np(pred_h, label_h),
            "MAPE": masked_mape_np(pred_h, label_h, null_val=mape_null_val)
        }

    # 15-Minute Target (Horizon 3 / index 2)
    h15_idx = min(2, preds.shape[1] - 1)
    pred_15 = preds[:, h15_idx:h15_idx+1, :, :]
    label_15 = labels[:, h15_idx:h15_idx+1, :, :]
    
    h15_metrics = {
        "MAE": masked_mae_np(pred_15, label_15),
        "RMSE": masked_rmse_np(pred_15, label_15),
        "MAPE": masked_mape_np(pred_15, label_15, null_val=mape_null_val)
    }

    # Cumulative 15-min window average (Horizons 1-3)
    max_h = min(3, preds.shape[1])
    pred_window = preds[:, :max_h, :, :]
    label_window = labels[:, :max_h, :, :]

    window_metrics = {
        "MAE": masked_mae_np(pred_window, label_window),
        "RMSE": masked_rmse_np(pred_window, label_window),
        "MAPE": masked_mape_np(pred_window, label_window, null_val=mape_null_val)
    }

    return {
        "15min_horizon": h15_metrics,
        "sub_horizons": horizons_res,
        "15min_window_avg": window_metrics,
        "unscaled_preds": preds,
        "unscaled_labels": labels
    }


def evaluate_target_horizon(preds, labels, horizon_min=15, scaler=None, mape_null_val=10.0):
    """
    Evaluates predictions for specific traffic forecasting horizons (e.g. 15, 30, 60 minutes):
      - 15 Min -> Horizon 3 (step index 2)
      - 30 Min -> Horizon 6 (step index 5)
      - 60 Min -> Horizon 12 (step index 11)
    Returns dictionary with target horizon metrics, sub-horizon breakdown, and cumulative window average metrics.
    """
    if isinstance(preds, torch.Tensor):
        preds = preds.detach().cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.detach().cpu().numpy()

    if scaler is not None:
        preds = scaler.inverse_transform(preds)
        labels = scaler.inverse_transform(labels)

    step_target = max(1, min(horizon_min // 5, preds.shape[1]))
    target_idx = step_target - 1

    # Sub-horizon breakdown
    horizons_res = {}
    for h_idx in range(step_target):
        h_name = f"Horizon {h_idx + 1} ({(h_idx + 1) * 5} Min)"
        pred_h = preds[:, h_idx:h_idx+1, :, :]
        label_h = labels[:, h_idx:h_idx+1, :, :]
        horizons_res[h_name] = {
            "MAE": masked_mae_np(pred_h, label_h),
            "RMSE": masked_rmse_np(pred_h, label_h),
            "MAPE": masked_mape_np(pred_h, label_h, null_val=mape_null_val)
        }

    # Specific Target Horizon (e.g., 15min / 30min / 60min)
    pred_target = preds[:, target_idx:target_idx+1, :, :]
    label_target = labels[:, target_idx:target_idx+1, :, :]

    target_metrics = {
        "MAE": masked_mae_np(pred_target, label_target),
        "RMSE": masked_rmse_np(pred_target, label_target),
        "MAPE": masked_mape_np(pred_target, label_target, null_val=mape_null_val)
    }

    # Cumulative window average up to target horizon
    pred_window = preds[:, :step_target, :, :]
    label_window = labels[:, :step_target, :, :]

    window_metrics = {
        "MAE": masked_mae_np(pred_window, label_window),
        "RMSE": masked_rmse_np(pred_window, label_window),
        "MAPE": masked_mape_np(pred_window, label_window, null_val=mape_null_val)
    }

    return {
        "horizon_min": horizon_min,
        "target_step": step_target,
        "target_metrics": target_metrics,
        "sub_horizons": horizons_res,
        "window_metrics": window_metrics,
        "unscaled_preds": preds,
        "unscaled_labels": labels
    }

