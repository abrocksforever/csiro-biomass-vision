import torch
from config import Config

def weighted_huber_loss(preds, target, delta=Config.HUBER_DELTA):
    """
    Robust regression loss that handles outliers in biomass data.
    """
    weights_list = list(Config.TARGET_WEIGHTS.values())
    weights = torch.tensor(weights_list, device=preds.device).view(1, -1)
    
    diff = preds - target
    abs_diff = torch.abs(diff)
    mask = abs_diff <= delta
    
    loss_sq = 0.5 * (diff ** 2)
    loss_lin = delta * (abs_diff - 0.5 * delta)
    loss_elementwise = torch.where(mask, loss_sq, loss_lin)
    
    weighted_loss = loss_elementwise * weights
    return weighted_loss.mean()

def calculate_global_weighted_r2(y_true_log, y_pred_log, device="cpu"):
    """
    Calculates the competition metric: Weighted R2 score.
    Note: Inputs are expected to be log-transformed.
    """
    # Convert back to linear space
    y_true = torch.expm1(y_true_log).to(device).float()
    y_pred = torch.expm1(y_pred_log).to(device).float()
    y_pred = torch.clamp(y_pred, min=0.0)
    
    weights_list = list(Config.TARGET_WEIGHTS.values())
    weights = torch.tensor(weights_list, dtype=torch.float32, device=device)
    
    # Calculate R2 per column
    y_true_mean = torch.mean(y_true, dim=0)
    ss_res = torch.sum((y_true - y_pred) ** 2, dim=0) 
    ss_tot = torch.sum((y_true - y_true_mean) ** 2, dim=0)
    
    ss_tot = torch.clamp(ss_tot, min=1e-8)
    r2_per_col = 1.0 - (ss_res / ss_tot)
    
    # Weighted Average
    weighted_r2 = torch.sum(r2_per_col * weights) / torch.sum(weights)
    return weighted_r2.item()