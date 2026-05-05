import torch
import torch.nn as nn
import torch.nn.functional as F

def jepa_loss(pred, target, mode="cosine"):
    if mode == "mse":
        # raw mse is sensitive to embedding scale so cosine is usually better
        return F.mse_loss(pred, target)

    elif mode == "cosine":
        # cosine loss normalizes both sides, equivalent to mse on unit sphere
        pred_n = F.normalize(pred, dim=-1)
        tgt_n = F.normalize(target, dim=-1)
        # 2 - 2*cos(pred, tgt) gives 0 when identical and 4 when opposite
        return 2 - 2 * (pred_n * tgt_n).sum(dim=-1).mean()

    else:
        raise ValueError(f"unknown loss mode {mode}")
