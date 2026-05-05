import torch
import torch.nn as nn
from src.model.context_encoder import ContextEncoder
from src.model.target_encoder import TargetEncoder
from src.model.predictor import Predictor

class TextJEPA(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.context_encoder = ContextEncoder(
            model_name=cfg["model"]["base_model"],
            freeze_embeddings=cfg["model"].get("freeze_embeddings", False),
        )

        self.target_encoder = TargetEncoder(
            self.context_encoder,
            decay=cfg["ema"]["decay_start"],
        )

        hidden = self.context_encoder.hidden_dim
        self.predictor = Predictor(
            input_dim=hidden,
            pred_dim=cfg["model"]["predictor_dim"],
            output_dim=hidden,
            num_layers=cfg["model"]["predictor_layers"],
            num_heads=cfg["model"].get("predictor_heads", 6),
        )

    def forward(self, input_ids, masked_ids, attention_mask, mask_positions):
        # context encoder sees the masked input
        ctx = self.context_encoder(masked_ids, attention_mask)

        # target encoder sees the original clean input, no grad
        with torch.no_grad():
            tgt = self.target_encoder(input_ids, attention_mask)

        # predictor guesses what the target encoder would produce at masked spots
        pred = self.predictor(ctx, mask_positions, attention_mask)

        # pull out the actual target vectors at masked positions
        target = tgt[mask_positions]  # (num_masked, D)

        return pred, target
