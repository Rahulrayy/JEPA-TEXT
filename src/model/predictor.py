import torch
import torch.nn as nn

class Predictor(nn.Module):
    def __init__(self, input_dim=768, pred_dim=384, output_dim=768, num_layers=3, num_heads=6):
        super().__init__()

        # project down first - predictor is narrower than encoder on purpose
        # a too-powerful predictor can cheat by copying encoder output directly
        self.input_proj = nn.Linear(input_dim, pred_dim)

        layer = nn.TransformerEncoderLayer(
            d_model=pred_dim,
            nhead=num_heads,
            dim_feedforward=pred_dim * 4,
            dropout=0.1,
            batch_first=True,  # expects (B, L, D) not (L, B, D)
            norm_first=True,   # pre-norm is more stable during early training
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)

        # project back up to match target encoder output dim
        self.output_proj = nn.Linear(pred_dim, output_dim)

    def forward(self, context_reps, mask_positions, attention_mask):
        # context_reps is (B, L, D) from the context encoder
        x = self.input_proj(context_reps)
        x = self.transformer(x, src_key_padding_mask=(attention_mask == 0))

        # extract only the masked positions - these are what we compute loss on
        # mask_positions is (B, L) bool
        pred = self.output_proj(x)
        masked_pred = pred[mask_positions]  # (num_masked_tokens_in_batch, D)
        return masked_pred
