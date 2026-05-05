import torch
import torch.nn as nn
import copy

class TargetEncoder(nn.Module):
    def __init__(self, context_encoder, decay=0.996):
        super().__init__()
        # deep copy so weights start identical but are fully independent
        self.encoder = copy.deepcopy(context_encoder)
        self.decay = decay

        # target encoder never receives gradients
        for p in self.encoder.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def update(self, context_encoder, decay=None):
        # ema update: target = decay * target + (1 - decay) * online
        d = decay if decay is not None else self.decay
        for t_param, c_param in zip(
            self.encoder.parameters(), context_encoder.parameters()
        ):
            t_param.data.mul_(d).add_(c_param.data, alpha=1.0 - d)

    @torch.no_grad()
    def forward(self, input_ids, attention_mask):
        # always no_grad here since target encoder is frozen
        return self.encoder(input_ids, attention_mask)
