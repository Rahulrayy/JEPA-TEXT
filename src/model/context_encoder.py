import torch
import torch.nn as nn
from transformers import AutoModel

class ContextEncoder(nn.Module):
    def __init__(self, model_name="distilbert-base-uncased", freeze_embeddings=False):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.hidden_dim = self.encoder.config.hidden_size  # 768 for distilbert

        if freeze_embeddings:
            # optionally freeze token embeddings to save memory
            for p in self.encoder.embeddings.parameters():
                p.requires_grad = False

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        # last_hidden_state is (B, L, D) - one vector per token
        return out.last_hidden_state
