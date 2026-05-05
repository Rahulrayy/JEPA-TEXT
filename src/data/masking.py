import torch
import numpy as np

def sample_span_masks(seq_len, num_spans=4, span_mean=5, span_std=2, mask_ratio=0.4):
    # keep trying until we hit roughly the target mask ratio
    max_mask = int(seq_len * mask_ratio)
    masked = set()

    for _ in range(num_spans):
        if len(masked) >= max_mask:
            break

        # sample span length from a truncated normal
        length = int(np.clip(np.random.normal(span_mean, span_std), 1, 15))

        # pick a random start that fits inside the sequence
        start = np.random.randint(1, max(2, seq_len - length))
        span = range(start, min(start + length, seq_len - 1))
        masked.update(span)

    return sorted(masked)


def apply_masks(input_ids, attention_mask, tokenizer, num_spans=4, span_mean=5, span_std=2):
    # input_ids shape is (batch, seq_len)
    B, L = input_ids.shape

    masked_ids = input_ids.clone()
    mask_positions = []  # list of tensors, one per sample

    for i in range(B):
        # only mask over real tokens, not padding
        real_len = attention_mask[i].sum().item()
        positions = sample_span_masks(int(real_len), num_spans, span_mean, span_std)

        # replace selected positions with [MASK] token id
        for p in positions:
            masked_ids[i, p] = tokenizer.mask_token_id

        # store as a boolean tensor for loss computation later
        pos_tensor = torch.zeros(L, dtype=torch.bool)
        pos_tensor[positions] = True
        mask_positions.append(pos_tensor)

    mask_positions = torch.stack(mask_positions)  # (B, L) bool
    return masked_ids, mask_positions
