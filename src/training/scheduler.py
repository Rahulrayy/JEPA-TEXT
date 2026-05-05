import math

def get_lr(step, base_lr, warmup_steps, total_steps, min_lr=1e-6):
    if step < warmup_steps:
        # linear warmup from 0 to base_lr
        return base_lr * step / max(1, warmup_steps)

    # cosine decay from base_lr to min_lr after warmup
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (base_lr - min_lr) * cosine


def set_lr(optimizer, lr):
    for group in optimizer.param_groups:
        group["lr"] = lr
