def get_ema_decay(step, decay_start=0.996, decay_end=1.0, total_steps=100000):
    # linearly increase ema decay over training
    # higher decay late in training = target encoder changes more slowly = more stable targets
    progress = min(step / total_steps, 1.0)
    return decay_start + (decay_end - decay_start) * progress
