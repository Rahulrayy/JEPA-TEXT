import os
import yaml
import torch
import argparse

from src.data.dataset import get_dataloader
from src.data.masking import apply_masks
from src.data.tokenizer import load_tokenizer
from src.model.text_jepa import TextJEPA
from src.training.loss import jepa_loss
from src.training.ema import get_ema_decay
from src.training.scheduler import get_lr, set_lr


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def train(cfg, args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"training on {device}")

    tokenizer = load_tokenizer(cfg["model"]["base_model"])
    loader = get_dataloader(
        split="train",
        batch_size=cfg["training"]["batch_size"],
        max_length=cfg["data"]["max_length"],
        num_workers=cfg["data"].get("num_workers", 0),
    )

    model = TextJEPA(cfg).to(device)

    trainable = list(model.context_encoder.parameters()) + list(model.predictor.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=cfg["training"]["learning_rate"], weight_decay=0.01)

    total_steps  = cfg["training"]["max_steps"]
    warmup       = cfg["training"]["warmup_steps"]
    accum_steps  = cfg["training"].get("accum_steps", 1)  # how many micro batches before one optimizer step
    log_every    = args.log_every
    save_every   = cfg["training"].get("save_every", 5000)
    loss_mode    = cfg["training"].get("loss_mode", "cosine")

    step         = 0   # optimizer steps
    micro_step   = 0   # forward passes
    running_loss = 0.0

    os.makedirs(args.output_dir, exist_ok=True)
    model.train()
    optimizer.zero_grad()

    while step < total_steps:
        for batch in loader:
            if step >= total_steps:
                break

            input_ids = batch["input_ids"].to(device)
            attn_mask = batch["attention_mask"].to(device)

            masked_ids, mask_positions = apply_masks(
                input_ids, attn_mask, tokenizer,
                num_spans=cfg["masking"]["num_spans"],
                span_mean=cfg["masking"]["span_length_mean"],
                span_std=cfg["masking"]["span_length_std"],
            )
            masked_ids     = masked_ids.to(device)
            mask_positions = mask_positions.to(device)

            pred, target = model(input_ids, masked_ids, attn_mask, mask_positions)

            # scale loss down so gradients average correctly over accumulation steps
            loss = jepa_loss(pred, target, mode=loss_mode) / accum_steps
            loss.backward()

            running_loss += loss.item() * accum_steps  # track unscaled loss for logging
            micro_step   += 1

            # only update weights after accumulating enough micro batches
            if micro_step % accum_steps != 0:
                continue

            torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)

            lr = get_lr(step, cfg["training"]["learning_rate"], warmup, total_steps)
            set_lr(optimizer, lr)
            optimizer.step()
            optimizer.zero_grad()

            # ema update happens once per optimizer step, not per micro batch
            decay = get_ema_decay(
                step,
                cfg["ema"]["decay_start"],
                cfg["ema"]["decay_end"],
                cfg["ema"]["decay_steps"],
            )
            model.target_encoder.update(model.context_encoder, decay=decay)

            step += 1

            if step % log_every == 0:
                avg = running_loss / (log_every * accum_steps)
                print(f"step {step}/{total_steps}  loss {avg:.4f}  lr {lr:.2e}  ema_decay {decay:.5f}")
                running_loss = 0.0

            if step % save_every == 0:
                ckpt = {
                    "step": step,
                    "context_encoder": model.context_encoder.state_dict(),
                    "predictor": model.predictor.state_dict(),
                    "optimizer": optimizer.state_dict(),
                }
                path = os.path.join(args.output_dir, f"step_{step}.pth")
                torch.save(ckpt, path)
                print(f"saved checkpoint to {path}")

    print("training complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",     required=True)
    parser.add_argument("--output_dir", default="checkpoints/run_001")
    parser.add_argument("--log_every",  type=int, default=100)
    parser.add_argument("--max_steps",  type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.max_steps:
        cfg["training"]["max_steps"] = args.max_steps

    train(cfg, args)