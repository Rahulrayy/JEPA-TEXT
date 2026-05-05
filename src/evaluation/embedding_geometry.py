import os
import json
import argparse
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from datasets import load_dataset
from transformers import AutoTokenizer
from tqdm import tqdm

from src.model.context_encoder import ContextEncoder


def load_encoder(checkpoint_path, base_model, device):
    encoder = ContextEncoder(model_name=base_model)

    if checkpoint_path:
        ckpt = torch.load(checkpoint_path, map_location=device)
        encoder.load_state_dict(ckpt["context_encoder"])
        print(f"loaded encoder from {checkpoint_path}")
    else:
        print("using raw distilbert weights as baseline")

    for p in encoder.parameters():
        p.requires_grad = False

    return encoder.to(device)


def collect_embeddings(encoder, tokenizer, texts, batch_size, max_length, device, max_samples=5000):
    all_embs = []
    texts = texts[:max_samples]  # cap at max_samples to keep memory reasonable

    for i in tqdm(range(0, len(texts), batch_size), desc="collecting embeddings"):
        batch = texts[i: i + batch_size]
        enc = tokenizer(
            batch,
            max_length=max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device)
        attn_mask = enc["attention_mask"].to(device)

        with torch.no_grad():
            reps = encoder(input_ids, attn_mask)
            # mean pool over real tokens
            mask = attn_mask.unsqueeze(-1).float()
            pooled = (reps * mask).sum(dim=1) / mask.sum(dim=1)

        all_embs.append(pooled.cpu())

    return torch.cat(all_embs, dim=0)  # (N, D)


def isotropy_score(embs):
    # isotropy measures how uniformly spread embeddings are in space
    # computed as the ratio of min to max eigenvalue of the covariance matrix
    # value near 1.0 = uniform (good), near 0 = collapsed into narrow cone (bad)
    embs_np = embs.numpy().astype(np.float32)
    embs_centered = embs_np - embs_np.mean(axis=0)
    _, s, _ = np.linalg.svd(embs_centered, full_matrices=False)
    return float(s.min() / s.max()), s  # also return singular values for plot


def avg_cosine_sim(embs, num_pairs=10000):
    # randomly sample pairs and compute average cosine similarity
    # ideal is near 0, high value means embeddings are collapsed/anisotropic
    n = len(embs)
    idx_a = torch.randint(0, n, (num_pairs,))
    idx_b = torch.randint(0, n, (num_pairs,))
    a = F.normalize(embs[idx_a], dim=-1)
    b = F.normalize(embs[idx_b], dim=-1)
    return (a * b).sum(dim=-1).mean().item()


def plot_singular_values(sv, output_dir, tag):
    # singular value decay shows how many dimensions carry real information
    # sharp drop = low effective rank = anisotropic representation space
    plt.figure(figsize=(8, 4))
    plt.plot(sv[:64])  # plot top 64 singular values
    plt.xlabel("singular value rank")
    plt.ylabel("magnitude")
    plt.title(f"singular value spectrum  ({tag})")
    plt.tight_layout()
    path = os.path.join(output_dir, f"sv_spectrum_{tag}.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"saved sv plot to {path}")


def plot_cosine_histogram(embs, output_dir, tag, num_pairs=5000):
    n = len(embs)
    idx_a = torch.randint(0, n, (num_pairs,))
    idx_b = torch.randint(0, n, (num_pairs,))
    a = F.normalize(embs[idx_a], dim=-1)
    b = F.normalize(embs[idx_b], dim=-1)
    sims = (a * b).sum(dim=-1).numpy()

    plt.figure(figsize=(8, 4))
    plt.hist(sims, bins=50, color="steelblue", edgecolor="white")
    plt.xlabel("cosine similarity")
    plt.ylabel("count")
    plt.title(f"pairwise cosine similarity distribution  ({tag})")
    plt.tight_layout()
    path = os.path.join(output_dir, f"cosine_hist_{tag}.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"saved cosine histogram to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint",   default=None)
    parser.add_argument("--base_model",   default="distilbert-base-uncased")
    parser.add_argument("--batch_size",   type=int, default=64)
    parser.add_argument("--max_length",   type=int, default=128)
    parser.add_argument("--max_samples",  type=int, default=5000)
    parser.add_argument("--output_dir",   default="outputs/geometry")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    encoder = load_encoder(args.checkpoint, args.base_model, device)

    print("\nloading wikitext validation split for geometry analysis")
    raw = load_dataset("wikitext", "wikitext-103-raw-v1", split="validation")
    texts = [
        x["text"].strip()
        for x in raw
        if len(x["text"].strip()) > 50 and not x["text"].startswith(" =")
    ]
    print(f"using {min(len(texts), args.max_samples)} sentences")

    embs = collect_embeddings(
        encoder, tokenizer, texts,
        args.batch_size, args.max_length, device, args.max_samples
    )

    iso, sv = isotropy_score(embs)
    avg_cos  = avg_cosine_sim(embs)

    # effective rank = how many singular values carry most of the variance
    sv_normalized = sv / sv.sum()
    cumulative = np.cumsum(sv_normalized)
    effective_rank = int(np.searchsorted(cumulative, 0.90)) + 1  # dims to explain 90% variance

    print(f"\ngeometry results")
    print(f"  isotropy score      {iso:.6f}   (1.0 = perfectly isotropic)")
    print(f"  avg cosine sim      {avg_cos:.4f}     (0.0 = ideal, >0.5 = collapsed)")
    print(f"  effective rank      {effective_rank} dims explain 90 percent of variance")
    print(f"  embedding dim       {embs.shape[1]}")

    os.makedirs(args.output_dir, exist_ok=True)
    tag = os.path.basename(args.checkpoint).replace(".pth", "") if args.checkpoint else "baseline"

    plot_singular_values(sv, args.output_dir, tag)
    plot_cosine_histogram(embs, args.output_dir, tag)

    out = {
        "isotropy_score": iso,
        "avg_cosine_similarity": avg_cos,
        "effective_rank_90pct": effective_rank,
        "embedding_dim": embs.shape[1],
        "num_samples": len(embs),
    }
    out_path = os.path.join(args.output_dir, f"geometry_{tag}.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"saved metrics to {out_path}")
