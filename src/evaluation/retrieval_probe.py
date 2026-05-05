import os
import json
import argparse
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer
from scipy.stats import pearsonr, spearmanr
from tqdm import tqdm

from src.model.context_encoder import ContextEncoder


def load_encoder(checkpoint_path, base_model, device):
    encoder = ContextEncoder(model_name=base_model)

    if checkpoint_path:
        ckpt = torch.load(checkpoint_path, map_location=device)
        encoder.load_state_dict(ckpt["context_encoder"])
        print(f"loaded encoder from {checkpoint_path}")
    else:
        print("using raw pretrained distilbert weights as baseline")

    for p in encoder.parameters():
        p.requires_grad = False

    return encoder.to(device)


def embed_sentences(encoder, tokenizer, sentences, batch_size, max_length, device):
    all_embs = []

    for i in tqdm(range(0, len(sentences), batch_size), desc="embedding"):
        batch = sentences[i: i + batch_size]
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
            reps = encoder(input_ids, attn_mask)  # (B, L, D)

            if True:  # mean pool over real tokens, ignores padding
                mask = attn_mask.unsqueeze(-1).float()
                pooled = (reps * mask).sum(dim=1) / mask.sum(dim=1)
            else:
                pooled = reps[:, 0, :]  # cls token alternative

        all_embs.append(pooled.cpu())

    return torch.cat(all_embs, dim=0)  # (N, D)


def compute_cosine_sims(embs_a, embs_b):
    # normalize then dot product = cosine similarity
    a = F.normalize(embs_a, dim=-1)
    b = F.normalize(embs_b, dim=-1)
    return (a * b).sum(dim=-1)  # (N,)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint",  default=None)
    parser.add_argument("--base_model",  default="distilbert-base-uncased")
    parser.add_argument("--batch_size",  type=int,   default=64)
    parser.add_argument("--max_length",  type=int,   default=128)
    parser.add_argument("--output_dir",  default="outputs/eval_results")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    encoder = load_encoder(args.checkpoint, args.base_model, device)

    print("\nloading stsb")
    # stsb_multi_mt has cleaner splits than the glue version
    raw = load_dataset("stsb_multi_mt", "en", split="test")

    sent1  = [x["sentence1"] for x in raw]
    sent2  = [x["sentence2"] for x in raw]
    scores = [x["similarity_score"] for x in raw]  # human ratings 0-5

    embs1 = embed_sentences(encoder, tokenizer, sent1, args.batch_size, args.max_length, device)
    embs2 = embed_sentences(encoder, tokenizer, sent2, args.batch_size, args.max_length, device)

    cos_sims = compute_cosine_sims(embs1, embs2).numpy()

    pearson_r,  p_val = pearsonr(cos_sims, scores)
    spearman_r, s_val = spearmanr(cos_sims, scores)

    print(f"\nstsb results")
    print(f"  pearson r   {pearson_r:.4f}  (p={p_val:.4e})")
    print(f"  spearman r  {spearman_r:.4f}  (p={s_val:.4e})")
    print(f"\nreference points")
    print(f"  bert no finetune  ~0.50  pearson")
    print(f"  simcse bert       ~0.80  pearson")
    print(f"  text jepa target  somewhere in between is a good start")

    os.makedirs(args.output_dir, exist_ok=True)
    tag = os.path.basename(args.checkpoint).replace(".pth", "") if args.checkpoint else "baseline"
    out = {
        "pearson_r": float(pearson_r),
        "spearman_r": float(spearman_r),
        "num_pairs": len(scores),
    }
    out_path = os.path.join(args.output_dir, f"stsb_{tag}.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved to {out_path}")
