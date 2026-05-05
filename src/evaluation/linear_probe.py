import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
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
        print("no checkpoint given, using raw pretrained distilbert weights")

    # freeze everything - linear probe only trains the head
    for p in encoder.parameters():
        p.requires_grad = False

    return encoder.to(device)


def encode_dataset(encoder, tokenizer, texts, labels, batch_size, max_length, device):
    all_embs, all_labels = [], []

    for i in tqdm(range(0, len(texts), batch_size), desc="encoding"):
        batch_texts = texts[i: i + batch_size]
        batch_labels = labels[i: i + batch_size]

        enc = tokenizer(
            batch_texts,
            max_length=max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        input_ids = enc["input_ids"].to(device)
        attn_mask = enc["attention_mask"].to(device)

        with torch.no_grad():
            reps = encoder(input_ids, attn_mask)  # (B, L, D)
            # cls token is position 0, standard pooling for classification
            cls_emb = reps[:, 0, :]

        all_embs.append(cls_emb.cpu())
        all_labels.extend(batch_labels)

    embs = torch.cat(all_embs, dim=0)
    labels_tensor = torch.tensor(all_labels, dtype=torch.long)
    return embs, labels_tensor


def train_linear_head(train_embs, train_labels, num_classes, epochs, lr, device):
    head = nn.Linear(train_embs.shape[1], num_classes).to(device)
    optimizer = torch.optim.Adam(head.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    dataset = torch.utils.data.TensorDataset(train_embs, train_labels)
    loader = DataLoader(dataset, batch_size=64, shuffle=True)

    head.train()
    for epoch in range(epochs):
        total_loss = 0
        for emb_batch, label_batch in loader:
            emb_batch = emb_batch.to(device)
            label_batch = label_batch.to(device)
            logits = head(emb_batch)
            loss = loss_fn(logits, label_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg = total_loss / len(loader)
        print(f"  epoch {epoch+1}/{epochs}  loss {avg:.4f}")

    return head


def evaluate_head(head, eval_embs, eval_labels, device):
    head.eval()
    dataset = torch.utils.data.TensorDataset(eval_embs, eval_labels)
    loader = DataLoader(dataset, batch_size=128)
    correct, total = 0, 0

    with torch.no_grad():
        for emb_batch, label_batch in loader:
            emb_batch = emb_batch.to(device)
            logits = head(emb_batch)
            preds = logits.argmax(dim=-1).cpu()
            correct += (preds == label_batch).sum().item()
            total += len(label_batch)

    return correct / total


def run_sst2(encoder, tokenizer, args, device):
    print("\nrunning sst2 linear probe")
    raw = load_dataset("glue", "sst2")

    # filter out the unlabeled test split
    train_data = [(x["sentence"], x["label"]) for x in raw["train"] if x["label"] != -1]
    val_data   = [(x["sentence"], x["label"]) for x in raw["validation"] if x["label"] != -1]

    train_texts, train_labels = zip(*train_data)
    val_texts, val_labels = zip(*val_data)

    train_embs, train_labels_t = encode_dataset(encoder, tokenizer, list(train_texts), list(train_labels), args.batch_size, args.max_length, device)
    val_embs, val_labels_t     = encode_dataset(encoder, tokenizer, list(val_texts),   list(val_labels),   args.batch_size, args.max_length, device)

    head = train_linear_head(train_embs, train_labels_t, num_classes=2, epochs=args.epochs, lr=args.lr, device=device)
    acc = evaluate_head(head, val_embs, val_labels_t, device)
    print(f"sst2 validation accuracy  {acc*100:.2f}%")
    return acc


def run_mnli(encoder, tokenizer, args, device):
    print("\nrunning mnli linear probe (matched validation)")
    raw = load_dataset("glue", "mnli")

    # mnli has premise + hypothesis, concatenate with sep token
    def make_pairs(split):
        texts, labels = [], []
        for x in split:
            if x["label"] == -1:
                continue
            texts.append(x["premise"] + " [SEP] " + x["hypothesis"])
            labels.append(x["label"])
        return texts, labels

    train_texts, train_labels = make_pairs(raw["train"])
    val_texts,   val_labels   = make_pairs(raw["validation_matched"])

    train_embs, train_labels_t = encode_dataset(encoder, tokenizer, train_texts, train_labels, args.batch_size, args.max_length, device)
    val_embs,   val_labels_t   = encode_dataset(encoder, tokenizer, val_texts,   val_labels,   args.batch_size, args.max_length, device)

    head = train_linear_head(train_embs, train_labels_t, num_classes=3, epochs=args.epochs, lr=args.lr, device=device)
    acc = evaluate_head(head, val_embs, val_labels_t, device)
    print(f"mnli matched validation accuracy  {acc*100:.2f}%")
    return acc


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint",   default=None,                       help="path to saved .pth checkpoint")
    parser.add_argument("--base_model",   default="distilbert-base-uncased")
    parser.add_argument("--task",         default="sst2",                     choices=["sst2", "mnli", "both"])
    parser.add_argument("--batch_size",   type=int,   default=64)
    parser.add_argument("--max_length",   type=int,   default=128)
    parser.add_argument("--epochs",       type=int,   default=10)
    parser.add_argument("--lr",           type=float, default=1e-3)
    parser.add_argument("--output_dir",   default="outputs/eval_results")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    encoder = load_encoder(args.checkpoint, args.base_model, device)

    os.makedirs(args.output_dir, exist_ok=True)
    results = {}

    if args.task in ("sst2", "both"):
        results["sst2"] = run_sst2(encoder, tokenizer, args, device)

    if args.task in ("mnli", "both"):
        results["mnli"] = run_mnli(encoder, tokenizer, args, device)

    print("\nfinal results")
    for k, v in results.items():
        print(f"  {k}  {v*100:.2f}%")

    # save results to disk
    import json
    tag = os.path.basename(args.checkpoint).replace(".pth", "") if args.checkpoint else "baseline"
    out_path = os.path.join(args.output_dir, f"linear_probe_{tag}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"saved to {out_path}")
