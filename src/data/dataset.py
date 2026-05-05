import torch
from torch.utils.data import Dataset
from datasets import load_dataset

class WikiTextDataset(Dataset):
    def __init__(self, split="train", max_length=256, model_name="distilbert-base-uncased"):
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.max_length = max_length

        raw = load_dataset("wikitext", "wikitext-103-raw-v1", split=split)

        # filter out empty lines and section headers
        self.texts = [
            x["text"].strip()
            for x in raw
            if len(x["text"].strip()) > 50 and not x["text"].startswith(" =")
        ]
        print(f"loaded {len(self.texts)} sequences from wikitext-103 {split}")

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        # squeeze out the batch dim that tokenizer adds
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
        }


def get_dataloader(split="train", batch_size=32, max_length=256, num_workers=2):
    dataset = WikiTextDataset(split=split, max_length=max_length)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        pin_memory=True,  # speeds up cpu to gpu transfer
    )
    return loader
