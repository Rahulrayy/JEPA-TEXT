from transformers import AutoTokenizer

def load_tokenizer(model_name="distilbert-base-uncased"):
    tok = AutoTokenizer.from_pretrained(model_name)
    return tok

def tokenize_batch(tokenizer, texts, max_length=256):
    # pad and truncate to fixed length so batches stack cleanly
    out = tokenizer(
        texts,
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    return out["input_ids"], out["attention_mask"]
