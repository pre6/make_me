"""
Encoding utilities — shared by every phase from here on (bigram, MLP,
Transformer). Converts tokenized text into integer id arrays using the
saved stoi mapping, with out-of-vocab words falling back to <unk>.
"""

import json
import re
from pathlib import Path

import numpy as np

TOKEN_PATTERN = re.compile(r"<\|note\|>|\w+|[^\w\s]")
UNK = "<unk>"


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text)


def load_vocab(vocab_dir: Path) -> tuple[dict, dict]:
    with open(vocab_dir / "stoi.json") as f:
        stoi = json.load(f)
    with open(vocab_dir / "itos.json") as f:
        itos = {int(k): v for k, v in json.load(f).items()}
    return stoi, itos


def encode(text: str, stoi: dict) -> np.ndarray:
    tokens = tokenize(text)
    unk_id = stoi[UNK]
    ids = [stoi.get(tok, unk_id) for tok in tokens]
    n_unk = sum(1 for i in ids if i == unk_id)
    if n_unk:
        print(f"  {n_unk:,}/{len(ids):,} tokens ({n_unk / len(ids):.1%}) mapped to <unk>")
    return np.array(ids, dtype=np.int32)


def decode(ids, itos: dict) -> str:
    # Join with spaces; good enough for eyeballing samples. Punctuation
    # will look slightly off (spaced before commas etc.) since we didn't
    # keep whitespace info during tokenization — that's expected/fine.
    return " ".join(itos[i] for i in ids)


def main():
    processed_dir = Path("../data/processed")
    vocab_dir = Path("../data/vocab")

    stoi, itos = load_vocab(vocab_dir)
    print(f"Loaded vocab: {len(stoi):,} tokens")

    for split in ["train", "val"]:
        text = (processed_dir / f"{split}.txt").read_text(encoding="utf-8")
        print(f"\nEncoding {split}...")
        ids = encode(text, stoi)
        np.save(processed_dir / f"{split}_ids.npy", ids)
        print(f"  Saved {split}_ids.npy — shape {ids.shape}")

    print("\nEncoding complete.")


if __name__ == "__main__":
    main()