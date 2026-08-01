"""
Phase 0 — Data pipeline
1. Parse Takeout -> raw text
2. Clean & inspect
3. Tokenize into words (regex-based, punctuation as separate tokens)
4. Build vocab with frequency cutoff -> stoi/itos
5. Train/val split (by note, not by token, to avoid leakage)
"""

import json
import random
import re
from collections import Counter
from pathlib import Path

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
KEEP_DIR = Path("../data/raw/keep")
PROCESSED_DIR = Path("../data/processed")
VOCAB_DIR = Path("../data/vocab")

NOTE_SEP = "<|note|>"
MIN_COUNT = 2          # frequency cutoff for vocab
VAL_FRACTION = 0.10
RANDOM_SEED = 42

# Regex tokenizer: keep the note separator intact, otherwise split into
# word chunks (\w+) or single punctuation/symbol chars ([^\w\s]).
TOKEN_PATTERN = re.compile(
    r"<\|note\|>|\w+|[^\w\s]"
)


# ---------------------------------------------------------------------------
# Step 1: Parse Takeout notes -> raw text
# ---------------------------------------------------------------------------
def clean_keep_dir(keep_dir: Path) -> None:
    """Delete any non-.json files that snuck into the export (images, etc.)."""
    non_json = [f for f in keep_dir.iterdir() if f.is_file() and f.suffix.lower() != ".json"]
    if non_json:
        print(f"Deleting {len(non_json)} non-json files")
        for f in non_json:
            f.unlink()
    else:
        print("No non-json files to delete")


def parse_note(path: Path, include_checklists: bool = False) -> str | None:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    title = data.get("title", "").strip()
    text = data.get("textContent", "").strip()

    # Checklist notes store content under "listContent" instead of "textContent"
    if not text and "listContent" in data:
        if not include_checklists:
            return None
        items = [item.get("text", "") for item in data["listContent"]]
        text = "\n".join(i for i in items if i.strip())

    if not text:
        return None  # skip empty notes

    return f"{title}\n{text}".strip() if title else text


def load_notes(keep_dir: Path) -> list[str]:
    notes = []
    for path in sorted(keep_dir.glob("*.json")):
        note = parse_note(path, include_checklists=False)
        if note:
            notes.append(note)
    print(f"Parsed {len(notes)} non-empty notes")
    return notes


# ---------------------------------------------------------------------------
# Step 2: Clean & inspect
# ---------------------------------------------------------------------------
def build_corpus(notes: list[str]) -> str:
    separator = f"\n{NOTE_SEP}\n"
    corpus = separator.join(notes)
    print(f"Total characters: {len(corpus):,}")
    print(f"Total words (whitespace, rough): {len(corpus.split()):,}")
    return corpus


def inspect_punctuation_fusion(word_counts: Counter) -> None:
    """Sanity check: how much of a whitespace-split vocab is just
    'word' + trailing punctuation glued together?"""
    fused = [w for w in word_counts if re.search(r'\w[.,!?;:"\']$', w)]
    print(f"{len(fused)} / {len(word_counts)} whitespace tokens end in punctuation "
          f"(these will collapse once we tokenize properly)")


# ---------------------------------------------------------------------------
# Step 3: Tokenize
# ---------------------------------------------------------------------------
def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text)


# ---------------------------------------------------------------------------
# Step 4: Build vocab with frequency cutoff
# ---------------------------------------------------------------------------
def report_frequency_cutoffs(word_counts: Counter, total_tokens: int) -> None:
    n_hapax = sum(1 for c in word_counts.values() if c == 1)
    print(f"\nUnique tokens: {len(word_counts):,}")
    print(f"Hapax legomena (count == 1): {n_hapax:,} ({n_hapax / len(word_counts):.1%} of vocab)")

    print("\nmin_count sweep:")
    for min_count in [1, 2, 3, 5, 10]:
        kept_words = sum(1 for c in word_counts.values() if c >= min_count)
        covered_tokens = sum(c for c in word_counts.values() if c >= min_count)
        unk_tokens = total_tokens - covered_tokens
        print(f"  min_count={min_count:<3} vocab={kept_words:,} | "
              f"tokens -> <unk>: {unk_tokens:,} ({unk_tokens / total_tokens:.1%})")


def build_vocab(word_counts: Counter, min_count: int) -> tuple[list[str], dict, dict]:
    vocab = ["<unk>"] + sorted(w for w, c in word_counts.items() if c >= min_count)
    stoi = {w: i for i, w in enumerate(vocab)}
    itos = {i: w for i, w in enumerate(vocab)}
    print(f"\nFinal vocab size (min_count={min_count}): {len(vocab):,}")
    return vocab, stoi, itos


def save_vocab(stoi: dict, itos: dict, vocab_dir: Path) -> None:
    vocab_dir.mkdir(parents=True, exist_ok=True)
    with open(vocab_dir / "stoi.json", "w") as f:
        json.dump(stoi, f)
    with open(vocab_dir / "itos.json", "w") as f:
        json.dump({str(k): v for k, v in itos.items()}, f)
    print(f"Saved stoi/itos to {vocab_dir}")


# ---------------------------------------------------------------------------
# Step 5: Train/val split (split by note to avoid leaking a note's
# continuation across train and val)
# ---------------------------------------------------------------------------
def split_notes(notes: list[str], val_fraction: float, seed: int) -> tuple[list[str], list[str]]:
    shuffled = notes[:]
    random.seed(seed)
    random.shuffle(shuffled)
    split_idx = int((1 - val_fraction) * len(shuffled))
    return shuffled[:split_idx], shuffled[split_idx:]


def save_split(train_notes: list[str], val_notes: list[str], processed_dir: Path) -> None:
    processed_dir.mkdir(parents=True, exist_ok=True)
    separator = f"\n{NOTE_SEP}\n"
    train_text = separator.join(train_notes)
    val_text = separator.join(val_notes)

    with open(processed_dir / "train.txt", "w", encoding="utf-8") as f:
        f.write(train_text)
    with open(processed_dir / "val.txt", "w", encoding="utf-8") as f:
        f.write(val_text)

    print(f"\nTrain notes: {len(train_notes)} ({len(tokenize(train_text)):,} tokens)")
    print(f"Val notes:   {len(val_notes)} ({len(tokenize(val_text)):,} tokens)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    # Step 1
    clean_keep_dir(KEEP_DIR)
    notes = load_notes(KEEP_DIR)
    print(notes[0][:300], "\n")  # sanity check

    # Step 2
    corpus = build_corpus(notes)

    whitespace_counts = Counter(corpus.split())
    print(f"Unique whitespace-split words: {len(whitespace_counts):,}")
    print(whitespace_counts.most_common(20))
    inspect_punctuation_fusion(whitespace_counts)

    # Step 3
    tokens = tokenize(corpus)
    print(f"\nTotal tokens after regex tokenization: {len(tokens):,}")

    # Step 4
    word_counts = Counter(tokens)
    report_frequency_cutoffs(word_counts, total_tokens=len(tokens))
    vocab, stoi, itos = build_vocab(word_counts, MIN_COUNT)
    save_vocab(stoi, itos, VOCAB_DIR)

    # Step 5
    train_notes, val_notes = split_notes(notes, VAL_FRACTION, RANDOM_SEED)
    save_split(train_notes, val_notes, PROCESSED_DIR)

    print("\nPhase 0 complete.")


if __name__ == "__main__":
    main()