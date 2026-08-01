"""
Phase 1 — Bigram model (word-level)

Counting-based baseline: given the current word, what's the empirical
distribution over the next word? No learning, just frequency counts.

Uses a sparse dict-of-Counters instead of a dense vocab_size x vocab_size
matrix, since word-level bigrams are extremely sparse (most word pairs
never co-occur — unlike char-level, where a dense matrix is fine).
"""

import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent / "data"))
from encode import load_vocab, decode  # noqa: E402

PROCESSED_DIR = Path("../data/processed")
VOCAB_DIR = Path("../data/vocab")
SMOOTHING = 1.0  # add-one (Laplace) smoothing to avoid log(0) on unseen pairs
N_SAMPLES = 5
SAMPLE_LENGTH = 40
SEED = 42


# ---------------------------------------------------------------------------
# Build bigram counts
# ---------------------------------------------------------------------------
def build_bigram_counts(ids: np.ndarray) -> dict[int, Counter]:
    """counts[a][b] = how many times word b followed word a."""
    counts: dict[int, Counter] = defaultdict(Counter)
    for a, b in zip(ids[:-1], ids[1:]):
        counts[int(a)][int(b)] += 1
    return counts


def report_sparsity(counts: dict[int, Counter], vocab_size: int) -> None:
    n_contexts = len(counts)
    n_pairs = sum(len(c) for c in counts.values())
    max_possible = vocab_size * vocab_size
    print(f"Contexts seen (unique 'a' words): {n_contexts:,} / {vocab_size:,}")
    print(f"Unique (a, b) pairs seen: {n_pairs:,} / {max_possible:,} possible "
          f"({n_pairs / max_possible:.4%})")


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------
def sample(counts: dict[int, Counter], vocab_size: int, stoi: dict, itos: dict,
           length: int, rng: random.Random) -> list[int]:
    note_id = stoi["<|note|>"]
    current = note_id  # start each sample right after a note boundary
    out = []
    for _ in range(length):
        row = counts.get(current)
        if not row:
            # never seen this word as a context — back off to uniform random
            next_id = rng.randrange(vocab_size)
        else:
            words, weights = zip(*row.items())
            next_id = rng.choices(words, weights=weights, k=1)[0]
        out.append(next_id)
        if next_id == note_id:
            break
        current = next_id
    return out


# ---------------------------------------------------------------------------
# Loss (negative log-likelihood on val set, with add-one smoothing)
# ---------------------------------------------------------------------------
def val_loss(counts: dict[int, Counter], val_ids: np.ndarray, vocab_size: int,
             smoothing: float) -> float:
    total_log_prob = 0.0
    n = len(val_ids) - 1
    for a, b in zip(val_ids[:-1], val_ids[1:]):
        a, b = int(a), int(b)
        row = counts.get(a, Counter())
        row_total = sum(row.values())
        # add-one smoothing: every possible next word gets +smoothing count
        prob = (row.get(b, 0) + smoothing) / (row_total + smoothing * vocab_size)
        total_log_prob += math.log(prob)
    nll = -total_log_prob / n
    return nll


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    rng = random.Random(SEED)

    stoi, itos = load_vocab(VOCAB_DIR)
    vocab_size = len(stoi)
    print(f"Vocab size: {vocab_size:,}")

    train_ids = np.load(PROCESSED_DIR / "train_ids.npy")
    val_ids = np.load(PROCESSED_DIR / "val_ids.npy")
    print(f"Train tokens: {len(train_ids):,} | Val tokens: {len(val_ids):,}")

    print("\nBuilding bigram counts from train set...")
    counts = build_bigram_counts(train_ids)
    report_sparsity(counts, vocab_size)

    print(f"\nValidation loss (NLL, add-one smoothing={SMOOTHING}):")
    loss = val_loss(counts, val_ids, vocab_size, SMOOTHING)
    print(f"  {loss:.4f} nats/token  ({loss / math.log(2):.4f} bits/token)")
    print(f"  (uniform-random baseline would be {math.log(vocab_size):.4f} nats/token)")

    print(f"\n{N_SAMPLES} samples:")
    for i in range(N_SAMPLES):
        ids = sample(counts, vocab_size, stoi, itos, SAMPLE_LENGTH, rng)
        text = decode(ids, itos)
        print(f"  [{i}] {text}")

    print("\nPhase 1 complete.")


if __name__ == "__main__":
    main()