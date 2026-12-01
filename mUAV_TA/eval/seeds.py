"""Disjoint seed ranges for the TAES study.

Training must never touch validation or test seeds; checkpoint/model selection uses
validation only; every reported table uses test seeds.
"""
TRAIN_SEED_BASE = 100_000          # training episode i uses seed TRAIN_SEED_BASE + i
VAL_SEEDS = list(range(5_000, 5_200))
TEST_SEEDS = list(range(0, 200))


def seeds_for(split: str, n: int | None = None) -> list[int]:
    split = split.lower()
    if split == "test":
        s = TEST_SEEDS
    elif split in ("val", "validation"):
        s = VAL_SEEDS
    else:
        raise ValueError(f"unknown split {split!r} (use 'test' or 'val')")
    return s if n is None else s[:n]


def train_seed(i: int) -> int:
    return TRAIN_SEED_BASE + int(i)
