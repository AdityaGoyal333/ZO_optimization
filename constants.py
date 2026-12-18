"""Knobs that are part of the experiment protocol, not of a single run.

Change them here so every job flushes and evaluates on the same schedule.
"""

# Rewrite metrics.pkl and checkpoint.pt after this many minibatch updates.
# A killed job keeps the last flush instead of an empty output directory.
FLUSH_EVERY = 100

# Score the fixed test pool after this many weight updates.
# These forwards are not counted as probe forwards.
EVAL_EVERY = 100

# Score the whole fixed training pool after this many weight updates.
# More often than the test pool. Also not counted as probe forwards.
TRAIN_POOL_EVAL_EVERY = 50

# Hugging Face Trainer's default generator seed. The DataLoader reshuffles
# the fixed training pool every epoch with this seed. It is not the seed
# that chooses which examples are in the pool.
DATALOADER_SEED = 42

# FZOO draws each step's perturbation seed from this range.
PERTURBATION_SEED_MODULUS = 1_000_000_000

# Truncate prompts longer than this many tokens. A batch is still padded
# only to its own longest sequence, not out to this length.
MAX_SEQUENCE_LENGTH = 256

# RoBERTa and BERT cannot take a longer sequence than this.
MODEL_MAX_SEQUENCE_LENGTH = 512

# The written step cannot be longer than this fraction of the current weights.
# step_l2 / weight_l2 after clipping stays at or below this value.
MAX_STEP_TO_WEIGHT_L2 = 0.00015
