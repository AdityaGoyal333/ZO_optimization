"""Fixed train and test pools, and the loaders that batch them.

The pools are sampled once. The training loader may reshuffle that same
pool every epoch. It does not draw new examples.

Also loads the Hugging Face dataset, tokenizer, and model. Those imports
are inside the functions so the math code can be imported without them.
"""

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import constants


class ExampleDataset(Dataset):
    """The fixed pool of text examples. Order is shuffled only by the loader.

    Each row is a dict with text_a, label, and text_b for sentence pairs.
    """

    def __init__(self, rows: list[dict]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        return self.rows[index]


def load_hf_splits(spec: dict):
    """Download the dataset and return (train split, eval split) from spec."""
    from datasets import load_dataset

    # GLUE tasks need a config name; SNLI and TREC do not.
    if spec["config"] is None:
        dataset = load_dataset(spec["path"])
    else:
        dataset = load_dataset(spec["path"], spec["config"])
    return dataset[spec["train_split"]], dataset[spec["test_split"]]


def load_hf_tokenizer(hf_model_name: str):
    """Tokenizer that matches the model checkpoint."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(hf_model_name)


def load_hf_model(hf_model_name: str, tokenizer, label_words: list[str]):
    """Load the bidirectional encoder and its pretrained masked-word head.

    There is no classification head. The loss later keeps only the logits of
    the label words, so those words are stored on the model as token ids.
    Each word must be one token, matching the MeZO RoBERTa setup.
    """
    from transformers import AutoModelForMaskedLM

    model = AutoModelForMaskedLM.from_pretrained(
        hf_model_name,
        dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.pad_token_id
    model.label_word_ids = torch.tensor(
        [_one_token_id(tokenizer, word) for word in label_words],
        dtype=torch.long,
    )
    return model


def _one_token_id(tokenizer, word: str) -> int:
    """Id of ' word'. The leading space is how RoBERTa stores a whole word."""
    pieces = tokenizer.tokenize(" " + word)
    if len(pieces) != 1:
        raise ValueError(f"label word {word!r} tokenizes to {pieces}, not one token")
    return int(tokenizer.convert_tokens_to_ids(pieces[0]))


def prompt_text(row: dict, spec: dict, mask_token: str) -> str:
    """MeZO prompt. The mask token is the only position the loss reads."""
    text_a = row["text_a"]
    text_b = row.get("text_b") or ""
    kind = spec["prompt"]
    if kind == "it_was":
        return f"{text_a} It was {mask_token}."
    if kind == "this_is":
        return f"{text_a} This is {mask_token}."
    if kind == "nli":
        premise = text_a[:-1] if text_a else text_a
        return f"{premise}?{mask_token}, {_lower_first(text_b)}"
    if kind == "pair":
        return f"{text_a}{mask_token}, {_lower_first(text_b)}"
    if kind == "trec":
        return f"{mask_token}: {text_a}"
    raise ValueError(f"unknown prompt {kind}")


def _lower_first(text: str) -> str:
    if not text:
        return text
    return text[0].lower() + text[1:]


def sample_training_rows(dataset, spec: dict, k: int, rng: np.random.Generator) -> list[dict]:
    """k examples per class, or every example in a class that has fewer than k.

    Indices are sorted so the pool itself does not depend on the order
    the random draw happens to emit. The DataLoader shuffles later.
    """
    # Group row indices by class. Label -1 means unlabeled; skip it.
    labels = _labeled_column(dataset, spec["label"])
    by_class: dict[int, list[int]] = {}
    for index, label in enumerate(labels.tolist()):
        label = int(label)
        if label < 0:
            continue
        by_class.setdefault(label, []).append(index)

    if not by_class:
        raise RuntimeError("Training split has no labeled examples.")

    # Draw k from each class in sorted class order, so one seed always
    # gives the same pool.
    chosen = []
    for label in sorted(by_class):
        pool = np.asarray(by_class[label])
        take = min(k, int(pool.shape[0]))
        if take < k:
            print(
                f"class {label} has {pool.shape[0]} training examples, "
                f"fewer than k={k}; using all {take}"
            )
        picked = rng.choice(pool, size=take, replace=False)
        chosen.extend(int(i) for i in picked)
        print(f"train class {label}: {take} examples")

    chosen.sort()
    return _materialize(dataset, chosen, spec)


def sample_test_rows(dataset, spec: dict, test_size: int, rng: np.random.Generator) -> list[dict]:
    """A fixed random subset of the labeled eval split. Not stratified."""
    # Only labeled rows can be scored.
    labels = _labeled_column(dataset, spec["label"])
    pool = np.asarray([index for index, label in enumerate(labels.tolist()) if int(label) >= 0])
    if pool.size == 0:
        raise RuntimeError(f"Split {spec['test_split']} has no labeled examples.")

    # A request larger than the split falls back to the whole split.
    take = min(test_size, int(pool.size))
    if take < test_size:
        print(
            f"requested test size {test_size} but split {spec['test_split']} "
            f"has {pool.size} labeled examples; using all {take}"
        )
    picked = rng.choice(pool, size=take, replace=False)
    picked.sort()
    print(f"test examples: {take} from split {spec['test_split']}")
    return _materialize(dataset, picked, spec)


def make_collate(tokenizer, spec: dict, max_length: int):
    """Tokenize the mask prompt. Class ids are not model inputs.

    padding=True pads each batch to its own longest row. max_length only
    cuts a prompt that is longer than that.
    """

    def collate(rows: list[dict]) -> dict:
        texts = [prompt_text(row, spec, tokenizer.mask_token) for row in rows]
        encoded = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        mask_hits = encoded["input_ids"] == tokenizer.mask_token_id
        mask_pos = mask_hits.int().argmax(dim=1)
        if not torch.all(mask_hits.gather(1, mask_pos.unsqueeze(1))):
            raise RuntimeError("a prompt lost its mask token during truncation")
        encoded["mask_pos"] = mask_pos
        encoded["labels"] = torch.tensor([row["label"] for row in rows], dtype=torch.long)
        return encoded

    return collate


def make_loader(
    rows: list[dict], tokenizer, spec: dict, batch_size: int, shuffle: bool, max_length: int,
) -> DataLoader:
    """Batch a fixed pool. Shuffling uses DATALOADER_SEED, not the run seed.

    drop_last is False, so a batch size larger than the pool gives one
    batch of the whole pool.
    """
    # A seeded generator makes the per-epoch order reproducible.
    generator = None
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(constants.DATALOADER_SEED)
    return DataLoader(
        ExampleDataset(rows),
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
        generator=generator,
        collate_fn=make_collate(tokenizer, spec, max_length),
    )


def _labeled_column(dataset, label_column: str) -> np.ndarray:
    """All labels in a split as a NumPy array."""
    return np.asarray(dataset[label_column])


def _materialize(dataset, indices, spec: dict) -> list[dict]:
    """Copy the chosen rows into plain dicts with the field names spec maps."""
    rows = []
    for index in indices:
        example = dataset[int(index)]
        row = {
            "text_a": example[spec["text_a"]],
            "label": int(example[spec["label"]]),
        }
        if spec["text_b"] is not None:
            row["text_b"] = example[spec["text_b"]]
        rows.append(row)
    return rows
