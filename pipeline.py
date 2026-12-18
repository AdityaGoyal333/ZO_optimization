"""Run the resolved low-rank zeroth-order loop.

Data pools live in data.py. Directions, including the SVD, live in
directions.py. The model forwards live in forward.py. This file only
wires those pieces together and writes the metrics.

Outputs, rewritten every FLUSH_EVERY updates. The file name contains the
run settings, so two jobs that share --output-dir do not overwrite each other:
    <model>_<dataset>_rank<r>_bs<b>_lr<lr>_k<k>_eps<eps>_seed<s>_test<n>_seq<n>_fwd<f>_metrics.pkl
    <model>_<dataset>_rank<r>_bs<b>_lr<lr>_k<k>_eps<eps>_seed<s>_test<n>_seq<n>_fwd<f>_checkpoint.pt
"""

import os
import pickle
from pathlib import Path

import numpy as np
import torch

import constants
from data import (
    load_hf_model,
    load_hf_splits,
    load_hf_tokenizer,
    make_loader,
    sample_test_rows,
    sample_training_rows,
)
from directions import collect_matrices
from forward import evaluate, move_batch, zo_step


def run_pipeline(
    hf_model_name: str,
    friendly_model: str,
    dataset_spec: dict,
    friendly_dataset: str,
    perturbation_rank: int,
    batch_size: int,
    learning_rate: float,
    k: int,
    epsilon: float,
    seed: int,
    test_size: int,
    forward_passes: int,
    sequence_length: int,
    output_dir: str,
):
    """Train on one fixed few-shot pool until the probe-forward budget is spent.

    The budget counts the two probes per direction. The logging forward and
    the pool evals are not part of it, so two datasets with the same budget
    and the same rank take the same number of updates.
    """
    _validate_run_args(
        perturbation_rank, batch_size, learning_rate, k, epsilon, test_size,
        forward_passes, sequence_length,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    print(f"model: {friendly_model} -> {hf_model_name}")
    print(
        f"dataset: {friendly_dataset} -> {dataset_spec['path']}"
        + (f"/{dataset_spec['config']}" if dataset_spec["config"] else "")
    )

    # Separate streams so drawing perturbation seeds cannot change the pools.
    data_rng = np.random.default_rng(seed)
    perturb_rng = np.random.default_rng(seed)

    # --- Fixed pools: sampled once, reused for the whole run. ---
    train_split, test_split = load_hf_splits(dataset_spec)
    train_rows = sample_training_rows(train_split, dataset_spec, k, data_rng)
    test_rows = sample_test_rows(test_split, dataset_spec, test_size, data_rng)
    print(f"fixed training pool: {len(train_rows)} examples")
    print(f"fixed test pool: {len(test_rows)} examples")
    if batch_size > len(train_rows):
        print(
            f"requested batch size {batch_size} is larger than the training pool "
            f"{len(train_rows)}; each step uses {len(train_rows)} examples"
        )

    # --- Model ---
    tokenizer = load_hf_tokenizer(hf_model_name)
    model = load_hf_model(hf_model_name, tokenizer, dataset_spec["label_words"])
    model.to(device)
    # Dropout would make the plus and minus probes two different functions.
    model.eval()

    # --- Which matrices move, and d ---
    layers, parameter_count, excluded = collect_matrices(model, perturbation_rank)
    # No backward pass is ever run, so autograd bookkeeping is turned off.
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    vectors = [layer for layer in layers if layer.param.ndim == 1]
    thin_matrices = [
        layer.name
        for layer in layers
        if layer.param.ndim == 2 and layer.rank_cap < perturbation_rank
    ]
    print(f"d (participating entries): {parameter_count}")
    print(f"participating parameters: {len(layers)}")
    print(f"participating vectors, rank 1, direction 0 only: {len(vectors)}")
    print(f"excluded parameters: {len(excluded)}")
    if thin_matrices:
        print(
            "matrices thinner than the requested rank, "
            f"capped at their smaller side: {thin_matrices}"
        )

    # Every kept SVD column is one direction, probed twice. The widest
    # parameter sets the count, and it does not change between updates.
    probes_per_update = 2 * max(layer.rank_cap for layer in layers)
    if forward_passes < probes_per_update:
        raise ValueError(
            f"forward budget {forward_passes} is smaller than one update "
            f"({probes_per_update} probe forwards)"
        )
    print(f"probe forwards per update: {probes_per_update}")
    print(
        f"forward budget: {forward_passes} "
        f"({forward_passes // probes_per_update} updates)"
    )

    print(f"sequence length: {sequence_length}")
    train_loader = make_loader(
        train_rows, tokenizer, dataset_spec, batch_size, shuffle=True, max_length=sequence_length,
    )
    test_loader = make_loader(
        test_rows, tokenizer, dataset_spec, batch_size, shuffle=False, max_length=sequence_length,
    )

    # --- Metrics: the run config, then one record per update and per eval ---
    output_path = Path(output_dir)
    metrics = {
        "config": {
            "friendly_model": friendly_model,
            "hf_model_name": hf_model_name,
            "friendly_dataset": friendly_dataset,
            "hf_dataset_path": dataset_spec["path"],
            "hf_dataset_config": dataset_spec["config"],
            "train_split": dataset_spec["train_split"],
            "test_split": dataset_spec["test_split"],
            "perturbation_rank": perturbation_rank,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "k": k,
            "epsilon": epsilon,
            "seed": seed,
            "test_size_requested": test_size,
            "sequence_length": sequence_length,
            "forward_passes": forward_passes,
            "probes_per_update": probes_per_update,
            "d": parameter_count,
            "dataloader_seed": constants.DATALOADER_SEED,
            "train_size": len(train_rows),
            "test_size_actual": len(test_rows),
            "participating": [
                {
                    "name": layer.name,
                    "shape": list(layer.param.shape),
                    "rank_cap": layer.rank_cap,
                    "alpha": layer.alpha,
                }
                for layer in layers
            ],
            "excluded": excluded,
            "flush_every": constants.FLUSH_EVERY,
            "eval_every": constants.EVAL_EVERY,
            "train_pool_eval_every": constants.TRAIN_POOL_EVAL_EVERY,
            "num_labels": dataset_spec["num_labels"],
            "uniform_random_accuracy": 1.0 / dataset_spec["num_labels"],
            "prevalence_random_accuracy": _prevalence_accuracy(test_rows),
            "scale_rule": "d / realized_directions",
        },
        "updates": [],
        "evals": [],
        "train_pool_evals": [],
        "final": None,
    }
    print(
        f"uniform random accuracy: {metrics['config']['uniform_random_accuracy']:.4f} "
        f"prevalence random accuracy: {metrics['config']['prevalence_random_accuracy']:.4f}"
    )
    # Write once before training so the config exists even if step 1 fails.
    flush_outputs(metrics, model, output_path)

    # --- Training loop ---
    # One update is atomic. Stop before the update that would pass the budget,
    # so the last step still probes every direction and then writes the weights.
    # A finished pass over the pool starts another one, which reshuffles it.
    forward_total = 0
    update = 0
    epoch = 0
    try:
        while forward_total + probes_per_update <= forward_passes:
            saw_batch = False
            for step, batch in enumerate(train_loader):
                saw_batch = True
                if forward_total + probes_per_update > forward_passes:
                    break

                batch = move_batch(batch, device)

                # One new perturbation seed per update, as in FZOO.
                step_seed = int(perturb_rng.integers(0, constants.PERTURBATION_SEED_MODULUS))
                record = zo_step(
                    model,
                    batch,
                    layers,
                    parameter_count,
                    perturbation_rank,
                    epsilon,
                    learning_rate,
                    step_seed,
                )
                if record["n_forward_passes"] != probes_per_update:
                    raise RuntimeError(
                        f"update used {record['n_forward_passes']} probe forwards, "
                        f"expected {probes_per_update}"
                    )

                # Add the loop position and the running probe count.
                update += 1
                forward_total += record["n_forward_passes"]
                record["update"] = update
                record["epoch"] = epoch
                record["step_in_epoch"] = step
                record["forward_passes_total"] = forward_total
                metrics["updates"].append(record)

                print(
                    f"update={update} epoch={epoch} step={step} "
                    f"effective_batch={record['effective_batch_size']} "
                    f"directions={record['n_directions']} "
                    f"layer_rank_min={record['min_layer_rank']} "
                    f"layer_rank_max={record['max_layer_rank']} "
                    f"forwards={record['n_forward_passes']} "
                    f"forwards_total={forward_total} "
                    f"scale={record['scale']:.6g} "
                    f"grad_l2={record['grad_l2']:.6g} "
                    f"step_l2_before={record['step_l2_before']:.6g} "
                    f"step_l2={record['step_l2']:.6g} "
                    f"weight_l2={record['weight_l2']:.6g} "
                    f"step_to_weight_l2={record['step_to_weight_l2']:.6g} "
                    f"train_loss={record['train_loss']:.6f} "
                    f"train_acc={record['train_accuracy']:.4f}"
                )
                print(
                    "  loss_differences="
                    + _format_floats(record["loss_differences"])
                    + " directional_derivatives="
                    + _format_floats(record["directional_derivatives"])
                )

                # Full fixed training pool. Not a probe forward.
                if update % constants.TRAIN_POOL_EVAL_EVERY == 0:
                    _record_train_pool(model, train_loader, device, update, metrics)

                # Fixed test pool, less often. Not a probe forward.
                if update % constants.EVAL_EVERY == 0:
                    _record_test(model, test_loader, device, update, metrics)

                if update % constants.FLUSH_EVERY == 0:
                    flush_outputs(metrics, model, output_path)
            if not saw_batch:
                raise RuntimeError("Training loader produced no batches.")
            epoch += 1
        if update > 0:
            _record_final(model, train_loader, test_loader, device, update, metrics)
    finally:
        # Also runs on a crash or Ctrl-C, so the last updates are not lost.
        flush_outputs(metrics, model, output_path)

    print(f"finished updates={update} probe_forwards={forward_total}")
    return metrics


def _prevalence_accuracy(rows: list[dict]) -> float:
    """Expected accuracy of guessing with the fixed test pool's class shares.

    If class i has share p_i, a predictor that guesses i with probability p_i
    is correct with probability sum_i p_i^2.
    """
    counts: dict[int, int] = {}
    for row in rows:
        label = int(row["label"])
        counts[label] = counts.get(label, 0) + 1
    total = sum(counts.values())
    if total == 0:
        return 0.0
    return sum((count / total) ** 2 for count in counts.values())


def _record_train_pool(model, loader, device, update, metrics):
    loss, accuracy, count = evaluate(model, loader, device)
    metrics["train_pool_evals"].append({
        "update": update,
        "train_pool_loss": loss,
        "train_pool_accuracy": accuracy,
        "train_pool_examples": count,
    })
    print(
        f"train-pool update={update} loss={loss:.6f} "
        f"acc={accuracy:.4f} examples={count}"
    )


def _record_test(model, loader, device, update, metrics):
    loss, accuracy, count = evaluate(model, loader, device)
    metrics["evals"].append({
        "update": update,
        "test_loss": loss,
        "test_accuracy": accuracy,
        "test_examples": count,
    })
    print(
        f"eval update={update} test_loss={loss:.6f} "
        f"test_acc={accuracy:.4f} test_examples={count}"
    )


def _record_final(model, train_loader, test_loader, device, update, metrics):
    """Score both fixed pools at the end if this update was not just scored."""
    if not metrics["train_pool_evals"] or metrics["train_pool_evals"][-1]["update"] != update:
        _record_train_pool(model, train_loader, device, update, metrics)
    if not metrics["evals"] or metrics["evals"][-1]["update"] != update:
        _record_test(model, test_loader, device, update, metrics)
    final = {
        "update": update,
        "train_accuracy": metrics["train_pool_evals"][-1]["train_pool_accuracy"],
        "test_accuracy": metrics["evals"][-1]["test_accuracy"],
    }
    metrics["final"] = final
    print(
        f"final train_acc={final['train_accuracy']:.4f} "
        f"test_acc={final['test_accuracy']:.4f}"
    )


def _experiment_stem(config: dict) -> str:
    """File stem for this run. Every setting that distinguishes a job is in it."""

    def token(value) -> str:
        # 1e-4 and 0.0001 must become the same text, or the same run gets two names.
        if isinstance(value, float):
            return f"{value:.0e}".replace("+", "")
        return str(value)

    return (
        f"{config['friendly_model']}_{config['friendly_dataset']}"
        f"_rank{token(config['perturbation_rank'])}"
        f"_bs{token(config['batch_size'])}"
        f"_lr{token(config['learning_rate'])}"
        f"_k{token(config['k'])}"
        f"_eps{token(config['epsilon'])}"
        f"_seed{token(config['seed'])}"
        f"_test{token(config['test_size_requested'])}"
        f"_seq{token(config['sequence_length'])}"
        f"_fwd{token(config['forward_passes'])}"
        f"_steptoweight{token(constants.MAX_STEP_TO_WEIGHT_L2)}"
    )


def _format_floats(values) -> str:
    """Compact text for a short list of per-direction numbers."""
    return "[" + ", ".join(f"{value:.6g}" for value in values) + "]"


def flush_outputs(metrics: dict, model: torch.nn.Module, output_dir: Path):
    """Replace this run's metrics and checkpoint files via a temp file.

    A crash mid-write leaves the previous flush intact. The names include
    the experiment, so a parallel job with another dataset or seed writes
    a different pair of files.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = _experiment_stem(metrics["config"])
    metrics_path = output_dir / f"{stem}_metrics.pkl"
    checkpoint_path = output_dir / f"{stem}_checkpoint.pt"
    _atomic_pickle(metrics_path, metrics)
    _atomic_torch_save(
        checkpoint_path,
        {
            "update": metrics["updates"][-1]["update"] if metrics["updates"] else 0,
            "model": model.state_dict(),
            "config": metrics["config"],
        },
    )
    print(f"flushed {metrics_path.name} and {checkpoint_path.name} to {output_dir}")


def _atomic_pickle(path: Path, payload: dict):
    """Pickle to path.tmp, sync to disk, then rename over path."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
        handle.flush()
        os.fsync(handle.fileno())
    # os.replace is atomic, so readers see the old file or the new one.
    os.replace(temporary, path)


def _atomic_torch_save(path: Path, payload: dict):
    """torch.save to path.tmp, then rename over path."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _validate_run_args(
    perturbation_rank, batch_size, learning_rate, k, epsilon, test_size,
    forward_passes, sequence_length,
):
    """Fail fast, before any download, on a value that cannot work."""
    if perturbation_rank < 1:
        raise ValueError("perturbation rank must be >= 1")
    if batch_size < 1:
        raise ValueError("batch size must be >= 1")
    if learning_rate <= 0:
        raise ValueError("learning rate must be > 0")
    if k < 1:
        raise ValueError("k must be >= 1")
    if epsilon <= 0:
        raise ValueError("epsilon must be > 0")
    if test_size < 1:
        raise ValueError("test size must be >= 1")
    if forward_passes < 1:
        raise ValueError("forward passes must be >= 1")
    if sequence_length < 1 or sequence_length > constants.MODEL_MAX_SEQUENCE_LENGTH:
        raise ValueError(
            f"sequence length must be from 1 to {constants.MODEL_MAX_SEQUENCE_LENGTH}"
        )
