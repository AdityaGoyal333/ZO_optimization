"""Train with Adam, and compare probe derivatives to the true ones.

The probes are the same two forwards as the zeroth-order run: c_i estimates
q_i^T grad L. Adam does not use c_i. One backward on the same batch supplies
grad L, and q_i^T grad L is the value the probe is checked against. Adam
then steps on that raw gradient. Its moments are not part of the comparison.

The learning rate is Adam's own rate. It is not multiplied by d/r'.
"""

import math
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
from directions import build_step_directions, collect_matrices, probe_coefficients, project_gradient
from forward import (
    _participating_weight_l2,
    class_logits,
    forward_loss,
    forward_loss_and_accuracy,
    move_batch,
)
from pipeline import (
    _atomic_pickle,
    _atomic_torch_save,
    _experiment_stem,
    _format_floats,
    _prevalence_accuracy,
    _record_final,
    _record_test,
    _record_train_pool,
    _validate_run_args,
)


def _cosine(left: list[float], right: list[float]) -> float:
    """Cosine of the two length-r' derivative vectors. Zero if either is 0."""
    dot = 0.0
    left_energy = 0.0
    right_energy = 0.0
    for estimate, truth in zip(left, right):
        dot += estimate * truth
        left_energy += estimate * estimate
        right_energy += truth * truth
    denominator = math.sqrt(left_energy) * math.sqrt(right_energy)
    if denominator == 0.0:
        return 0.0
    return dot / denominator


def _adam_parameters(layers) -> list[torch.nn.Parameter]:
    """Participating parameters, each tensor once.

    A tied weight is one Adam state. Parameters left out of this list are
    frozen so the backward does not store a gradient for them.
    """
    chosen = []
    seen = set()
    for layer in layers:
        key = layer.param.data_ptr()
        if key in seen:
            continue
        seen.add(key)
        chosen.append(layer.param)
    return chosen


def _written_step_l2(snapshots) -> float:
    """L2 of the change Adam wrote. Each tensor is counted once.

    The copy is taken before the step and dropped by the caller. Nothing
    rescales this step: there is no gradient clip and no length cap.
    """
    total = 0.0
    with torch.no_grad():
        for parameter, old in snapshots:
            delta = parameter.detach().double() - old.double()
            total += float(delta.pow(2).sum().item())
    return math.sqrt(total)


def adam_step(model, batch, layers, epsilon, optimizer, step_seed):
    """One Adam update, plus the probe-versus-gradient comparison.

    The backward runs first, at the current weights. The probes then move
    those weights and put them back, under no_grad, so .grad is still the
    gradient Adam steps on. weight_l2 is measured there, before the step.
    step_l2 is the length of the unclipped Adam step.
    """
    # Same frames the zeroth-order step would probe. project_gradient dots
    # the backward gradient with that q_i.
    frames, norms = build_step_directions(layers, step_seed)

    optimizer.zero_grad(set_to_none=True)
    loss = torch.nn.functional.cross_entropy(class_logits(model, batch), batch["labels"])
    loss.backward()
    # Drop the graph before the probes write into the weights.
    del loss
    true_derivatives = project_gradient(layers, frames, norms)

    def loss_on_this_batch() -> float:
        return forward_loss(model, batch)

    differences, estimates = probe_coefficients(
        layers, frames, norms, epsilon, loss_on_this_batch
    )
    # Probes have restored the weights. Measure them, then let Adam write
    # its full step. No clip is applied to the gradient or to the step.
    weight_l2 = _participating_weight_l2(layers)
    snapshots = [
        (parameter, parameter.detach().clone())
        for group in optimizer.param_groups
        for parameter in group["params"]
    ]
    optimizer.step()
    step_l2 = _written_step_l2(snapshots)

    gaps = [estimate - truth for estimate, truth in zip(estimates, true_derivatives)]
    with torch.no_grad():
        train_loss, accuracy = forward_loss_and_accuracy(model, batch)

    return {
        "train_loss": train_loss,
        "train_accuracy": accuracy,
        "n_directions": len(norms),
        "n_forward_passes": 2 * len(norms),
        "effective_batch_size": int(batch["labels"].shape[0]),
        "loss_differences": differences,
        "directional_derivatives": estimates,
        "true_directional_derivatives": true_derivatives,
        "derivative_gaps": gaps,
        "derivative_cosine": _cosine(estimates, true_derivatives),
        "weight_l2": weight_l2,
        "step_l2": step_l2,
        "step_to_weight_l2": step_l2 / weight_l2 if weight_l2 > 0.0 else 0.0,
        "zo_random_seed": int(step_seed),
    }


def run_adam(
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
    """Adam on the fixed pool. The probe budget decides how many updates run.

    Each update still spends two probe forwards per direction, so the same
    --forward-passes value is the same number of updates as the zeroth-order
    run. The backward's forward is not part of that count.
    """
    _validate_run_args(
        perturbation_rank, batch_size, learning_rate, k, epsilon, test_size,
        forward_passes, sequence_length,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    print("optimizer: adam")
    print(f"model: {friendly_model} -> {hf_model_name}")
    print(
        f"dataset: {friendly_dataset} -> {dataset_spec['path']}"
        + (f"/{dataset_spec['config']}" if dataset_spec["config"] else "")
    )

    data_rng = np.random.default_rng(seed)
    perturb_rng = np.random.default_rng(seed)

    train_split, test_split = load_hf_splits(dataset_spec)
    train_rows = sample_training_rows(train_split, dataset_spec, k, data_rng)
    test_rows = sample_test_rows(test_split, dataset_spec, test_size, data_rng)
    print(f"fixed training pool: {len(train_rows)} examples")
    print(f"fixed test pool: {len(test_rows)} examples")

    tokenizer = load_hf_tokenizer(hf_model_name)
    model = load_hf_model(hf_model_name, tokenizer, dataset_spec["label_words"])
    model.to(device)
    # Same function for the backward and the two probes. Dropout would make
    # those three losses disagree.
    model.eval()

    layers, parameter_count, excluded = collect_matrices(model, perturbation_rank)
    trainable = _adam_parameters(layers)
    trainable_ids = {id(parameter) for parameter in trainable}
    for parameter in model.parameters():
        parameter.requires_grad_(id(parameter) in trainable_ids)
    # Plain Adam. The gradient is not clipped, and the step is not capped
    # by MAX_STEP_TO_WEIGHT_L2. That cap belongs to the zeroth-order update.
    optimizer = torch.optim.Adam(trainable, lr=learning_rate)

    probes_per_update = 2 * max(layer.rank_cap for layer in layers)
    if forward_passes < probes_per_update:
        raise ValueError(
            f"forward budget {forward_passes} is smaller than one update "
            f"({probes_per_update} probe forwards)"
        )
    print(f"d (participating entries): {parameter_count}")
    print(f"adam parameters: {len(trainable)}")
    print(f"excluded parameters: {len(excluded)}")
    print(
        f"adam learning rate {learning_rate} is not multiplied by d/r'; "
        f"probe forwards per update: {probes_per_update}; "
        f"budget {forward_passes} allows {forward_passes // probes_per_update} updates"
    )

    print(f"sequence length: {sequence_length}")
    train_loader = make_loader(
        train_rows, tokenizer, dataset_spec, batch_size, shuffle=True, max_length=sequence_length,
    )
    test_loader = make_loader(
        test_rows, tokenizer, dataset_spec, batch_size, shuffle=False, max_length=sequence_length,
    )
    output_path = Path(output_dir)
    metrics = {
        "config": {
            "optimizer": "adam",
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
            "excluded": excluded,
            "flush_every": constants.FLUSH_EVERY,
            "eval_every": constants.EVAL_EVERY,
            "train_pool_eval_every": constants.TRAIN_POOL_EVAL_EVERY,
            "num_labels": dataset_spec["num_labels"],
            "uniform_random_accuracy": 1.0 / dataset_spec["num_labels"],
            "prevalence_random_accuracy": _prevalence_accuracy(test_rows),
            "comparison": "probe c_i versus q_i^T grad L, before the Adam step",
            "gradient_clipping": "none",
        },
        "updates": [],
        "evals": [],
        "train_pool_evals": [],
        "final": None,
    }
    _flush(metrics, model, output_path)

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
                step_seed = int(perturb_rng.integers(0, constants.PERTURBATION_SEED_MODULUS))
                record = adam_step(
                    model, batch, layers, epsilon, optimizer, step_seed
                )
                if record["n_forward_passes"] != probes_per_update:
                    raise RuntimeError(
                        f"update used {record['n_forward_passes']} probe forwards, "
                        f"expected {probes_per_update}"
                    )

                update += 1
                forward_total += record["n_forward_passes"]
                record["update"] = update
                record["epoch"] = epoch
                record["step_in_epoch"] = step
                record["forward_passes_total"] = forward_total
                metrics["updates"].append(record)

                print(
                    f"update={update} epoch={epoch} step={step} "
                    f"forwards_total={forward_total} "
                    f"cosine={record['derivative_cosine']:.6f} "
                    f"step_l2={record['step_l2']:.6g} "
                    f"weight_l2={record['weight_l2']:.6g} "
                    f"step_to_weight_l2={record['step_to_weight_l2']:.6g} "
                    f"train_loss={record['train_loss']:.6f} "
                    f"train_acc={record['train_accuracy']:.4f}"
                )
                print(
                    "  probe="
                    + _format_floats(record["directional_derivatives"])
                    + " true="
                    + _format_floats(record["true_directional_derivatives"])
                    + " gap="
                    + _format_floats(record["derivative_gaps"])
                )

                if update % constants.TRAIN_POOL_EVAL_EVERY == 0:
                    _record_train_pool(model, train_loader, device, update, metrics)
                if update % constants.EVAL_EVERY == 0:
                    _record_test(model, test_loader, device, update, metrics)
                if update % constants.FLUSH_EVERY == 0:
                    _flush(metrics, model, output_path)
            if not saw_batch:
                raise RuntimeError("Training loader produced no batches.")
            epoch += 1
        if update > 0:
            _record_final(model, train_loader, test_loader, device, update, metrics)
    finally:
        _flush(metrics, model, output_path)

    print(f"finished updates={update} probe_forwards={forward_total}")
    return metrics


def _flush(metrics: dict, model: torch.nn.Module, output_dir: Path):
    """Write this Adam run's metrics and checkpoint. The stem ends in _adam."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = _experiment_stem(metrics["config"]) + "_adam"
    metrics_path = output_dir / f"{stem}_metrics.pkl"
    checkpoint_path = output_dir / f"{stem}_checkpoint.pt"
    _atomic_pickle(metrics_path, metrics)
    _atomic_torch_save(
        checkpoint_path,
        {
            "update": metrics["updates"][-1]["update"] if metrics["updates"] else 0,
            "model": model.state_dict(),
            "optimizer": "adam",
            "config": metrics["config"],
        },
    )
    print(f"flushed {metrics_path.name} and {checkpoint_path.name} to {output_dir}")
