"""Model forwards for one zeroth-order step and for the test set.

Probe forwards estimate the directional derivatives. The forward after
the update, and the periodic test pass, are logged and are not counted
as probes.

This is the only file that calls model(**batch). The directions it uses
come from directions.py.
"""

import math

import torch

import constants
from directions import apply_resolved_update, build_step_directions, probe_coefficients


def class_logits(model, batch) -> torch.Tensor:
    """Logits of the label words at the mask. Shape is batch by number of classes.

    The masked-word head still scores the whole vocabulary. Cross-entropy
    sees only the label-word columns, which is the MeZO RoBERTa loss.
    """
    outputs = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
    )
    positions = batch["mask_pos"]
    hidden = outputs.logits[torch.arange(positions.shape[0], device=outputs.logits.device), positions]
    word_ids = model.label_word_ids.to(hidden.device)
    return hidden.index_select(dim=-1, index=word_ids)


def forward_loss(model, batch) -> float:
    """Mean loss of this batch. The caller decides whether it is a probe."""
    loss = torch.nn.functional.cross_entropy(class_logits(model, batch), batch["labels"])
    return float(loss.item())


def forward_loss_and_accuracy(model, batch) -> tuple[float, float]:
    """Mean loss and fraction correct. Used after the weights have moved."""
    logits = class_logits(model, batch)
    loss = torch.nn.functional.cross_entropy(logits, batch["labels"])
    predictions = logits.argmax(dim=-1)
    accuracy = float((predictions == batch["labels"]).float().mean().item())
    return float(loss.item()), accuracy


def zo_step(model, batch, layers, parameter_count, requested_rank, epsilon, learning_rate, step_seed):
    """One minibatch update. Counted forwards are the 2 r' probes.

    The loss returned here is a separate forward on the updated weights
    and the same batch.

    Returns one record for metrics["updates"].
    """
    # 1. Build this step's directions from its seed.
    frames, norms = build_step_directions(layers, step_seed)
    layer_ranks = [rank_num for _, _, rank_num in frames]

    # 2. Probe every direction on this same batch B, then step once.
    def loss_on_this_batch() -> float:
        return forward_loss(model, batch)

    differences, coefficients = probe_coefficients(
        layers, frames, norms, epsilon, loss_on_this_batch
    )
    # Length of the weights before the step. The probes restore them first.
    weight_l2 = _participating_weight_l2(layers)
    grad_l2 = math.sqrt(sum(coefficient * coefficient for coefficient in coefficients))
    # ||Δθ|| = (d / r') * lr * ||ĝ|| before any clipping.
    realized = len(norms)
    scale = parameter_count / realized if realized else 0.0
    step_l2_before = scale * learning_rate * grad_l2
    clip_factor = _clip_factor(step_l2_before, weight_l2)
    apply_resolved_update(
        layers, frames, norms, coefficients, parameter_count, learning_rate, clip_factor,
    )
    step_l2 = step_l2_before * clip_factor
    step_to_weight_l2 = step_l2 / weight_l2 if weight_l2 > 0.0 else 0.0

    # Logged after the step, on the same batch. Not a probe forward.
    with torch.no_grad():
        train_loss, accuracy = forward_loss_and_accuracy(model, batch)

    # 3. Debug record. n_forward_passes excludes the logging forward above.
    return {
        "train_loss": train_loss,
        "train_accuracy": accuracy,
        "n_directions": len(norms),
        "n_forward_passes": 2 * len(norms),
        "requested_rank": requested_rank,
        "scale": scale,
        "parameter_count_d": parameter_count,
        "min_layer_rank": min(layer_ranks) if layer_ranks else 0,
        "max_layer_rank": max(layer_ranks) if layer_ranks else 0,
        "zo_random_seed": int(step_seed),
        "effective_batch_size": int(batch["labels"].shape[0]),
        "loss_differences": differences,
        "directional_derivatives": coefficients,
        "grad_l2": grad_l2,
        "step_l2_before": step_l2_before,
        "step_l2": step_l2,
        "weight_l2": weight_l2,
        "step_to_weight_l2": step_to_weight_l2,
    }


def evaluate(model, loader, device) -> tuple[float, float, int]:
    """Mean loss and accuracy on a loader. These forwards are not probes.

    Returns (mean loss, accuracy, number of examples scored).
    """
    total_loss = 0.0
    correct = 0
    count = 0
    with torch.no_grad():
        for batch in loader:
            batch = move_batch(batch, device)
            logits = class_logits(model, batch)
            loss = torch.nn.functional.cross_entropy(logits, batch["labels"])
            # Loss is a batch mean. Weight it so a short final batch counts per example.
            batch_size = int(batch["labels"].shape[0])
            total_loss += float(loss.item()) * batch_size
            correct += int((logits.argmax(dim=-1) == batch["labels"]).sum().item())
            count += batch_size
    if count == 0:
        raise RuntimeError("Evaluation loader produced no examples.")
    return total_loss / count, correct / count, count


def _clip_factor(step_l2_before: float, weight_l2: float) -> float:
    """Scale the step down so step_l2 / weight_l2 stays within the cap.

    A step already inside the cap is left unchanged.
    """
    cap = constants.MAX_STEP_TO_WEIGHT_L2 * weight_l2
    if step_l2_before > cap and step_l2_before > 0.0:
        return cap / step_l2_before
    return 1.0


def _participating_weight_l2(layers) -> float:
    """L2 length of the parameters the update is allowed to move.

    The sum of squares is accumulated in float64. A float32 sum over a
    model of this size loses the smaller squares.
    """
    total = 0.0
    with torch.no_grad():
        for layer in layers:
            total += float(layer.param.detach().double().pow(2).sum().item())
    return math.sqrt(total)


def move_batch(batch: dict, device: torch.device) -> dict:
    """Move every tensor in a tokenized batch to the model's device."""
    return {key: value.to(device) for key, value in batch.items()}
