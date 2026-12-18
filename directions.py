"""Gradient-informed directions built from the low-rank factors.

Each trainable matrix gets Gaussian factors A and B. The SVD of their
product splits it into orthonormal pieces. A trainable vector, such as a
bias or a LayerNorm scale, is treated as an n x 1 matrix, so its rank is
1: it joins direction 0 and contributes 0 to every later direction.
Component i of the global direction stacks alpha_ell * u_ell,i v_ell,i^T
across the parameters that have that component. Dividing by the stacked
length makes the queried direction unit length, which is what the two-point
formula assumes.

This file never runs the model. When a loss is needed, the caller passes
in a function that computes it (see forward.zo_step).
"""

import math
from dataclasses import dataclass
import torch


@dataclass
class MatrixLayer:
    """One trainable parameter in the zeroth-order update.

    A matrix keeps its real shape. A vector is factored as n x 1, so
    `cols` is 1 and `rank_cap` is 1, while `param` itself stays 1-D.
    Built once by collect_matrices and reused on every step. Only the
    tensor behind `param` changes during training.
    """

    name: str
    param: torch.nn.Parameter
    # sqrt(d_ell / d): this matrix's share of a unit-length global direction.
    alpha: float
    rows: int
    cols: int
    # min(requested rank, rows, cols). A thin matrix cannot hold more
    # orthonormal rank-1 pieces than its smaller side.
    rank_cap: int


def svd_factors(factor_a: torch.Tensor, factor_b: torch.Tensor):
    """Return U (rows x r), V (cols x r), and r.

    r is the width of A and B, which is this parameter's rank cap. Every
    singular vector is kept. The pieces used later are those vectors, not
    the singular values, so each u v^T has Frobenius norm 1.
    """
    # Thin SVD of each factor. Cheap: both are tall with only r columns,
    # so the full rows x cols product is never formed.
    left_u, left_s, left_vh = torch.linalg.svd(factor_a, full_matrices=False)
    right_u, right_s, right_vh = torch.linalg.svd(factor_b, full_matrices=False)

    # M = Σ_A V_A^T V_B Σ_B, so A B^T = U_A M U_B^T.
    middle = (left_s[:, None] * left_vh) @ (right_vh.transpose(0, 1) * right_s[None, :])
    mid_u, mid_s, mid_vh = torch.linalg.svd(middle, full_matrices=False)

    # Every component of M is kept. A small singular value is not a reason to drop it.
    direction_u = left_u @ mid_u
    direction_v = right_u @ mid_vh.transpose(0, 1)
    return direction_u, direction_v, int(mid_s.numel())


def collect_matrices(model: torch.nn.Module, requested_rank: int):
    """Select every trainable vector and matrix the update is allowed to move.

    d is the sum of their entries. A matrix thinner than the requested rank
    still participates: it only receives its leading rank_cap components.
    A vector is an n x 1 matrix, so its rank cap is 1.

    Returns (included layers, d, excluded parameters with a reason).
    """
    included = []
    excluded = []

    # requires_grad is the filter. Vectors are included by viewing them as
    # n x 1, which the same SVD path can factor.
    for name, param in model.named_parameters():
        if not param.requires_grad:
            excluded.append({"name": name, "reason": "requires_grad is False"})
            continue
        if param.ndim == 2:
            rows, cols = int(param.shape[0]), int(param.shape[1])
        elif param.ndim == 1:
            rows, cols = int(param.shape[0]), 1
        else:
            excluded.append({"name": name, "reason": f"{param.ndim}-dimensional"})
            continue
        rank_cap = min(requested_rank, rows, cols)
        if rank_cap < 1:
            excluded.append({"name": name, "reason": "empty parameter"})
            continue
        included.append(
            MatrixLayer(
                name=name,
                param=param,
                alpha=0.0,
                rows=int(rows),
                cols=int(cols),
                rank_cap=int(rank_cap),
            )
        )

    if not included:
        raise RuntimeError("No trainable parameters to perturb.")

    # d needs every included parameter, so alpha is filled in on a second pass.
    total = sum(layer.rows * layer.cols for layer in included)
    for layer in included:
        # alpha_ell = sqrt(d_ell / d) gives each full direction unit length
        # when every matrix contributes a piece.
        layer.alpha = math.sqrt((layer.rows * layer.cols) / total)
    return included, total, excluded


def sample_frames(layers: list[MatrixLayer], step_seed: int):
    """Draw A, B ~ N(0, I) for every matrix from one step seed.

    One stored seed regenerates the whole structured perturbation.
    Layers are drawn in parameter order, so the stream stays aligned
    with the model.

    Returns one (U, V, r_num) frame per layer.
    """
    # A private CPU generator: same numbers on any device, and the global
    # torch seed is left alone.
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(step_seed))

    frames = []
    for layer in layers:
        factor_a = torch.randn(layer.rows, layer.rank_cap, generator=generator)
        factor_b = torch.randn(layer.cols, layer.rank_cap, generator=generator)
        frames.append(svd_factors(factor_a, factor_b))
    return frames


def direction_norms(layers: list[MatrixLayer], frames) -> list[float]:
    """Length of component i before it is rescaled to a unit direction.

    r' is the largest rank any matrix returned. A thin matrix simply
    does not contribute to the higher components.

    The length of the returned list is r'.
    """
    # r' = the widest frame on this draw.
    realized = 0
    for _, _, rank_num in frames:
        realized = max(realized, rank_num)

    # Each piece u v^T has norm 1, so component i has squared length
    # equal to the sum of alpha^2 over the matrices that carry it.
    norms = []
    for index in range(realized):
        energy = 0.0
        for layer, (_, _, rank_num) in zip(layers, frames):
            if index < rank_num:
                energy += layer.alpha * layer.alpha
        norms.append(math.sqrt(energy))
    return norms


def _unit_piece(layer, direction_u, direction_v, index: int, norm: float, like: torch.Tensor):
    """This block's columns of unit q_i, and the scale alpha/norm.

    `like` sets the device and dtype. Callers pass the weight when writing
    the direction and the gradient when projecting onto it. Both paths use
    this piece, so the probe and the projection cannot drift apart.
    """
    column_u = direction_u[:, index].to(device=like.device, dtype=like.dtype)
    column_v = direction_v[:, index].to(device=like.device, dtype=like.dtype)
    return column_u, column_v, layer.alpha / norm


def accumulate_direction(layers, frames, index: int, coefficient: float, norm: float):
    """Add coefficient * q_index to every parameter that carries component index.

    This is the only function that writes to the weights. Probes, the
    restore after a probe, and the final update all go through it.
    A vector has rank 1, so every index above 0 leaves it unchanged.
    """
    for layer, (direction_u, direction_v, rank_num) in zip(layers, frames):
        # This parameter has no piece for this component. Its share of q_i is 0.
        if index >= rank_num:
            continue

        column_u, column_v, scale = _unit_piece(
            layer, direction_u, direction_v, index, norm, layer.param
        )
        step = coefficient * scale
        if layer.param.ndim == 1:
            # u v^T is n x 1. The parameter is stored as a vector of length n.
            layer.param.data.add_(column_u * column_v.reshape(-1)[0], alpha=step)
        else:
            layer.param.data.add_(torch.outer(column_u, column_v), alpha=step)


def project_gradient(layers, frames, norms) -> list[float]:
    """q_i^T g for every direction, from the gradient stored on the weights.

    The frames and norms are the ones build_step_directions just returned,
    so this is the inner product with the same unit direction the probes use.
    A block with no column i, or with no gradient, adds 0.
    """
    values = []
    for index, norm in enumerate(norms):
        total = 0.0
        for layer, (direction_u, direction_v, rank_num) in zip(layers, frames):
            if index >= rank_num or layer.param.grad is None:
                continue
            column_u, column_v, scale = _unit_piece(
                layer, direction_u, direction_v, index, norm, layer.param.grad
            )
            if layer.param.ndim == 1:
                slope = torch.dot(column_u, layer.param.grad)
                total += scale * float(column_v.reshape(-1)[0].item()) * float(slope.item())
            else:
                slope = torch.dot(column_u, layer.param.grad @ column_v)
                total += scale * float(slope.item())
        values.append(total)
    return values


def probe_coefficients(layers, frames, norms, epsilon: float, loss_fn):
    """Two forwards per direction, all on the loss_fn the caller closed over.

    The caller passes a loss on one fixed batch. The +eps / -2eps / +eps
    cycle puts the weights back where they started before the next direction.

    Returns (loss differences, directional derivatives), one entry per
    direction. The difference is L+_i - L-_i. The derivative is
    c_i = (L+_i - L-_i) / (2 eps) ≈ q_i^T grad L.
    """
    differences = []
    coefficients = []
    with torch.no_grad():
        for index, norm in enumerate(norms):
            # W + eps q_i
            accumulate_direction(layers, frames, index, epsilon, norm)
            loss_plus = loss_fn()

            # W - eps q_i
            accumulate_direction(layers, frames, index, -2.0 * epsilon, norm)
            loss_minus = loss_fn()

            # Back to W before the next direction is probed.
            accumulate_direction(layers, frames, index, epsilon, norm)

            # Central difference along the unit direction q_i.
            gap = loss_plus - loss_minus
            differences.append(gap)
            coefficients.append(gap / (2.0 * epsilon))
    return differences, coefficients


def apply_resolved_update(
    layers, frames, norms, coefficients, parameter_count: int, learning_rate: float, clip_factor: float = 1.0,
):
    """Step by (d / r') * lr * clip_factor along the sum of c_i q_i.

    clip_factor is 1 when the step is inside the length cap, and smaller
    when the step would move the weights by more than that cap.
    Returns the scale d/r' actually used. A draw with no surviving direction
    does not move the weights and returns 0.
    """
    # r' is the number of directions that were actually probed.
    realized = len(norms)
    if realized == 0:
        return 0.0
    scale = parameter_count / realized

    # Directions are orthogonal, so adding them one at a time is the same
    # as adding their sum.
    with torch.no_grad():
        for index, (coefficient, norm) in enumerate(zip(coefficients, norms)):
            accumulate_direction(
                layers,
                frames,
                index,
                -scale * learning_rate * clip_factor * coefficient,
                norm,
            )
    return scale


def build_step_directions(layers: list[MatrixLayer], step_seed: int):
    """Factors and unit-length norms for one minibatch.

    Returns (frames, norms). len(norms) is r' for this step.
    """
    frames = sample_frames(layers, step_seed)
    norms = direction_norms(layers, frames)
    return frames, norms
