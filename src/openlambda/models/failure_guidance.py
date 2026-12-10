"""Mask-aware guidance for velocities in normalized action space."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

_MODES = {"disabled", "fixed_subtraction", "adaptive_subtraction", "contrastive"}


@dataclass(frozen=True)
class GuidanceConfig:
    mode: str = "disabled"
    alpha: float = 0.0
    fixed_lambda: float = 0.0
    eps: float = 1e-8
    return_diagnostics: bool = False

    def __post_init__(self):
        if self.mode not in _MODES:
            raise ValueError(f"Unknown failure guidance mode: {self.mode!r}.")
        for name, value in (("alpha", self.alpha), ("fixed_lambda", self.fixed_lambda), ("eps", self.eps)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number.")
            if value < 0 or name == "eps" and value < torch.finfo(torch.float32).tiny:
                raise ValueError(f"{name} must be nonnegative, with a positive FP32 epsilon.")
        if max(self.alpha * 2, self.fixed_lambda, self.eps) > torch.finfo(torch.float32).max:
            raise ValueError("Guidance scales and epsilon must fit in FP32.")
        if not isinstance(self.return_diagnostics, bool):
            raise TypeError("return_diagnostics must be a bool.")

    @property
    def active(self) -> bool:
        if self.mode == "adaptive_subtraction":
            return self.alpha > 0
        return self.mode != "disabled" and self.fixed_lambda > 0


def guide_velocity(
    success: torch.Tensor,
    failure: torch.Tensor,
    valid_mask: torch.BoolTensor,
    config: GuidanceConfig,
) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
    """Combine [B,T,D] velocities using one cosine and coefficient per sample."""
    if not config.active:
        return success, None
    if success.ndim != 3 or success.shape != failure.shape or success.shape != valid_mask.shape:
        raise ValueError("Velocities and guidance mask must have the same [B,T,D] shape.")
    if not torch.is_floating_point(success) or failure.dtype != success.dtype:
        raise TypeError("Success and failure velocities must have the same floating dtype.")
    if valid_mask.dtype != torch.bool:
        raise TypeError("Guidance mask must be boolean.")
    mask = valid_mask.to(device=success.device)
    vs = success.float().masked_fill(~mask, 0.0)
    vf = failure.float().masked_fill(~mask, 0.0)
    if not (torch.isfinite(vs).all() and torch.isfinite(vf).all()):
        raise ValueError("Non-finite velocity on a valid guidance element.")
    flat_s, flat_f = vs.flatten(1), vf.flatten(1)
    norm_s = torch.linalg.vector_norm(flat_s, dim=1)
    norm_f = torch.linalg.vector_norm(flat_f, dim=1)
    if not (torch.isfinite(norm_s).all() and torch.isfinite(norm_f).all()):
        raise ValueError("Velocity norms exceed the FP32 guidance range.")
    usable = (norm_s >= config.eps) & (norm_f >= config.eps)
    cosine = (
        (flat_s / norm_s.clamp_min(config.eps)[:, None])
        * (flat_f / norm_f.clamp_min(config.eps)[:, None])
    ).sum(1).clamp(-1, 1)
    if config.mode == "adaptive_subtraction":
        cosine = torch.where((flat_s == flat_f).all(dim=1), 1.0, cosine)
        coefficient = config.alpha * (1.0 - cosine)
    else:
        coefficient = torch.full_like(cosine, config.fixed_lambda)
    coefficient = coefficient.masked_fill(~usable, 0.0)
    direction = vs - vf if config.mode == "contrastive" else -vf
    correction = coefficient[:, None, None] * direction
    guided = (vs + correction).to(success.dtype)
    if not torch.isfinite(guided).all():
        raise ValueError("Guided velocity exceeds the prediction dtype range.")
    prediction = torch.where(mask & (coefficient[:, None, None] != 0), guided, success)
    diagnostics = None
    if config.return_diagnostics:
        correction_norm = torch.linalg.vector_norm(correction.flatten(1), dim=1)
        if not torch.isfinite(correction_norm).all():
            raise ValueError("Correction norm exceeds the FP32 diagnostics range.")
        diagnostics = {
            "cosine_similarity": cosine.masked_fill(~usable, 0.0),
            "cosine_defined": usable,
            "guidance_coefficient": coefficient,
            "success_velocity_norm": norm_s,
            "failure_velocity_norm": norm_f,
            "guidance_correction_norm": correction_norm,
            "valid_action_count": mask.sum(dim=(1, 2)),
        }
    return prediction, diagnostics
