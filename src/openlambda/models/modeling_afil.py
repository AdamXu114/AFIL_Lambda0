"""AFIL on the released Lambda0 velocity-flow architecture."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import torch

from .afil_configuration import AFILConfig
from .failure_guidance import GuidanceConfig, guide_velocity
from .modeling_lambda0 import Lambda0


class AFILLambda0(Lambda0):
    """The original success expert plus an independently trainable failure expert."""

    def __init__(self, config, vlm=None):
        if config.prediction_type != "velocity":
            raise ValueError("AFIL requires a Lambda0 velocity checkpoint.")
        super().__init__(config, vlm=vlm)
        self.failure_action_expert = None
        self.afil_config = AFILConfig()
        self.base_checkpoint_path: Path | None = None
        self.base_config_snapshot: dict | None = None
        self.base_fingerprint: dict[str, str] | None = None
        self.failure_weight_source: str | None = None
        self.warm_start_verified = False

    @classmethod
    def from_base_checkpoint(
        cls, path, *, dtype="auto", afil_config=None, _expected_fingerprint=None,
    ):
        """Verify the local base, load it via Lambda0, then copy the loaded expert."""
        from .afil_checkpoint import _base_fingerprint, _read_json, inspect_base_checkpoint

        directory = Path(path).expanduser().resolve(strict=True)
        fingerprint = _base_fingerprint(directory)
        if _expected_fingerprint is not None and fingerprint != _expected_fingerprint:
            raise ValueError("AFIL delta base checkpoint fingerprint does not match.")
        inspect_base_checkpoint(directory)
        base_config = _read_json(directory / "config.json")
        model, loading = cls.from_pretrained(
            directory, dtype=dtype, local_files_only=True, output_loading_info=True,
        )
        issues = {
            key: loading[key] for key in (
                "missing_keys", "unexpected_keys", "mismatched_keys", "conversion_errors", "error_msgs",
            ) if loading.get(key)
        }
        if issues:
            raise RuntimeError(f"Lambda0 base load was not strict: {issues}")
        model.base_checkpoint_path = directory
        model.base_config_snapshot = base_config
        model.base_fingerprint = fingerprint
        model.afil_config = afil_config if afil_config is not None else AFILConfig()
        model.initialize_failure_expert_from_success()
        return model

    def initialize_failure_expert_from_success(self) -> None:
        """Warm-start from the current success weights before building an optimizer."""
        success_params = tuple(self.action_expert.parameters())
        if any(parameter.is_meta for parameter in success_params):
            raise RuntimeError("Load the success expert before initializing the failure expert.")
        self.failure_action_expert = deepcopy(self.action_expert)
        failure_params = tuple(self.failure_action_expert.parameters())
        success_storage = {parameter.untyped_storage().data_ptr() for parameter in success_params}
        failure_storage = {parameter.untyped_storage().data_ptr() for parameter in failure_params}
        self.warm_start_verified = not (success_storage & failure_storage) and all(
            torch.equal(success, failure)
            for success, failure in zip(success_params, failure_params, strict=True)
        )
        if not self.warm_start_verified:
            raise RuntimeError("Failure warm-start weights or storage do not match the initialization contract.")
        self.failure_weight_source = "success_expert"
        self.apply_failure_only_freezing()

    def apply_failure_only_freezing(self) -> None:
        expert = self._require_failure_expert()
        self.requires_grad_(False)
        self.freeze_vlm_backbone()
        self.action_expert.gradient_checkpointing = False
        expert.requires_grad_(True)
        self.train(self.training)

    def train(self, mode: bool = True):
        super().train(mode)
        self.action_expert.eval()
        self.action_space.eval()
        return self

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None) -> None:
        self._require_failure_expert().gradient_checkpointing = True

    def gradient_checkpointing_disable(self) -> None:
        self._require_failure_expert().gradient_checkpointing = False

    def _require_failure_expert(self):
        if self.failure_action_expert is None:
            raise RuntimeError("Initialize the Failure Expert from the loaded Success Expert first.")
        return self.failure_action_expert

    def trainable_parameters(self):
        """Use this iterator to construct a failure-only optimizer."""
        return (parameter for parameter in self._require_failure_expert().parameters()
                if parameter.requires_grad)

    def get_trainable_parameter_summary(self) -> dict:
        counts = {
            "vlm": sum(p.numel() for p in self.vlm.parameters()),
            "success_expert": sum(p.numel() for p in self.action_expert.parameters()),
            "failure_expert": sum(p.numel() for p in self._require_failure_expert().parameters()),
            "action_encoders": sum(p.numel() for p in self.action_space.action_encoders.parameters()),
            "action_decoders": sum(p.numel() for p in self.action_space.action_decoders.parameters()),
        }
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            **counts,
            "total": total,
            "frozen": total - trainable,
            "trainable": trainable,
            "trainable_ratio": trainable / total,
            "base_checkpoint": str(self.base_checkpoint_path) if self.base_checkpoint_path else None,
            "base_fingerprint": self.base_fingerprint,
            "failure_weight_source": self.failure_weight_source,
            "warm_start_verified": self.warm_start_verified,
        }

    def forward_failure(self, *args, sample_weight=None, **model_inputs):
        """Regress the original flow target on selected, normalized executed actions."""
        return super().forward(
            *args, _training_expert=self._require_failure_expert(),
            sample_weight=sample_weight, **model_inputs,
        )

    forward = forward_failure

    def generate_actions_afil(
        self, *args, guidance: GuidanceConfig | None = None,
        guidance_valid_mask: torch.BoolTensor | None = None, **model_inputs,
    ):
        """Use original sampling, with an optional correction in its Euler loop.

        With diagnostics enabled, return (action, diagnostics). The original
        generate_actions API always returns the baseline tensor.
        """
        if guidance is None:
            guidance = self.afil_config.guidance if self.afil_config.enabled else GuidanceConfig()
        diagnostics = []
        if not guidance.active:
            action = super().generate_actions(*args, **model_inputs)
            return (action, diagnostics) if guidance.return_diagnostics else action

        expert = self._require_failure_expert()

        def combine(success, tokens, token_mask, space_id, embodiment_id, encoded, mask, step, time):
            hidden = expert(
                embodiment_id=embodiment_id, action_tokens=tokens,
                action_token_mask=token_mask, **encoded,
            )
            failure = self.action_space.decode(hidden, space_id)
            velocity, metrics = guide_velocity(success, failure, mask, guidance)
            if metrics is not None:
                diagnostics.append({"denoising_step": step, "timestep": time, **metrics})
            return velocity

        action = super().generate_actions(
            *args, _velocity_guidance=combine, _guidance_mask=guidance_valid_mask, **model_inputs
        )
        return (action, diagnostics) if guidance.return_diagnostics else action
