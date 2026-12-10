"""Rollout-window handler retained locally for HUMANO-exported Lambda0 data.

The short-horizon padding behavior is adapted from
HUMANO's Apache-2.0-licensed `humano.rollout.lambda0_dataset` handler.
"""

import torch

from .humano import HumanoEpisodeHandler


class RolloutHumanoEpisodeHandler(HumanoEpisodeHandler):
    """Preserve 50-step rollout windows by padding only their invalid tails."""

    def _build_sample(self, *, index, frame, state, action, instruction, num_actions, image_aug):
        valid = min(num_actions, len(state) - index)
        sample = super()._build_sample(
            index=index,
            frame=frame,
            state=state,
            action=action,
            instruction=instruction,
            num_actions=valid,
            image_aug=image_aug,
        )
        padding = (0, 0, 0, num_actions - valid)
        sample["action"] = torch.nn.functional.pad(sample["action"], padding)
        sample["action_valid_mask"] = torch.nn.functional.pad(
            sample["action_valid_mask"], padding
        )
        return sample


__all__ = ["RolloutHumanoEpisodeHandler"]
