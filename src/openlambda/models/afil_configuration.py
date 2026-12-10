"""Serializable policy settings for AFIL delta checkpoints."""
from dataclasses import dataclass, field

from .failure_guidance import GuidanceConfig


@dataclass(frozen=True)
class AFILConfig:
    enabled: bool = False
    guidance: GuidanceConfig = field(default_factory=GuidanceConfig)

    def __post_init__(self):
        if not isinstance(self.enabled, bool):
            raise TypeError("enabled must be a bool.")
        if not isinstance(self.guidance, GuidanceConfig):
            raise TypeError("guidance must be a GuidanceConfig.")

    @classmethod
    def from_dict(cls, values):
        values = dict(values)
        values["guidance"] = GuidanceConfig(**values.get("guidance", {}))
        return cls(**values)
