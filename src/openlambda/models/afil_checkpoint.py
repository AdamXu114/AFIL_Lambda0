"""Strict local base verification and failure-only safetensors checkpoints."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch

from .afil_configuration import AFILConfig
from .configuration_lambda0 import Lambda0Config
from .modeling_lambda0 import Lambda0

FORMAT_VERSION = 1
DELTA_WEIGHTS = "failure_expert.safetensors"


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path, contents):
    path.write_text(json.dumps(contents, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _base_weight_files(root):
    index = root / "model.safetensors.index.json"
    single = root / "model.safetensors"
    if index.is_file() and single.is_file():
        raise ValueError("Choose a checkpoint with an unambiguous safetensors layout.")
    if single.is_file():
        return [single], None
    weight_map = _read_json(index)["weight_map"]
    names = set(weight_map.values())
    if not names or any(Path(name).name != name or not name.endswith(".safetensors") for name in names):
        raise ValueError("Invalid safetensors shard names in the base index.")
    return [root / name for name in sorted(names)], weight_map


def _validate_inventory(actual, expected, name):
    missing = sorted(expected.keys() - actual.keys())
    unexpected = sorted(actual.keys() - expected.keys())
    mismatched = sorted(key for key in expected.keys() & actual.keys() if actual[key] != expected[key])
    if missing or unexpected or mismatched:
        raise ValueError(
            f"{name} keys or shapes mismatch. Missing={missing[:8]}, "
            f"unexpected={unexpected[:8]}, shape mismatch={mismatched[:8]}."
        )


def inspect_base_checkpoint(path) -> dict:
    """Validate the full base inventory on meta tensors using safetensors headers."""
    root = Path(path)
    config = Lambda0Config.from_pretrained(root, local_files_only=True)
    if config.prediction_type != "velocity":
        raise ValueError("AFIL requires a Lambda0 velocity checkpoint.")
    with torch.device("meta"):
        base = Lambda0(config)
    expected = {key: tuple(tensor.shape) for key, tensor in base.state_dict().items()}
    actual, file_by_key, dtypes = {}, {}, set()
    files, index = _base_weight_files(root)
    for file in files:
        with safe_open(file, framework="pt", device="cpu") as weights:
            for key in weights.keys():
                if key in actual:
                    raise ValueError(f"Duplicate base tensor: {key}.")
                header = weights.get_slice(key)
                actual[key] = tuple(header.get_shape())
                dtypes.add(header.get_dtype())
                file_by_key[key] = file.name
    if index is not None and file_by_key != index:
        raise ValueError("Safetensors shard contents disagree with the base index.")
    _validate_inventory(actual, expected, "Lambda0 base")
    expert_params = sum(p.numel() for p in base.action_expert.parameters())
    encoders = sum(p.numel() for p in base.action_space.action_encoders.parameters())
    decoders = sum(p.numel() for p in base.action_space.action_decoders.parameters())
    base_params = sum(p.numel() for p in base.parameters())
    return {
        "checkpoint": str(root.resolve()),
        "weight_tensor_count": len(actual),
        "weight_dtypes": sorted(dtypes),
        "vlm": sum(p.numel() for p in base.vlm.parameters()),
        "success_expert": expert_params,
        "failure_expert": expert_params,
        "action_encoders": encoders,
        "action_decoders": decoders,
        "frozen": base_params,
        "trainable": expert_params,
        "total": base_params + expert_params,
        "trainable_ratio": expert_params / (base_params + expert_params),
        "expert_hidden_size": config.expert_hidden_size,
        "expert_num_layers": config.expert_num_layers,
        "expert_num_heads": config.expert_num_heads,
        "num_actions": base.num_actions,
        "max_action_dim": base.max_action_dim,
        "max_proprio_dim": base.max_proprio_dim,
    }


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _base_fingerprint(root):
    weights, index = _base_weight_files(root)
    files = [root / "config.json", *weights]
    if index is not None:
        files.append(root / "model.safetensors.index.json")
    return {file.name: _sha256(file) for file in files}


def _expert_config(base_config):
    return {
        key: base_config[key] for key in (
            "expert_hidden_size", "expert_num_heads", "expert_mlp_ratio", "expert_dropout",
            "num_domains", "soft_prompt_length", "num_actions", "dim_time", "prediction_type",
        )
    }


def save_delta_checkpoint(model, path, *, dtype=None) -> Path:
    """Atomically publish a new directory with only failure-expert parameters."""
    base = model.base_checkpoint_path
    if base is None or model.base_fingerprint is None or model.base_config_snapshot is None:
        raise ValueError("Load the AFIL policy from a verified base checkpoint before saving a delta.")
    output = Path(path).expanduser().resolve()
    if output.is_relative_to(base):
        raise ValueError("Choose a delta output outside the original model directory.")
    if output.exists():
        raise FileExistsError(output)
    failure = model._require_failure_expert()
    base_config = model.base_config_snapshot
    manifest = {
        "format_version": FORMAT_VERSION,
        "base_checkpoint": str(base),
        "base_fingerprint": model.base_fingerprint,
        "base_config": base_config,
        "expert_config": _expert_config(base_config),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".afil-delta-", dir=output.parent) as staging:
        directory = Path(staging) / "delta"
        directory.mkdir()
        weights = {
            key: value.detach().to(device="cpu", dtype=dtype if value.is_floating_point() else None).contiguous()
            for key, value in failure.state_dict().items()
        }
        save_file(weights, directory / DELTA_WEIGHTS)
        manifest["weights_sha256"] = _sha256(directory / DELTA_WEIGHTS)
        _write_json(directory / "afil_config.json", asdict(model.afil_config))
        _write_json(directory / "manifest.json", manifest)
        if output.exists():
            raise FileExistsError(output)
        directory.rename(output)
    return output


def load_delta_checkpoint(path, *, base_checkpoint=None, dtype="auto"):
    """Validate base identity, restore the frozen base, then strictly load the delta."""
    from .modeling_afil import AFILLambda0

    directory = Path(path)
    manifest = _read_json(directory / "manifest.json")
    if manifest.get("format_version") != FORMAT_VERSION:
        raise ValueError("Unsupported AFIL delta checkpoint format.")
    base = Path(base_checkpoint or manifest["base_checkpoint"]).expanduser().resolve(strict=True)
    config = _read_json(base / "config.json")
    if config != manifest["base_config"] or _expert_config(config) != manifest["expert_config"]:
        raise ValueError("AFIL delta base model configuration does not match.")
    delta_file = directory / DELTA_WEIGHTS
    if _sha256(delta_file) != manifest["weights_sha256"]:
        raise ValueError("AFIL delta weights checksum does not match.")
    afil_config = AFILConfig.from_dict(_read_json(directory / "afil_config.json"))
    model = AFILLambda0.from_base_checkpoint(
        base, dtype=dtype, afil_config=afil_config,
        _expected_fingerprint=manifest["base_fingerprint"],
    )
    expert = model.failure_action_expert
    weights = load_file(delta_file, device="cpu")
    _validate_inventory(
        {k: tuple(v.shape) for k, v in weights.items()},
        {k: tuple(v.shape) for k, v in expert.state_dict().items()},
        "Failure Expert delta",
    )
    expert.load_state_dict(weights, strict=True)
    model.failure_weight_source = str(delta_file.resolve())
    return model
