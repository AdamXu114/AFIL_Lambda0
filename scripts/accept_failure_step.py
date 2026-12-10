#!/usr/bin/env python3
"""Verify one CUDA BF16 update and delta reload on a real HUMANO failure window."""

import argparse
import json
import os
from pathlib import Path
import sys
import time
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from safetensors.torch import load_file

from lambda0.data.domain_handler.registry import get_handler_cls
from lambda0.data.heterogeneous_collator import HeterogeneousActionCollator
from lambda0.models import Lambda0Processor
from lambda0.models.afil_checkpoint import DELTA_WEIGHTS, load_delta_checkpoint, save_delta_checkpoint
from lambda0.models.failure_guidance import GuidanceConfig
from lambda0.models.modeling_afil import AFILLambda0
from lambda0.training.engine import prepare_inputs
from lambda0.training.provenance import file_sha256, git_worktree


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path, value):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        finally:
            stream.close()
        temporary.replace(path)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def choose_window(meta, segment, frame):
    item = meta["datalist"][segment]
    require(item["episode_success"] is False and item["split"] == "train",
            "Choose an exported collection-train failure segment.")
    require(0 <= frame <= item["length"] - 50, "Choose a complete 50-step failure window.")
    handler = get_handler_cls(meta["handler"])(meta, num_views=1)
    require(handler.normalizer is not None, "The exported handler must use checkpoint normalization.")

    def image_tensor(image):
        return torch.from_numpy(np.array(image))

    def sample_at(index):
        return handler.sample_episode(segment, num_actions=50, image_aug=image_tensor,
                                      lang_aug_map=None, sample_index=index)

    sample = sample_at(frame)
    tail = sample_at(item["length"] - 1)
    require(sample["image_input"].shape == (1, 360, 640, 3) and bool(sample["image_mask"].all()),
            "Expected one decoded ego image.")
    require(sample["action"].shape == (50, 78) and sample["proprio"].shape == (46,),
            "Unexpected SONIC/Dex3 action or proprio shape.")
    require(bool(sample["action_valid_mask"].all()) and bool(sample["proprio_valid_mask"].all()),
            "The selected 50-step window must have full supervision.")
    require(int(tail["action_valid_mask"].sum()) == 78 and not bool(tail["action"][1:].any()),
            "The final frame must expose one valid step and zero-pad the tail.")
    require(sample["language_instruction"] == item["tasks"][0], "Unexpected instruction.")
    sample["action_space_id"] = handler.spec.id
    sample["embodiment_id"] = meta["embodiment_id"]
    batch = HeterogeneousActionCollator()([sample])
    require(batch["action"].shape == (1, 50, 184) and batch["proprio"].shape == (1, 138),
            "Unexpected padded Lambda0 shapes.")
    return batch


def inference(model, inputs, seed, guidance):
    generator = torch.Generator(device=inputs["proprio"].device).manual_seed(seed)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        actions, diagnostics = model.generate_actions_afil(
            **inputs, steps=2, generator=generator, guidance=guidance,
        )
    require(actions.shape == (1, 50, 78) and bool(actions.isfinite().all()),
            "CUDA inference returned invalid actions.")
    return actions.cpu(), [{key: value.tolist() if torch.is_tensor(value) else value
                            for key, value in step.items()} for step in diagnostics]


def train_step(model, inputs, seed, learning_rate):
    model.train()
    expert = model.failure_action_expert
    expert.float()
    trainable = list(model.trainable_parameters())
    require({id(p) for p in trainable} == {id(p) for p in model.parameters() if p.requires_grad},
            "Unexpected trainable parameters outside the Failure Expert.")
    # Normal optimizer and in-place updates increment these counters.
    frozen = [(p, p._version) for p in model.parameters() if not p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=0.0, foreach=False)
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        losses = model.forward_failure(**inputs, noise_seed=seed)
    loss = losses["loss"]
    require(bool(loss.isfinite()), "Non-finite Failure Expert loss.")
    loss.backward()
    gradient_norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
    require(float(gradient_norm) > 0 and all(p.grad is None and p._version == v for p, v in frozen),
            "Expected nonzero Failure Expert gradients and no frozen gradients/mutation.")
    optimizer.step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    require(all(p._version == v for p, v in frozen), "Optimizer changed a frozen parameter.")
    del optimizer
    expert.zero_grad(set_to_none=True)
    expert.bfloat16()
    changed_tensors = sum(
        not torch.equal(success, failure)
        for success, failure in zip(model.action_expert.parameters(), expert.parameters(), strict=True)
    )
    require(changed_tensors > 0 and all(bool(p.isfinite().all()) for p in expert.parameters()),
            "The deployable BF16 expert must have finite weights and retain an update.")
    return {
        "losses": {key: float(value) for key, value in losses.items()},
        "gradient_norm_before_clip": float(gradient_norm), "gradient_clip": 1.0,
        "changed_failure_tensors_bf16": changed_tensors, "frozen_parameter_tensors": len(frozen),
        "step_seconds": elapsed, "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True, help="Exported Lambda0 train metadata")
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--segment", type=int, default=0)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    args = parser.parse_args()

    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA BF16 is required.")
    require(args.segment >= 0 and 0 < args.learning_rate < 1, "Invalid segment or learning rate.")
    meta = read_json(args.metadata)
    export = read_json(Path(meta["root_path"]) / "meta/rollout_export.json")
    require(export["outcome_filter"] == "failure" and export["max_image_age_s"] is None,
            "Expected a failure-only export using the default one-token age threshold.")
    item = meta["datalist"][args.segment]
    source = next((episode for batch in read_json(args.split_manifest)["batches"]
                   if batch["rollout_root"] == export["source_rollout_dir"]
                   for episode in batch["episodes"]
                   if episode["episode_uid"] == item["source_episode_uid"]), None)
    require(source is not None and source["partition"] == "collection-train"
            and source["termination_reason"] == item["termination_reason"] != "success",
            "The failure segment must match a registered training rollout.")
    episode_file = Path(source["episode_metadata"])
    require(file_sha256(episode_file) == source["metadata_sha256"], "Rollout metadata changed.")
    require(read_json(episode_file)["evaluation_config"]["camera_render_hz"] == 50,
            "Expected a rollout captured with the independent 50 Hz camera.")
    normalization = Path(meta["normalization_path"])
    require(file_sha256(normalization) == meta["normalization_identity"] == source["normalization_sha256"],
            "Export and source normalization fingerprints differ.")
    batch = choose_window(meta, args.segment, args.frame)
    args.output.mkdir(parents=True, exist_ok=False)
    atomic_json(args.output / "inputs.json", {
        "seed": args.seed, "optimizer": "AdamW", "learning_rate": args.learning_rate,
        "training_precision": "CUDA BF16 autocast with FP32 Failure Expert and AdamW state",
        "delta_precision": "BF16", "batch_size": 1, "optimizer_steps": 1,
        "source": source, "export_metadata": str(args.metadata.resolve()),
        "export_metadata_sha256": file_sha256(args.metadata),
        "split_manifest": str(args.split_manifest.resolve()),
        "split_manifest_sha256": file_sha256(args.split_manifest),
        "segment": args.segment, "frame": args.frame, "learning_horizon": 50,
        "normalization_sha256": file_sha256(normalization),
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
        "repositories": {"AFIL_Lambda0": git_worktree(Path(__file__).resolve().parents[1])},
    })

    torch.manual_seed(args.seed)
    device = torch.device("cuda:0")
    model = AFILLambda0.from_base_checkpoint(args.base, dtype=torch.bfloat16).to(device)
    processor = Lambda0Processor.from_pretrained(args.base, local_files_only=True)
    inputs = prepare_inputs(batch, processor, device, model)
    inference_inputs = {key: value for key, value in inputs.items() if key not in {"action", "action_valid_mask"}}
    off = GuidanceConfig(return_diagnostics=True)
    adaptive = GuidanceConfig(mode="adaptive_subtraction", alpha=1.0, return_diagnostics=True)
    base_actions, _ = inference(model, inference_inputs, args.seed, off)
    warm_actions, warm_diagnostics = inference(model, inference_inputs, args.seed, adaptive)
    require(torch.equal(base_actions, warm_actions)
            and all(step["guidance_coefficient"] == [0.0] for step in warm_diagnostics),
            "Warm-start adaptive guidance must reproduce the baseline.")
    torch.cuda.reset_peak_memory_stats()
    metrics = train_step(model, inputs, args.seed, args.learning_rate)
    guided, diagnostics = inference(model, inference_inputs, args.seed, adaptive)
    delta = save_delta_checkpoint(model, args.output / "delta")
    del model
    reloaded = load_delta_checkpoint(delta, base_checkpoint=args.base, dtype=torch.bfloat16)
    expected = load_file(delta / DELTA_WEIGHTS, device="cpu")
    require(all(torch.equal(value, expected[name])
                for name, value in reloaded.failure_action_expert.state_dict().items()),
            "Delta reload did not recover the saved Failure Expert exactly.")
    reloaded.to(device)
    reload_base, _ = inference(reloaded, inference_inputs, args.seed, off)
    reload_guided, reload_diagnostics = inference(reloaded, inference_inputs, args.seed, adaptive)
    require(torch.equal(base_actions, reload_base), "Guidance-disabled output changed.")
    require(torch.equal(guided, reload_guided) and diagnostics == reload_diagnostics,
            "Reload did not reproduce guided inference and diagnostics.")
    atomic_json(args.output / "result.json", {
        **metrics, "warm_start_diagnostics": warm_diagnostics, "trained_diagnostics": diagnostics,
        "guidance_max_abs_action_delta": float((guided.float() - base_actions.float()).abs().max()),
        "delta_reload_exact": True, "baseline_inference_exact": True, "guided_inference_exact": True,
        "base_checkpoint": reloaded.get_trainable_parameter_summary(),
    })
    print(f"CUDA BF16 failure-step acceptance passed. Results: {args.output / 'result.json'}")


if __name__ == "__main__":
    main()
