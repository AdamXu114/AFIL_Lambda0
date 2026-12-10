"""Train one Lambda0 action expert on an outcome-filtered HUMANO rollout export."""

import argparse
import hashlib
import json
import math
import random
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch

from lambda0.data.domain_handler.registry import get_handler_cls, resolve_handler_reference
from lambda0.data.heterogeneous_collator import HeterogeneousActionCollator
from lambda0.models import Lambda0, Lambda0Processor
from lambda0.models.afil_checkpoint import load_delta_checkpoint, save_delta_checkpoint
from lambda0.models.modeling_afil import AFILLambda0
from lambda0.runtime.paths import metadata_paths
from lambda0.training.engine import prepare_inputs
from lambda0.training.provenance import git_worktree


def check(condition, message):
    if not condition:
        raise ValueError(message)


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tensor_hash(tensor):
    # View BF16 as bytes to hash the exact stored representation.
    raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    return hashlib.sha256(raw.numpy()).hexdigest()


def state_hashes(model):
    return {name: tensor_hash(value) for name, value in model.state_dict().items()}


def load_model(base, head):
    if head == "failure":
        return AFILLambda0.from_base_checkpoint(base, dtype=torch.bfloat16)
    model, issues = Lambda0.from_pretrained(
        base, dtype=torch.bfloat16, local_files_only=True, output_loading_info=True,
    )
    check(not any(issues.values()), f"Non-strict base load: {issues}")
    model.requires_grad_(False)
    model.freeze_vlm_backbone()
    model.action_expert.requires_grad_(True)
    return model


def rollout_samples(metas, base, head, dataset_root=None):
    sources, handlers, samples = [], [], []
    seen_segments = set()
    for path in sorted(metas.glob("*.json")):
        meta = metadata_paths(json.loads(path.read_text()), path)
        if dataset_root is not None:
            meta["root_path"] = str(dataset_root)
            meta["normalization_path"] = str(
                dataset_root / "meta/normalization" / Path(meta["normalization_path"]).name
            )
        check(meta["episode_count"] == len(meta["datalist"]), f"Episode count mismatch: {path}")
        norm = Path(meta["normalization_path"])
        expected = base / "data_bundle/stats" / norm.name
        check(file_hash(norm) == meta["normalization_identity"] == file_hash(expected),
              f"Normalization differs from the base checkpoint: {norm}")
        handler_reference = resolve_handler_reference(meta["handler"])
        handler = get_handler_cls(handler_reference)(meta, num_views=1)
        handler_index = len(handlers)
        handlers.append((handler, meta["embodiment_id"]))
        sources.append({"path": str(path.resolve()), "sha256": file_hash(path),
                        "normalization_sha256": meta["normalization_identity"],
                        "handler": meta["handler"], "resolved_handler": handler_reference})
        for index, row in enumerate(meta["datalist"]):
            check(row["episode_success"] is (head == "success") and row["split"] == "train"
                  and row["source_partition"] == "collection-train", f"Unexpected outcome or split: {row}")
            identity = (row["source_episode_uid"], row["first_action_index"])
            check(identity not in seen_segments, f"Duplicate training segment: {identity}")
            seen_segments.add(identity)
            check(row["length"] >= 50, f"Expected a complete 50-step window: {identity}")
            samples.append((handler_index, index, row))
    check(bool(samples), f"No rollout samples in {metas}")
    return sources, handlers, samples


def save_success(model, processor, base, output):
    with TemporaryDirectory(dir=output.parent, prefix=".success-checkpoint-") as temporary:
        staging = Path(temporary) / "checkpoint"
        model.save_pretrained(staging, safe_serialization=True)
        processor.save_pretrained(staging)
        shutil.copytree(base / "data_bundle", staging / "data_bundle")
        staging.rename(output)
    return output


def train_failure_steps(args, base, output, sources, handlers):
    from lambda0.training.engine import _write_json_atomic, get_args_parser, resolve_resume_checkpoint, run_training

    check(args.head == "failure", "--steps currently supports --head failure")
    check(args.steps > 0 and args.gradient_accumulation_steps > 0 and args.num_workers >= 0
          and args.warmup_steps >= 0 and args.save_interval > 0 and args.noise_samples > 0,
          "Invalid step-based training settings")
    check(args.resume != "none" or not output.exists(), "Use a fresh output directory for a new run")
    resume_checkpoint = resolve_resume_checkpoint(output, args.resume)
    if args.resume == "auto":
        check(resume_checkpoint is not None, "No last checkpoint to resume; start in a fresh output directory")
    model = load_model(base, args.head)
    model.failure_action_expert.float()
    processor = Lambda0Processor.from_pretrained(base, local_files_only=True)
    output.mkdir(parents=True, exist_ok=True)
    metadata_dir = output / "rollout_metas"
    metadata_dir.mkdir(exist_ok=True)
    manifest = {
        "base_fingerprint": model.base_fingerprint, "datasets": sources, "seed": args.seed,
        "batch_size": args.batch_size, "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "num_workers": args.num_workers, "learning_rate": args.learning_rate,
        "warmup_steps": args.warmup_steps, "noise_samples": args.noise_samples,
        "cosine": args.cosine, "cosine_total_steps": args.steps if args.cosine else None,
    }
    manifest_file = output / "rollout_inputs.json"
    manifests = [manifest_file] if manifest_file.exists() else []
    if resume_checkpoint is not None:
        manifests.append(resume_checkpoint.parent / "rollout_inputs.json")
        prior_step = json.loads((resume_checkpoint / "state.json").read_text())["global_step"]
        check(args.steps >= prior_step, f"--steps must be at least the checkpoint step ({prior_step})")
    for existing in manifests:
        check(existing.is_file() and json.loads(existing.read_text())["training"] == manifest,
              f"Resume requires matching base, metadata and sampling/optimizer settings: {existing}")
    if not manifest_file.exists():
        segments = [row for handler, _ in handlers for row in handler.meta["datalist"]]
        _write_json_atomic(manifest_file, {
            "training": manifest, "repository": git_worktree(Path(__file__).resolve().parents[3]),
            "outcomes": dict(Counter(row["termination_reason"] for row in segments)),
            "floor_plans": dict(Counter(row.get("floor_plan") or "unknown" for row in segments)),
            "complete_windows": sum(max(0, row["length"] - 49) for row in segments),
        })
    expected_names = {f"{index}.json" for index in range(len(handlers))}
    unexpected = {path.name for path in metadata_dir.glob("*.json")} - expected_names
    check(not unexpected, f"Unexpected cached rollout indices: {sorted(unexpected)}")
    for index, (handler, _) in enumerate(handlers):
        metadata = handler.meta
        target = metadata_dir / f"{index}.json"
        if target.exists():
            check(json.loads(target.read_text()) == metadata, f"Resolved metadata changed: {target}")
        else:
            _write_json_atomic(target, metadata)
    settings = get_args_parser().parse_args([
        "--models", str(base), "--train_metas_path", str(metadata_dir), "--output_dir", str(output),
    ])
    settings.afil_failure_only = True
    settings.iters = args.steps
    settings.batch_size = args.batch_size
    settings.gradient_accumulation_steps = args.gradient_accumulation_steps
    settings.num_workers = args.num_workers
    settings.seed = args.seed
    settings.learning_rate = args.learning_rate
    settings.new_module_warmup_steps = args.warmup_steps
    settings.use_cosine_decay = args.cosine
    settings.log_interval = min(20, args.steps)
    settings.save_interval = args.save_interval
    settings.action_expert_noise_samples = args.noise_samples
    settings.ema_decay = 0.0
    settings.resume_from_checkpoint = args.resume
    settings.num_actions = model.num_actions
    settings.state_conditioning_mode = model.config.state_conditioning_mode
    settings.state_discrete_bins = model.config.state_discrete_bins
    settings.use_proprio = model.use_proprio
    run_training(settings, model, processor, tracker_name="AFIL-Failure")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", required=True, choices=("failure", "success"))
    parser.add_argument("--metas", required=True, type=Path)
    parser.add_argument("--dataset-root", type=Path,
                        help="Relocated LeRobot directory containing data, videos and meta/normalization")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument("--epochs", type=int, default=1, help="One complete window per segment per epoch")
    duration.add_argument("--steps", type=int, help="Native Lambda0 optimizer steps with IID sampling")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--cosine", action="store_true")
    parser.add_argument("--save-interval", type=int, default=500)
    parser.add_argument("--noise-samples", type=int, default=4)
    parser.add_argument("--resume", default="none", help="Step-based mode: none, auto, or checkpoint path")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    args = parser.parse_args(argv)
    if args.steps is None and args.resume != "none":
        parser.error("--resume requires --steps")
    check(args.epochs > 0 and args.batch_size > 0 and args.seed >= 0 and
          math.isfinite(args.learning_rate) and args.learning_rate > 0, "Invalid training settings")
    check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA BF16 is required")
    base = args.checkpoint.resolve(strict=True)
    output = args.output_dir.resolve()
    check(not output.is_relative_to(base), "Choose an output outside the base checkpoint")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    dataset_root = args.dataset_root.resolve(strict=True) if args.dataset_root is not None else None
    sources, handlers, samples = rollout_samples(args.metas, base, args.head, dataset_root)
    if args.steps is not None:
        return train_failure_steps(args, base, output, sources, handlers)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (output / "inputs.json").write_text(json.dumps({
        "head": args.head, "base_checkpoint": str(base), "datasets": sources,
        "dataset_root_override": str(dataset_root) if dataset_root is not None else None,
        "epochs": args.epochs, "batch_size": args.batch_size, "seed": args.seed,
        "learning_rate": args.learning_rate, "precision": "BF16 autocast, FP32 expert and AdamW state, BF16 export",
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
        "repositories": {"AFIL_Lambda0": git_worktree(Path(__file__).resolve().parents[3])},
    }, indent=2) + "\n")

    device = torch.device("cuda:0")
    model = load_model(base, args.head).to(device)
    expert = model.failure_action_expert if args.head == "failure" else model.action_expert
    prefix = "failure_action_expert." if args.head == "failure" else "action_expert."
    initial = state_hashes(model)
    expert.float()
    trainable = list(expert.parameters())
    selected = {name for name, param in model.named_parameters() if param.requires_grad}
    check(bool(selected) and selected == {name for name, _ in model.named_parameters() if name.startswith(prefix)},
          "Unexpected trainable parameter inventory")
    frozen = [(param, param._version) for param in model.parameters() if not param.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=0.0, foreach=False)
    processor = Lambda0Processor.from_pretrained(base, local_files_only=True)
    collate = HeterogeneousActionCollator()
    model.train()
    model.action_space.eval()
    losses, norms, coverage = [], [], Counter()
    count = 0
    started = time.perf_counter()

    def image_tensor(image):
        return torch.from_numpy(np.array(image))

    with (output / "steps.jsonl").open("w", buffering=1) as log:
        for epoch in range(args.epochs):
            rng.shuffle(samples)
            for start in range(0, len(samples), args.batch_size):
                batch = []
                provenance = []
                for handler_index, index, row in samples[start:start + args.batch_size]:
                    handler, embodiment = handlers[handler_index]
                    window = rng.randrange(row["length"] - 49)
                    sample = handler.sample_episode(index, num_actions=50, image_aug=image_tensor,
                                                    lang_aug_map=None, sample_index=window)
                    check(sample["image_input"].shape == (1, 360, 640, 3)
                          and sample["action"].shape == (50, 78) and sample["action_valid_mask"].all()
                          and sample["proprio"].shape == (46,) and sample["proprio_valid_mask"].all()
                          and handler.spec.id == embodiment == 5, "Invalid HUMANO window")
                    sample.update(action_space_id=handler.spec.id, embodiment_id=embodiment)
                    batch.append(sample)
                    coverage[row["source_episode_uid"]] += 1
                    provenance.append({"episode_uid": row["source_episode_uid"],
                                       "episode_index": row["episode_index"], "window_start": window})
                inputs = prepare_inputs(collate(batch), processor, device, model)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(**inputs, noise_seed=args.seed + count)["loss"]
                check(bool(loss.isfinite()), "Non-finite loss")
                loss.backward()
                norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True))
                check(norm > 0 and all(p.grad is None and p._version == version for p, version in frozen),
                      "Expected nonzero expert gradients and no frozen gradients or mutation")
                optimizer.step()
                losses.append(float(loss.detach()))
                norms.append(norm)
                count += 1
                log.write(json.dumps({"step": count, "epoch": epoch + 1, "loss": losses[-1],
                                      "grad_norm_before_clip": norm, "samples": provenance}) + "\n")
                if count == 1 or count % 10 == 0:
                    print(f"{args.head} step {count}: loss={losses[-1]:.6f}", flush=True)
    optimizer.zero_grad(set_to_none=True)
    del optimizer
    expert.bfloat16()
    trained = state_hashes(model)
    check(trained.keys() == initial.keys(), "Model state inventory changed")
    changed = {name for name in trained if trained[name] != initial[name]}
    check(bool(changed) and changed <= selected, "Unexpected BF16 parameter update scope")
    if args.head == "failure":
        checkpoint = save_delta_checkpoint(model, output / "delta")
    else:
        checkpoint = save_success(model, processor, base, output / "checkpoint")
    del model, expert, trainable, frozen, loss, inputs
    if args.head == "failure":
        reloaded = load_delta_checkpoint(checkpoint, base_checkpoint=base, dtype=torch.bfloat16)
    else:
        reloaded = load_model(checkpoint, "success")
        Lambda0Processor.from_pretrained(checkpoint, local_files_only=True)
    check(state_hashes(reloaded) == trained, "Checkpoint reload did not reproduce the trained model")
    check(sum(coverage.values()) == len(samples) * args.epochs, "Training coverage mismatch")
    result = {
        "head": args.head, "checkpoint": str(checkpoint), "optimizer_steps": count,
        "segments": len(samples), "unique_episodes_seen": len(coverage), "windows_seen": sum(coverage.values()),
        "first_loss": losses[0], "last_loss": losses[-1], "loss_mean": sum(losses) / count,
        "gradient_norm_min": min(norms), "gradient_norm_max": max(norms),
        "trainable_parameter_tensors": len(selected), "changed_parameter_tensors": len(changed),
        "trainable_parameters": sum(p.numel() for name, p in reloaded.named_parameters() if name in selected),
        "frozen_state_unchanged": True, "checkpoint_reload_exact": True,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "elapsed_seconds": time.perf_counter() - started,
    }
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
