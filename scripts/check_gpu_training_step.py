"""Phase 3 gate: one real rollout batch through AFIL forward/backward/optimizer.

Runs the exact training path (InfiniteDataReader -> HeterogeneousActionCollator ->
Lambda0Processor -> AFILLambda0.forward_failure) on a LeRobot export produced by
HUMANO's ``export_rollouts_lerobot.py``.

The exported metadata may name ``humano.rollout.lambda0_dataset:RolloutHumanoEpisodeHandler``.
The handler registry resolves that legacy identifier to AFIL's vendored implementation,
so the HUMANO source tree does not need to be on PYTHONPATH:

    ./scripts/afil_python.sh scripts/check_gpu_training_step.py \
        --metas <export>/lambda0/train \
        --checkpoint checkpoints/lambda0-humano100-100k \
        --output-dir runs/phase3-gate

Checks, in order:
  1. batch shapes and masks from the real dataset
  2. frozen VLM / success expert stay bit-identical after the step
  3. only the Failure Expert receives gradients and changes
  4. loss and gradients are finite
  5. delta checkpoint saves, reloads, and reproduces the failure expert exactly
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


def describe_batch(batch):
    described = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            described[key] = list(value.shape)
        elif isinstance(value, list) and value and isinstance(value[0], torch.Tensor):
            described[key] = [list(item.shape) for item in value]
        else:
            described[key] = value
    return described


def fingerprint(parameters):
    """Cheap deterministic digest of a parameter tuple."""
    if not parameters:
        return 0.0
    accumulator = torch.zeros(1, dtype=torch.float64, device=parameters[0].device)
    with torch.no_grad():
        for parameter in parameters:
            data = parameter.detach().to(torch.float32).double()
            accumulator += data.sum() + (data * data).sum() * 1e-3
    return float(accumulator.item())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metas", required=True, type=Path, help="dir holding lambda0/{train,validation}/*.json")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--num-actions", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float32"))
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--noise-samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-save", action="store_true", help="skip delta save/reload")
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    from lambda0.data import create_dataloader
    from lambda0.models import Lambda0Processor
    from lambda0.models.afil_checkpoint import load_delta_checkpoint, save_delta_checkpoint
    from lambda0.models.modeling_afil import AFILLambda0
    from lambda0.training.engine import prepare_inputs

    print(f"[1/7] building dataloader from {args.metas}", flush=True)
    loader = create_dataloader(
        batch_size=args.batch_size,
        metas_path=str(args.metas),
        num_actions=args.num_actions,
        training=True,
        num_workers=0,
        sampling_seed=args.seed,
    )
    batch = next(iter(loader))
    print("      batch:", json.dumps(describe_batch(batch), default=str), flush=True)
    print(
        "      action_valid_mask: "
        f"{int(batch['action_valid_mask'].sum())}/{batch['action_valid_mask'].numel()}",
        flush=True,
    )

    print(f"[2/7] loading AFIL from {args.checkpoint} ({args.dtype})", flush=True)
    model = AFILLambda0.from_base_checkpoint(args.checkpoint, dtype=dtype)
    model = model.to(device)
    summary = model.get_trainable_parameter_summary()
    print(
        "      params: total=%.2fB trainable=%.2fM (%.3f%%) warm_start=%s"
        % (
            summary["total"] / 1e9,
            summary["trainable"] / 1e6,
            100 * summary["trainable_ratio"],
            summary["warm_start_verified"],
        ),
        flush=True,
    )

    print("[3/7] preparing model inputs", flush=True)
    processor = Lambda0Processor.from_pretrained(str(args.checkpoint))
    inputs = prepare_inputs(batch, processor, device, model)
    # Lambda0 loads BF16 weights; floating inputs must match or Linear raises.
    cast = 0
    for key, value in inputs.items():
        if isinstance(value, torch.Tensor) and value.is_floating_point() and value.dtype != dtype:
            inputs[key] = value.to(dtype)
            cast += 1
    print(f"      input keys: {sorted(inputs)} | cast {cast} float tensors to {args.dtype}", flush=True)

    frozen = {
        "vlm": tuple(model.vlm.parameters()),
        "success_expert": tuple(model.action_expert.parameters()),
        "action_space": tuple(model.action_space.parameters()),
    }
    before_frozen = {name: fingerprint(params) for name, params in frozen.items()}
    failure_before = fingerprint(tuple(model.failure_action_expert.parameters()))

    print("[4/7] forward_failure", flush=True)
    model.train()
    loss_dict = model(
        **inputs,
        rtc_max_delay=0,
        action_expert_noise_samples=args.noise_samples,
    )
    loss = loss_dict["loss"] if "loss" in loss_dict else sum(loss_dict.values())
    print(f"      loss={loss.item():.6f} keys={sorted(loss_dict)}", flush=True)
    if not torch.isfinite(loss):
        raise SystemExit("loss is not finite")

    print("[5/7] backward + optimizer step", flush=True)
    loss.backward()
    trainable = [p for p in model.trainable_parameters()]
    grads = [p.grad for p in trainable if p.grad is not None]
    nonzero = sum(1 for g in grads if g.abs().sum() > 0)
    finite = all(torch.isfinite(g).all() for g in grads)
    print(
        f"      trainable tensors={len(trainable)} with_grad={len(grads)} "
        f"nonzero={nonzero} finite={finite}",
        flush=True,
    )
    if not grads or nonzero == 0 or not finite:
        raise SystemExit("failure expert did not receive usable gradients")
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=args.learning_rate)
    optimizer.step()

    print("[6/7] freeze and update checks", flush=True)
    after_frozen = {name: fingerprint(params) for name, params in frozen.items()}
    failure_after = fingerprint(tuple(model.failure_action_expert.parameters()))
    for name, value in before_frozen.items():
        print(f"      {name}: unchanged={value == after_frozen[name]}", flush=True)
        if value != after_frozen[name]:
            raise SystemExit(f"frozen module {name} changed after the optimizer step")
    print(f"      failure_expert: changed={failure_before != failure_after}", flush=True)
    if failure_before == failure_after:
        raise SystemExit("failure expert did not update")

    if args.no_save:
        print("[7/7] delta save skipped", flush=True)
        return 0

    print("[7/7] delta checkpoint save/reload", flush=True)
    delta_dir = args.output_dir / "delta"
    if delta_dir.exists():
        import shutil

        shutil.rmtree(delta_dir)
    path = save_delta_checkpoint(model, delta_dir)
    print(f"      saved {path}", flush=True)
    reloaded = load_delta_checkpoint(delta_dir, base_checkpoint=args.checkpoint, dtype=dtype)
    reloaded = reloaded.to(device)
    reloaded_fp = fingerprint(tuple(reloaded.failure_action_expert.parameters()))
    print(
        f"      reloaded failure expert matches: {reloaded_fp == failure_after}",
        flush=True,
    )
    if reloaded_fp != failure_after:
        raise SystemExit("delta reload did not reproduce the trained failure expert")

    report = {
        "metas": str(args.metas),
        "checkpoint": str(args.checkpoint),
        "batch_size": args.batch_size,
        "dtype": args.dtype,
        "loss": loss.item(),
        "trainable_params": summary["trainable"],
        "trainable_tensors_with_grad": len(grads),
        "nonzero_grad_tensors": nonzero,
        "frozen_unchanged": {name: before_frozen[name] == after_frozen[name] for name in frozen},
        "failure_expert_changed": failure_before != failure_after,
        "delta_reload_matches": True,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    (args.output_dir / "gate_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
