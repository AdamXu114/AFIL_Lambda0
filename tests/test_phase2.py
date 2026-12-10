"""CPU integration tests for AFIL using the real Lambda0 modules at reduced width."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from transformers import Qwen3_5Config

from lambda0.data.heterogeneous_collator import HeterogeneousActionCollator
from lambda0.data.normalization import DatasetNormalizer
from lambda0.models.afil_checkpoint import (
    DELTA_WEIGHTS, inspect_base_checkpoint, load_delta_checkpoint, save_delta_checkpoint,
)
from lambda0.models.afil_configuration import AFILConfig
from lambda0.models.configuration_lambda0 import LAMBDA0_VARIANTS, Lambda0Config
from lambda0.models.failure_guidance import GuidanceConfig, guide_velocity
from lambda0.models.modeling_afil import AFILLambda0
from lambda0.models.modeling_lambda0 import Lambda0

ROOT = Path(__file__).resolve().parents[1]
TINY_VARIANT = {"vlm_hidden_size": 32, "num_hidden_layers": 2, "model_id": "tiny-fixture",
                "expert_hidden_size": 16, "expert_num_heads": 2}
TOKEN_INIT_SEED = 314159


def tiny_config():
    vlm_config = Qwen3_5Config(
        text_config={
            "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "vocab_size": 64,
            "layer_types": ["full_attention", "full_attention"],
        },
        vision_config={
            "depth": 1, "hidden_size": 16, "intermediate_size": 32, "num_heads": 2,
            "patch_size": 2, "out_hidden_size": 32, "num_position_embeddings": 16,
        },
        image_token_id=55, video_token_id=56, vision_start_token_id=57, vision_end_token_id=58,
    )
    return Lambda0Config(
        qwen_config=vlm_config, expert_hidden_size=16, expert_num_heads=2,
        soft_prompt_length=2, dim_time=8, num_domains=6, expert_dropout=0.0,
    )


def observations(batch_size=2, dtype=torch.float32):
    pixels = torch.linspace(-1, 1, batch_size * 4 * 24, dtype=dtype).reshape(-1, 24)
    return {
        "input_ids": torch.tensor([[57, 55, 58, 4, 9]]).repeat(batch_size, 1),
        "attention_mask": torch.ones(batch_size, 5, dtype=torch.long),
        "pixel_values": pixels,
        "image_grid_thw": torch.tensor([[1, 2, 2]]).repeat(batch_size, 1),
        "mm_token_type_ids": torch.tensor([[0, 1, 0, 0, 0]]).repeat(batch_size, 1),
        "proprio": torch.zeros(batch_size, 138, dtype=dtype),
        "action_space_id": torch.full((batch_size,), 5),
        "embodiment_id": torch.full((batch_size,), 5),
    }


def flow_inputs():
    inputs = observations()
    action = torch.Generator().manual_seed(456)
    values = torch.randn(2, 50, 184, generator=action)
    noise = torch.randn(2, 50, 184, generator=action)
    mask = torch.zeros(2, 50, 184, dtype=torch.bool)
    mask[0, :7, :78] = True
    mask[1, :11, :78] = True
    mask[1, :11, 22] = False
    return {**inputs, "action": values, "action_valid_mask": mask, "flow_noise": noise,
            "flow_timestep": torch.tensor([0.2, 0.8])}


def generate(model, obs, **options):
    return model(**obs, steps=3, generator=torch.Generator().manual_seed(TOKEN_INIT_SEED), **options)


class RuntimeImports(unittest.TestCase):
    def test_launcher_resolves_project_modules_from_another_directory(self):
        code = (
            "import importlib.util,json,lambda0; "
            "print(json.dumps([lambda0.__file__, *[importlib.util.find_spec(name).origin for name in "
            "('lambda0.models.modeling_lambda0','lambda0.data.domain_handler.humano',"
            "'lambda0.training.engine','lambda0.inference.server')]]))"
        )
        with TemporaryDirectory() as scratch:
            modules = json.loads(subprocess.check_output(
                [str(ROOT / "scripts/afil_python.sh"), "-c", code], text=True, cwd=scratch,
                env={**os.environ, "LAMBDA_PYTHON": sys.executable},
            ))
        for path in modules:
            self.assertTrue(Path(path).resolve().is_relative_to(ROOT / "src/openlambda"))


class GuidanceTests(unittest.TestCase):
    def test_fixed_subtraction_and_contrastive_formulas(self):
        success = torch.tensor([[[2., 3.], [0., 4.]]])
        failure = torch.tensor([[[1., 5.], [-1., 2.]]])
        mask = torch.ones_like(success, dtype=torch.bool)
        for mode, expected in (
            ("fixed_subtraction", success - .5 * failure),
            ("contrastive", success + .5 * (success - failure)),
        ):
            value, stats = guide_velocity(success, failure, mask, GuidanceConfig(mode, fixed_lambda=.5))
            torch.testing.assert_close(value, expected, rtol=0, atol=0)
            self.assertIsNone(stats)

    def test_adaptive_cosine_per_sample_and_empty_fallback(self):
        success = torch.tensor([[1., 0.]]).repeat(5, 1)[:, None, :]
        failure = torch.tensor([[4., 0.], [0., 6.], [-7., 0.], [0., 0.], [1., 0.]])[:, None, :]
        mask = torch.ones_like(success, dtype=torch.bool)
        mask[-1] = False
        value, stats = guide_velocity(
            success, failure, mask, GuidanceConfig("adaptive_subtraction", alpha=.5, return_diagnostics=True),
        )
        torch.testing.assert_close(stats["guidance_coefficient"], torch.tensor([0., .5, 1., 0., 0.]))
        torch.testing.assert_close(stats["cosine_similarity"], torch.tensor([1., 0., -1., 0., 0.]))
        self.assertEqual(stats["cosine_defined"].tolist(), [True, True, True, False, False])
        self.assertTrue(torch.isfinite(value).all())

    def test_masked_elements_and_nonfinite_validation(self):
        success = torch.ones(2, 50, 184, dtype=torch.bfloat16)
        failure = -success
        mask = torch.zeros_like(success, dtype=torch.bool)
        mask[:, 2:6, :78] = True
        config = GuidanceConfig("adaptive_subtraction", alpha=.5, return_diagnostics=True)
        baseline, stats = guide_velocity(success, failure, mask, config)
        contaminated = failure.masked_fill(~mask, float("nan"))
        value, masked_stats = guide_velocity(success, contaminated, mask, config)
        torch.testing.assert_close(baseline, value, rtol=0, atol=0)
        torch.testing.assert_close(stats["guidance_coefficient"], masked_stats["guidance_coefficient"])
        torch.testing.assert_close(value[~mask], success[~mask], rtol=0, atol=0)
        self.assertEqual(value.dtype, torch.bfloat16)
        contaminated[0, 2, 0] = float("inf")
        with self.assertRaisesRegex(ValueError, "Non-finite velocity"):
            guide_velocity(success, contaminated, mask, config)
        for bad in (-1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                GuidanceConfig("adaptive_subtraction", alpha=bad)


class TinyModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        settings = patch.dict(LAMBDA0_VARIANTS, {"tiny": TINY_VARIANT})
        settings.start()
        cls.addClassCleanup(settings.stop)
        directory = TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.root = Path(directory.name)
        cls.base_dir = cls.root / "base"
        torch.manual_seed(414)
        cls.baseline = Lambda0(tiny_config())
        with torch.no_grad():
            # A sentinel to distinguish pretrained copying from a fresh expert.
            cls.baseline.action_expert.embodiment_bias.weight[5, 0] = 0.321
        cls.baseline.save_pretrained(cls.base_dir)

    def setUp(self):
        self.model = AFILLambda0.from_base_checkpoint(self.base_dir)

    def test_warm_start_and_independent_storage(self):
        self.assertTrue(self.model.warm_start_verified)
        self.assertAlmostEqual(self.model.action_expert.embodiment_bias.weight[5, 0].item(), .321)
        success, failure = self.model.action_expert, self.model.failure_action_expert
        for original, copied in zip(success.parameters(), failure.parameters(), strict=True):
            torch.testing.assert_close(original, copied, rtol=0, atol=0)
            self.assertNotEqual(original.untyped_storage().data_ptr(), copied.untyped_storage().data_ptr())
        with torch.no_grad():
            failure.embodiment_bias.weight[5, 0] += 1
        torch.testing.assert_close(success.embodiment_bias.weight, self.baseline.action_expert.embodiment_bias.weight)

    def test_freeze_train_mode_and_optimizer_update(self):
        self.model.train()
        self.assertTrue(self.model.failure_action_expert.training)
        self.assertFalse(any(module.training for module in (self.model.vlm, self.model.action_expert, self.model.action_space)))
        allowed = list(self.model.trainable_parameters())
        optimizer = torch.optim.AdamW(allowed, lr=1e-2)
        self.assertEqual({id(p) for p in allowed}, {id(p) for p in self.model.parameters() if p.requires_grad})
        self.assertEqual({id(p) for p in allowed}, {id(p) for g in optimizer.param_groups for p in g["params"]})
        parameter_before = {name: p.detach().clone() for name, p in self.model.named_parameters()}
        with patch.object(self.model.action_expert, "forward", wraps=self.model.action_expert.forward) as success:
            loss = self.model(**flow_inputs())["loss"]
        success.assert_not_called()
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(any(p.grad is not None and torch.count_nonzero(p.grad) for p in allowed))
        optimizer.step()
        changed = False
        for name, parameter in self.model.named_parameters():
            if parameter.requires_grad:
                changed |= not torch.equal(parameter, parameter_before[name])
            else:
                self.assertIsNone(parameter.grad, name)
                torch.testing.assert_close(parameter, parameter_before[name], rtol=0, atol=0)
        self.assertTrue(changed)
        counts = self.model.get_trainable_parameter_summary()
        self.assertEqual(counts["trainable"], counts["failure_expert"])
        self.assertTrue(all(p.requires_grad for p in allowed))

    def test_flow_masks_rtc_prefix_zero_weight_and_full_mask(self):
        inputs = flow_inputs()
        prefix = torch.zeros(2, 50, dtype=torch.bool)
        prefix[:, :2] = True
        inputs["rtc_prefix_mask"] = prefix
        clean = self.model.forward_failure(**inputs)["loss"]
        changed = dict(inputs)
        changed["action"] = inputs["action"].masked_fill(~inputs["action_valid_mask"], float("nan")).requires_grad_()
        changed["flow_noise"] = inputs["flow_noise"].masked_fill(
            ~inputs["action_valid_mask"] | prefix.unsqueeze(-1), float("inf"),
        )
        computed = self.model.forward_failure(**changed)["loss"]
        torch.testing.assert_close(clean, computed, atol=0, rtol=0)
        computed.backward()
        self.assertEqual(changed["action"].grad[~inputs["action_valid_mask"]].count_nonzero().item(), 0)
        self.assertTrue(torch.isfinite(changed["action"].grad).all())
        with self.assertRaisesRegex(ValueError, "without valid action supervision"):
            self.model.forward_failure(**{**inputs, "rtc_prefix_mask": torch.ones_like(prefix)})
        with self.assertRaisesRegex(ValueError, "without valid action supervision"):
            self.model.forward_failure(**{**inputs, "action_valid_mask": torch.zeros_like(inputs["action_valid_mask"])})
        weighted = self.model.forward_failure(**inputs, sample_weight=torch.tensor([1., 0.]))["loss"]
        perturbed = inputs["action"].clone()
        perturbed[1] *= 1000
        one = self.model.forward_failure(**{**inputs, "action": perturbed}, sample_weight=torch.tensor([1., 0.]))["loss"]
        torch.testing.assert_close(weighted, one, atol=0, rtol=0)
        sampled = self.model(**{k: v for k, v in inputs.items() if not k.startswith("flow_") and k != "rtc_prefix_mask"},
                             rtc_max_delay=4, action_expert_noise_samples=2, noise_seed=23)["loss"]
        self.assertTrue(torch.isfinite(sampled))

    def test_disabled_matches_original_sampler_exactly_with_rtc_and_samples(self):
        obs = observations()
        options = {"action_prefix": torch.full((2, 3, 78), .2), "prefix_lengths": torch.tensor([3, 1]), "num_samples": 3}
        expected = generate(self.baseline.generate_actions, obs, **options)
        with patch.object(self.model.failure_action_expert, "forward", side_effect=AssertionError("failure called")):
            original_api = generate(self.model.generate_actions, obs, **options)
            disabled = generate(self.model.generate_actions_afil, obs, **options)
            zero_scale = generate(
                self.model.generate_actions_afil, obs,
                guidance=GuidanceConfig("adaptive_subtraction", alpha=0.0), **options,
            )
        for actual in (original_api, disabled, zero_scale):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_identical_experts_yield_zero_adaptive_correction(self):
        obs = observations()
        expected = generate(self.model.generate_actions, obs)
        result, trace = generate(self.model.generate_actions_afil, obs,
                                 guidance=GuidanceConfig("adaptive_subtraction", alpha=1, return_diagnostics=True))
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        self.assertEqual(len(trace), 3)
        self.assertTrue(all((step["guidance_coefficient"] == 0).all() for step in trace))

    def test_shared_vlm_rtc_timestep_and_padded_sampler_shape(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                self.model.to(dtype=dtype)
                obs = observations(dtype=dtype)
                prefix = torch.full((2, 3, 78), .375, dtype=dtype)
                mask = torch.ones(2, 50, 184, dtype=torch.bool)
                mask[0, -2:] = False
                with (
                    patch.object(self.model, "forward_vlm", wraps=self.model.forward_vlm) as vlm,
                    patch.object(self.model.action_space, "encode", wraps=self.model.action_space.encode) as encoder,
                    patch.object(self.model.action_expert, "forward", wraps=self.model.action_expert.forward) as success,
                    patch.object(self.model.failure_action_expert, "forward", wraps=self.model.failure_action_expert.forward) as failure,
                ):
                    result, trace = generate(
                        self.model.generate_actions_afil, obs, num_samples=2,
                        action_prefix=prefix, prefix_lengths=torch.tensor([3, 1]), guidance_valid_mask=mask,
                        guidance=GuidanceConfig("fixed_subtraction", fixed_lambda=.25, return_diagnostics=True),
                    )
                self.assertEqual(vlm.call_count, 1)
                self.assertEqual((encoder.call_count, success.call_count, failure.call_count), (3, 3, 3))
                for success_call, failure_call, encode_call in zip(
                    success.call_args_list, failure.call_args_list, encoder.call_args_list, strict=True
                ):
                    for key in ("vlm_hidden_states", "vlm_attention_mask", "action_tokens",
                                "action_token_mask", "embodiment_id", "auxiliary_features"):
                        self.assertIs(success_call.kwargs[key], failure_call.kwargs[key])
                    noisy, _, timestep, *_ = encode_call.args
                    self.assertEqual(noisy.shape, (4, 50, 184))
                    self.assertEqual(noisy[..., 78:].count_nonzero().item(), 0)
                    torch.testing.assert_close(noisy[0, :3, :78], prefix[0], rtol=0, atol=0)
                    self.assertEqual(timestep[0, :3].count_nonzero().item(), 0)
                    self.assertEqual(timestep[1, :1].count_nonzero().item(), 0)
                    self.assertTrue(bool((timestep[1, 1:] > 0).all()))
                torch.testing.assert_close(result[0, :3], prefix[0].float(), rtol=0, atol=0)
                torch.testing.assert_close(result[1, :1], prefix[1, :1].float(), rtol=0, atol=0)
                self.assertEqual(result.shape, (2, 50, 78))
                self.assertEqual(result.dtype, torch.float32)  # upstream mean accumulates in FP32
                self.assertEqual(trace[0]["valid_action_count"].tolist(), [45 * 78, 49 * 78] * 2)
        # Mixed action spaces preserve the upstream padded return shape.
        mixed = observations()
        mixed["action_space_id"][1] = 1
        result = generate(self.model.float().generate_actions_afil, mixed)
        self.assertEqual(result.shape, (2, 50, 184))
        self.assertEqual(result[0, :, 78:].count_nonzero().item(), 0)

    def test_adaptive_diagnostics_keep_noise_replicas_separate(self):
        obs = observations()
        def decode_by_sample(hidden, action_space_id):
            values = hidden.new_zeros(hidden.shape[0], 50, 184)
            if decode.call_count % 2:
                values[:, :, 0] = 1
            else:
                values[:, :, 0] = torch.tensor([1., 0., -1., 0.])[:, None]
                values[:, :, 1] = torch.tensor([0., 1., 0., 0.])[:, None]
            return values

        with patch.object(self.model.action_space, "decode", side_effect=decode_by_sample) as decode:
            result, stats = generate(
                self.model.generate_actions_afil, obs, num_samples=2,
                guidance=GuidanceConfig("adaptive_subtraction", alpha=.25, return_diagnostics=True),
            )
        self.assertEqual(result.shape, (2, 50, 78))
        for step in stats:
            torch.testing.assert_close(step["guidance_coefficient"], torch.tensor([0., .25, .5, 0.]))

    def test_sampler_direction_with_constant_velocity(self):
        obs = observations(batch_size=1)
        rng = torch.Generator().manual_seed(TOKEN_INIT_SEED)
        seed_noise = torch.randn(1, 50, 184, generator=rng)[..., :78]

        def decode_constant(hidden, action_space_id):
            values = hidden.new_zeros(hidden.shape[0], 50, 184)
            values[..., :78] = 2 if decode.call_count % 2 else 1
            return values

        with patch.object(self.model.action_space, "decode", side_effect=decode_constant) as decode:
            guided = generate(self.model.generate_actions_afil, obs,
                              guidance=GuidanceConfig("fixed_subtraction", fixed_lambda=.5))
        torch.testing.assert_close(guided, seed_noise - 1.5, rtol=0, atol=1e-6)
        with patch.object(self.model.action_space, "decode") as decode:
            values = torch.zeros(1, 50, 184)
            values[..., :78] = 2
            decode.return_value = values
            vanilla = generate(self.model.generate_actions_afil, obs)
        torch.testing.assert_close(vanilla, seed_noise - 2, rtol=0, atol=1e-6)

    def test_delta_round_trip_and_corrupt_delta_or_base_rejection(self):
        self.model.afil_config = AFILConfig(True, GuidanceConfig("adaptive_subtraction", alpha=.25))
        with torch.no_grad():
            self.model.failure_action_expert.embodiment_bias.weight[5, 0] += 2
        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            delta = save_delta_checkpoint(self.model, root / "delta")
            self.assertEqual({p.name for p in delta.iterdir()},
                             {DELTA_WEIGHTS, "afil_config.json", "manifest.json"})
            self.assertEqual(set(load_file(delta / DELTA_WEIGHTS)), set(self.model.failure_action_expert.state_dict()))
            restored = load_delta_checkpoint(delta)
            self.assertEqual(restored.afil_config, self.model.afil_config)
            for key, value in self.model.state_dict().items():
                torch.testing.assert_close(restored.state_dict()[key], value, atol=0, rtol=0)
            different_base = root / "different_base"
            other = Lambda0(tiny_config())
            other.save_pretrained(different_base)
            # Hold the config bytes fixed to isolate identity checking of weights.
            (different_base / "config.json").write_bytes((self.base_dir / "config.json").read_bytes())
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                load_delta_checkpoint(delta, base_checkpoint=different_base)
            with self.assertRaises(FileExistsError):
                save_delta_checkpoint(self.model, delta)
            file = delta / DELTA_WEIGHTS
            pristine = load_file(file)
            key = "embodiment_bias.weight"
            for damage in ("missing", "shape"):
                weights = dict(pristine)
                if damage == "missing":
                    del weights[key]
                else:
                    weights[key] = weights[key][:-1].clone()
                save_file(weights, file)
                manifest = delta / "manifest.json"
                data = json.loads(manifest.read_text())
                data["weights_sha256"] = hashlib.sha256(file.read_bytes()).hexdigest()
                manifest.write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError, "keys or shapes"):
                    load_delta_checkpoint(delta)
            bad_base = load_file(different_base / "model.safetensors")
            del bad_base["action_expert.embodiment_bias.weight"]
            save_file(bad_base, different_base / "model.safetensors")
            with self.assertRaisesRegex(ValueError, "Lambda0 base keys or shapes"):
                inspect_base_checkpoint(different_base)

    def test_rollout_like_phase1_tensors_use_task_norm_and_collator(self):
        task = "humano_basic__G1WholebodyTablePlatePickTeleop"
        stats = self.root / f"{task}.json"
        def quantile_block(width):
            low = np.linspace(-1, 0, width).tolist()
            return {"q01": low, "location": low, "scale": [1.0] * width}

        stats.write_text(json.dumps({
            "schema_version": 1, "dataset_name": task, "action_space": "robot_sonic_dex3",
            "coordinate_contract": "humano_g1_sonic_dex3_v1",
            "normalization_contract": "quantile_q01_q99_v1",
            "release_contract": "lambda0_velocity_v1", "method": "q01_q99",
            "action": quantile_block(78), "proprio": quantile_block(46),
        }), encoding="utf-8")
        normalizer = DatasetNormalizer(
            stats, task, expected_action_space="robot_sonic_dex3",
            expected_coordinate_contract="humano_g1_sonic_dex3_v1",
            expected_normalization_contract="quantile_q01_q99_v1",
            action_dim=78, proprio_dim=46,
        )
        samples = []
        for length in (4, 9):
            valid = np.arange(50)[:, None] < length
            valid = np.broadcast_to(valid, (50, 78)).copy()
            action = np.zeros((50, 78), dtype=np.float32)
            action[:length] = normalizer.action_q01
            sample = {
                "action": normalizer.normalize_action(action, valid),
                "proprio": normalizer.normalize_proprio(normalizer.proprio_q01),
                "action_valid_mask": valid, "embodiment_id": 5, "action_space_id": 5,
            }
            samples.append(sample)
        batch = HeterogeneousActionCollator()(samples)
        self.assertEqual(batch["action"].shape, (2, 50, 184))
        self.assertEqual(batch["action_valid_mask"].sum(dim=(1, 2)).tolist(), [4 * 78, 9 * 78])
        self.assertEqual(batch["action"][0, 4:].count_nonzero().item(), 0)
        model_tensors = {key: value for key, value in batch.items() if isinstance(value, torch.Tensor)}
        projected = self.model.forward_failure(**{**observations(), **model_tensors}, noise_seed=17)
        self.assertTrue(torch.isfinite(projected["loss"]))


if __name__ == "__main__":
    unittest.main()
