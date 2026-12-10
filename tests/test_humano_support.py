"""Unit tests for HUMANO (G1 SONIC + Dex3) action spec, normalization, and parquet loading."""
from pathlib import Path
import tempfile
import unittest

import numpy as np


class HumanoSupportTests(unittest.TestCase):
    def test_legacy_rollout_handler_resolves_to_vendored_afil_module(self):
        from lambda0.data.domain_handler.registry import get_handler_cls, resolve_handler_reference

        reference = "humano.rollout.lambda0_dataset:RolloutHumanoEpisodeHandler"
        resolved = resolve_handler_reference(reference)
        self.assertEqual(
            resolved,
            "lambda0.data.domain_handler.rollout_humano:RolloutHumanoEpisodeHandler",
        )
        handler_cls = get_handler_cls(reference)
        self.assertEqual(handler_cls.__name__, "RolloutHumanoEpisodeHandler")
        self.assertEqual(handler_cls.__module__, "lambda0.data.domain_handler.rollout_humano")

    def test_rollout_handler_pads_invalid_tail_steps(self):
        import torch
        from lambda0.data.domain_handler.rollout_humano import RolloutHumanoEpisodeHandler
        from lambda0.models.action_specs import get_action_space_spec

        handler = RolloutHumanoEpisodeHandler.__new__(RolloutHumanoEpisodeHandler)
        handler.spec = get_action_space_spec("robot_sonic_dex3")
        handler.num_views = 1
        handler.normalizer = None
        sample = handler._build_sample(
            index=1,
            frame=np.zeros((4, 4, 3), dtype=np.uint8),
            state=np.zeros((3, 46), dtype=np.float32),
            action=np.zeros((3, 78), dtype=np.float32),
            instruction="pick up the plate",
            num_actions=50,
            image_aug=lambda _image: torch.zeros((3, 4, 4)),
        )
        self.assertEqual(sample["action"].shape, (50, 78))
        self.assertTrue(sample["action_valid_mask"][:2].all())
        self.assertFalse(sample["action_valid_mask"][2:].any())

    def test_robot_sonic_dex3_action_spec(self):
        from lambda0.models.action_specs import ROBOT_SONIC_DEX3, get_action_space_spec

        spec = get_action_space_spec("robot_sonic_dex3")
        self.assertEqual(spec, ROBOT_SONIC_DEX3)
        self.assertEqual(get_action_space_spec(5), ROBOT_SONIC_DEX3)
        self.assertEqual(spec.id, 5)
        self.assertEqual(spec.proprio_dim, 46)
        self.assertEqual(spec.action_dim, 78)
        self.assertEqual(
            [(b.name, b.start, b.end) for b in spec.blocks],
            [
                ("sonic_motion", 0, 64),
                ("left_dex3", 64, 71),
                ("right_dex3", 71, 78),
            ],
        )

    def test_quantile_parameters_degenerate_protection_is_opt_in(self):
        from lambda0.data.release_data import quantile_parameters

        values = np.array([[0.0, 0.0], [0.0, 2.0], [0.0, 4.0]], dtype=np.float32)
        valid = np.ones_like(values, dtype=bool)

        default_stats = quantile_parameters(values, valid)
        self.assertAlmostEqual(default_stats["scale"][0], 5e-7, places=12)

        protected_stats = quantile_parameters(values, valid, degenerate_span_threshold=1e-3)
        self.assertEqual(protected_stats["scale"][0], 1.0)
        self.assertEqual(protected_stats["location"][0], 0.0)
        self.assertAlmostEqual(protected_stats["scale"][1], default_stats["scale"][1], places=12)
        self.assertAlmostEqual(protected_stats["location"][1], default_stats["location"][1], places=12)

    def test_load_humano_parquet_and_raw_episode(self):
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
            from lambda0.data.domain_handler.humano import load_humano_parquet
            from lambda0.data.prepare import raw_episode
        except ImportError as exc:
            self.skipTest(f"Optional dependency missing for parquet test: {exc}")

        n = 4
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parquet_path = root / "data/chunk-000/episode_000000.parquet"
            parquet_path.parent.mkdir(parents=True, exist_ok=True)
            table = pa.table(
                {
                    "observation.state": [[float(i)] * 43 for i in range(n)],
                    "observation.projected_gravity": [[0.0, 0.0, -1.0] for _ in range(n)],
                    "action.motion_token": [[float(i) * 0.1] * 64 for i in range(n)],
                    "teleop.left_hand_joints": [[0.0] * 7 for _ in range(n)],
                    "teleop.right_hand_joints": [[0.5] * 7 for _ in range(n)],
                    "task_index": [0] * n,
                }
            )
            pq.write_table(table, parquet_path)

            state, action, task_indices = load_humano_parquet(parquet_path)
            self.assertEqual(state.shape, (n, 46))
            self.assertEqual(action.shape, (n, 78))
            self.assertEqual(task_indices.shape, (n,))
            self.assertAlmostEqual(float(state[0, 45]), -1.0)
            self.assertAlmostEqual(float(action[0, 71]), 0.5)

            meta = {
                "handler": "lambda0.data.domain_handler.humano:HumanoEpisodeHandler",
                "root_path": str(root),
                "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
                "chunks_size": 1000,
                "action_space": "robot_sonic_dex3",
            }
            item = {"episode_index": 0, "length": n}
            ep_state, ep_action, sm, am = raw_episode(meta, item)
            self.assertEqual(ep_state.shape, (n, 46))
            self.assertEqual(ep_action.shape, (n, 78))
            self.assertTrue(sm.all())
            self.assertTrue(am.all())


if __name__ == "__main__":
    unittest.main()
