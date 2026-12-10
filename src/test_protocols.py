"""Leakage, reproducibility and baseline-equivalence checks (no full training)."""
from pathlib import Path
import ast
import inspect
from types import SimpleNamespace
from unittest.mock import Mock
import tempfile
import unittest
import numpy as np
import torch

import experiment as exp


class ProtocolTests(unittest.TestCase):
    def scaler_assignment(self, enabled, device_type):
        """Run the actual scaler branch against the API exposed by the server."""
        tree = ast.parse(inspect.getsource(exp.run_fold))
        node = next(n for n in ast.walk(tree) if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == "scaler" for t in n.targets))
        legacy_factory = Mock(return_value=object())
        fake_torch = SimpleNamespace(amp=SimpleNamespace(),
            cuda=SimpleNamespace(amp=SimpleNamespace(GradScaler=legacy_factory)))
        namespace = {"torch": fake_torch, "cfg": {"use_amp": enabled},
                     "device": SimpleNamespace(type=device_type)}
        exec(compile(ast.Module(body=[node], type_ignores=[]), "actual_scaler_branch", "exec"), namespace)
        return namespace["scaler"], legacy_factory

    def test_cuda_amp_without_modern_gradscaler(self):
        scaler, factory = self.scaler_assignment(True, "cuda")
        factory.assert_called_once_with()
        self.assertIsNotNone(scaler)

    def test_cpu_does_not_construct_cuda_scaler(self):
        scaler, factory = self.scaler_assignment(True, "cpu")
        factory.assert_not_called()
        self.assertIsNone(scaler)

    def test_disabled_amp_does_not_construct_scaler(self):
        scaler, factory = self.scaler_assignment(False, "cuda")
        factory.assert_not_called()
        self.assertIsNone(scaler)

    def records(self):
        return [exp.Record(f"/{domain}/{s}/{c}/{i}.csv", str(c), c, domain, s, s)
                for domain in ("room1", "room2") for s in ("A", "B", "C")
                for c in range(3) for i in range(5)]

    def test_loso_holds_entire_person_across_environments(self):
        records = self.records()
        folds = list(exp.loso_splits(records, 0.2, 42))
        self.assertEqual(len(folds), 3)
        seen = []
        for subject, train, val, test in folds:
            exp.validate_splits(train, val, test, ["0", "1", "2"], loso=True)
            self.assertEqual({r.subject for r in test}, {subject})
            self.assertEqual({r.domain for r in test}, {"room1", "room2"})
            self.assertNotIn(subject, {r.subject for r in train + val})
            seen.extend(r.path for r in test)
        self.assertCountEqual(seen, [r.path for r in records])

    def test_multiroot_loso_requires_identity_map(self):
        with self.assertRaisesRegex(ValueError, "identity map"):
            exp.parse_arguments("loso", ["--data-root", "room1", "room2"])

    def test_merged_directory_loso_requires_identity_map(self):
        with self.assertRaisesRegex(ValueError, "identity map"):
            exp.parse_arguments("loso", ["--data-root", "data/data_csi/data_raw_11"])

    def test_identity_map_merges_different_file_user_ids(self):
        with tempfile.TemporaryDirectory() as temp:
            roots = [Path(temp) / "d9", Path(temp) / "d10"]
            for root, user in zip(roots, ("6", "9")):
                (root / "walk").mkdir(parents=True)
                (root / "walk" / f"user_{user}_sample_1.csv").write_text("placeholder")
            records = exp.inventory(roots, ["walk"], {"d9": {"6": "A"}, "d10": {"9": "A"}})
            self.assertEqual({r.subject for r in records}, {"A"})
            with self.assertRaisesRegex(ValueError, "Identity map missing"):
                exp.inventory(roots, ["walk"], {"d9": {"6": "A"}})

    def test_kshot_counts_disjoint_repeatable_nested(self):
        y = np.repeat(np.arange(7), 12)
        s1, q1 = exp.support_query(y, 7, 1, 42)
        s3, q3 = exp.support_query(y, 7, 3, 42)
        self.assertEqual(len(s3), 21)
        self.assertEqual(len(q3), 63)
        self.assertFalse(set(s3) & set(q3))
        self.assertTrue(set(s1) <= set(s3))
        np.testing.assert_array_equal(exp.support_query(y, 7, 3, 42)[0], s3)
        with self.assertRaisesRegex(ValueError, "no query"):
            exp.support_query(y, 7, 12, 42)

    def test_query_samples_do_not_affect_readout_fit(self):
        rng = np.random.default_rng(7)
        sx = rng.normal(size=(14, 8))
        sy = np.repeat(np.arange(7), 2)
        qx = rng.normal(size=(5, 8))
        for method in exp.METHODS:
            first = exp.readout_scores(sx, sy, qx[:1], method, 7)
            batch = exp.readout_scores(sx, sy, qx, method, 7)
            np.testing.assert_allclose(first[0], batch[0], atol=1e-6)

    def test_config_not_overwritten_by_cli_defaults(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "config.json"
            exp.write_json(path, {"data_root": ["custom_source"], "test_data_root": ["custom_target"],
                                   "save_dir": "custom_output", "train_seeds": [789]})
            cfg = exp.parse_arguments("cross_scene", ["--config", str(path)])
            self.assertTrue(cfg["data_root"][0].endswith("custom_source"))
            self.assertEqual(cfg["train_seeds"], [789])
            override = exp.parse_arguments("cross_scene", ["--config", str(path), "--seed", "123"])
            self.assertEqual(override["train_seeds"], [123])

    def test_feature_hook_matches_frozen_forward(self):
        torch.set_num_threads(2)
        model = exp.ADD_DualBranch(branch1_input_dim=8, doppler_dim=5, delay_dim=4,
                                   angle_dim=4, add_hidden_dim=4, add_tcn_layers=2,
                                   num_classes=7, use_uncertainty=True).eval()
        xs = [torch.randn(2, 12, dim) for dim in (8, 5, 4, 4)]
        with torch.no_grad():
            logits = model(*xs)[0]
        result = exp.predict(model, [(*xs, torch.tensor([0, 1]))], torch.device("cpu"))
        np.testing.assert_allclose(result["logits"], logits.numpy(), atol=1e-6)
        with torch.no_grad():
            from_features = model.classifier(torch.from_numpy(result["features"]))
        np.testing.assert_allclose(result["logits"], from_features.numpy(), atol=1e-6)

    def test_test_person_cannot_be_reintroduced(self):
        records = self.records()
        _, train, val, test = next(exp.loso_splits(records, 0.2, 42))
        with self.assertRaises(ValueError):
            exp.validate_splits(train + [test[0]], val, test, ["0", "1", "2"], True)

    def test_frozen_sources_unchanged(self):
        exp.verify_frozen_sources()


if __name__ == "__main__":
    unittest.main(verbosity=2)
