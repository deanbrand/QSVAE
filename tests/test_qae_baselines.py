"""Focused regression tests for the corrected pQAE/bQAE angle domain."""

from __future__ import annotations

import unittest
import json
import tempfile
from pathlib import Path

import numpy as np
import pennylane as qml
import torch

from qsvae.qae_baselines import (
    _artifact_hashes,
    _score,
    _train,
    _verify_completion,
    expectation_to_angle,
    latent_to_angle,
    make_bqae,
    make_pqae,
)


class TestQAEAngleReadout(unittest.TestCase):
    def test_latent_endpoints_map_to_principal_rx_domain(self):
        actual = latent_to_angle(np.array([-2.0, -1.0, 0.0, 1.0, 2.0]))
        expected = np.array([0.0, 0.0, np.pi / 2, np.pi, np.pi])
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0.0)

    def test_rx_z_expectation_round_trips_through_arccos(self):
        dev = qml.device("default.qubit", wires=1)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def encoded_z(features):
            qml.AngleEmbedding(features, wires=[0], rotation="X")
            return qml.expval(qml.PauliZ(0))

        angles = torch.tensor([[0.01], [0.25], [1.0], [np.pi / 2], [np.pi - 0.01]])
        reconstructed = expectation_to_angle(encoded_z(angles))
        torch.testing.assert_close(
            reconstructed, angles[:, 0].to(reconstructed.dtype), atol=2e-5, rtol=0.0
        )

    def test_arccos_boundary_margin_has_finite_gradients(self):
        expectation = torch.tensor(
            [-1.0, -1.0 + 1e-6, 0.0, 1.0 - 1e-6, 1.0], requires_grad=True
        )
        reconstructed = expectation_to_angle(expectation)
        reconstructed.sum().backward()
        self.assertTrue(torch.isfinite(reconstructed).all())
        self.assertTrue(torch.isfinite(expectation.grad).all())
        self.assertNotEqual(float(expectation.grad[1]), 0.0)
        self.assertNotEqual(float(expectation.grad[-2]), 0.0)


class TestQAETrainingSmoke(unittest.TestCase):
    def test_pqae_and_bqae_take_finite_optimizer_steps_and_score_events(self):
        latent = np.array(
            [[-0.9, -0.3], [-0.5, 0.2], [-0.1, 0.8], [0.25, -0.7], [0.6, 0.4], [0.95, -0.05]],
            dtype=np.float64,
        )
        angles = latent_to_angle(latent)
        for maker in (make_pqae, make_bqae):
            with self.subTest(model=maker.__name__):
                circ, n_params, _wires, _outputs = maker(2)
                torch.manual_seed(13)
                initial = torch.rand(n_params) * (np.pi / 4)
                theta, history = _train(
                    circ, n_params, angles, epochs=1, batch=3, lr=0.05, seed=13,
                    return_history=True,
                )
                self.assertEqual(len(history), 1)
                self.assertTrue(np.isfinite(history[0]["loss"]))
                self.assertTrue(torch.isfinite(theta).all())
                self.assertFalse(torch.allclose(theta, initial))

                scores = _score(circ, theta, angles, batch=3)
                self.assertEqual(scores.shape, (len(angles),))
                self.assertTrue(np.isfinite(scores).all())
                self.assertGreater(float(np.ptp(scores)), 0.0)

    def test_paper_l4_topologies_have_finite_forward_and_backward_passes(self):
        angles = latent_to_angle(np.linspace(-0.8, 0.8, 8, dtype=np.float64)[None, :])
        for maker in (make_pqae, make_bqae):
            with self.subTest(model=maker.__name__):
                circ, n_params, _wires, _outputs = maker(8)
                theta, history = _train(
                    circ, n_params, angles, epochs=1, batch=1, lr=0.01, seed=5,
                    return_history=True,
                )
                self.assertTrue(torch.isfinite(theta).all())
                self.assertTrue(np.isfinite(history[0]["loss"]))
                self.assertTrue(np.isfinite(_score(circ, theta, angles)).all())

    def test_completion_manifest_rejects_a_missing_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            fit_dir = Path(directory)
            (fit_dir / "metrics.csv").write_text("value\n1\n", encoding="utf-8")
            complete = {
                "status": "complete",
                "artifacts": _artifact_hashes(fit_dir, ["metrics.csv"]),
            }
            complete_path = fit_dir / "complete.json"
            complete_path.write_text(json.dumps(complete), encoding="utf-8")
            _verify_completion(fit_dir, complete_path)
            (fit_dir / "metrics.csv").unlink()
            with self.assertRaisesRegex(RuntimeError, "missing or changed artifact"):
                _verify_completion(fit_dir, complete_path)


if __name__ == "__main__":
    unittest.main()
