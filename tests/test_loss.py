"""Small CPU checks for the training objectives. No model weights required."""

import unittest
from types import SimpleNamespace

import torch

from loss import clean_prediction, objective, shared_kde_kl


class LossTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(143)
        self.clean, self.noise, residual = torch.randn(3, 2, 2, 4, 5, generator=rng)
        self.pred = (self.noise + 0.2 * residual).requires_grad_()
        self.scheduler = SimpleNamespace(alphas_cumprod=torch.tensor([0.99, 0.93, 0.02]))
        self.t = torch.tensor([2, 1])
        self.a = self.scheduler.alphas_cumprod[self.t]
        a = self.a[:, None, None, None]
        self.noisy = a.sqrt() * self.clean + (1 - a).sqrt() * self.noise
        self.args = SimpleNamespace(
            content_gamma=0.2, lambda_kde=0.0004, lambda_reconstruction=0.0015,
            kde_bins=400, kde_sharpness=20.0, kde_eta=1.0,
            kde_epsilon=1e-6, bandwidth_floor=1e-4,
        )

    def compute(self, role):
        self.args.objective_role = role
        return objective(
            self.pred, self.noise, self.clean, self.noisy, self.scheduler, self.t, self.args
        )

    def test_perfect_prediction_recovers_each_image(self):
        for count in (1, 2):
            recovered = clean_prediction(
                self.noisy[:count], self.noise[:count],
                self.scheduler.alphas_cumprod, self.t[:count],
            )
            torch.testing.assert_close(recovered, self.clean[:count], atol=2e-6, rtol=1e-6)

    def test_content_loss_and_gradient(self):
        errors = (self.pred - self.noise).square().flatten(1).mean(dim=1)
        inverse_snr = (1 - self.a) / self.a
        loss, _ = self.compute("content")
        weighted = ((1 + self.args.content_gamma * inverse_snr) * errors).mean()
        torch.testing.assert_close(loss, weighted)
        torch.testing.assert_close(
            torch.autograd.grad(loss, self.pred)[0],
            torch.autograd.grad(weighted, self.pred)[0],
        )

    def test_kde_permutation_translation_and_reduction(self):
        x = self.clean
        self.assertLess(abs(shared_kde_kl(x, x.flip(-1)).item()), 1e-6)
        self.assertGreater(shared_kde_kl(x, x + 3).item(), 0.1)
        y = x + torch.tensor([0.1, 1.0])[:, None, None, None]
        separate = [shared_kde_kl(a[None], b[None]) for a, b in zip(x, y)]
        torch.testing.assert_close(shared_kde_kl(x, y), torch.stack(separate).mean())

    def test_constant_channels_are_finite(self):
        output = torch.ones_like(self.clean, requires_grad=True)
        loss = shared_kde_kl(output.detach(), output)
        loss.backward()
        self.assertEqual(loss.item(), 0.0)
        self.assertTrue(torch.isfinite(output.grad).all())

    def test_kde_has_finite_nonzero_gradient(self):
        output = (self.clean + 0.3).requires_grad_()
        loss = shared_kde_kl(self.clean, output)
        grad = torch.autograd.grad(loss, output)[0]
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().max().item(), 0.0)

    def test_style_loss_and_gradient(self):
        prediction = clean_prediction(self.noisy, self.pred, self.scheduler.alphas_cumprod, self.t)
        eps = (self.pred - self.noise).square().mean()
        penalty = self.args.lambda_reconstruction * (prediction - self.clean).square().mean()
        kde = shared_kde_kl(self.clean, prediction, bins=self.args.kde_bins)
        expected = eps + self.args.lambda_kde * kde - penalty
        loss, _ = self.compute("style")
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(
            torch.autograd.grad(loss, self.pred)[0],
            torch.autograd.grad(expected, self.pred)[0],
        )

    def test_mismatched_shapes(self):
        with self.assertRaises(ValueError):
            shared_kde_kl(self.clean, self.clean[:1])


if __name__ == "__main__":
    unittest.main()
