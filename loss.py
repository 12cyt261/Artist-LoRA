"""Content and style objectives for epsilon-predicting SDXL models."""

import math

import torch
import torch.nn.functional as F


def clean_prediction(noisy, predicted_noise, alphas_cumprod, timesteps):
    """Invert forward noising using the same cumulative alphas, one per image."""
    alpha = alphas_cumprod.to(noisy.device, torch.float32)[timesteps]
    alpha = alpha.reshape((-1,) + (1,) * (noisy.ndim - 1))
    return (noisy.float() - (1 - alpha).sqrt() * predicted_noise.float()) / alpha.sqrt()


def _density(samples, grid, bandwidth, epsilon):
    # Chunk the bin dimension to bound the size of each kernel evaluation.
    values = []
    for chunk in grid.split(50):
        u = (chunk[:, None] - samples[None, :]) / bandwidth
        kernel = torch.exp(-0.5 * u.square())
        values.append(kernel.mean(dim=1) / (bandwidth * math.sqrt(2 * math.pi)))
    mass = torch.cat(values) + epsilon
    return mass / mass.sum()


def shared_kde_kl(
    reference, generated, bins=400, sharpness=20.0, eta=1.0,
    epsilon=1e-6, bandwidth_floor=1e-4,
):
    """Average KL(reference || generated) over individual images and channels."""
    if reference.shape != generated.shape or reference.ndim != 4:
        raise ValueError("Expected matching [batch, channel, height, width] latents")
    if bins < 2 or min(sharpness, eta, epsilon, bandwidth_floor) <= 0:
        raise ValueError("KDE requires at least two bins and positive kernel parameters")

    fractions = torch.linspace(0, 1, bins, device=reference.device, dtype=torch.float32)
    losses = []
    for real, output in zip(reference.float().flatten(0, 1), generated.float().flatten(0, 1)):
        real, output = real.flatten(), output.flatten()
        # Estimate sigma on both samples, with N spatial positions per latent.
        joined = torch.cat((real, output))
        bandwidth = eta * 1.06 * joined.std(correction=1) * real.numel() ** (-0.2)
        bandwidth = bandwidth.clamp_min(bandwidth_floor)
        lo = (joined * F.softmax(-sharpness * joined, dim=0)).sum()
        hi = (joined * F.softmax(sharpness * joined, dim=0)).sum()
        grid = lo - 3 * bandwidth + fractions * (hi - lo + 6 * bandwidth)
        p = _density(real, grid, bandwidth, epsilon)
        q = _density(output, grid, bandwidth, epsilon)
        losses.append((p * (p.log() - q.log())).sum())
    return torch.stack(losses).mean()


def objective(predicted_noise, noise, clean, noisy, scheduler, timesteps, args):
    """Return the differentiable training loss and scalar diagnostics."""
    prediction = clean_prediction(noisy, predicted_noise, scheduler.alphas_cumprod, timesteps)
    eps = F.mse_loss(predicted_noise.float(), noise.float())
    reconstruction = F.mse_loss(prediction, clean.float())
    if args.objective_role == "content":
        kde_value = 0.0
        loss = eps + args.content_gamma * reconstruction
    elif args.objective_role == "style":
        kde = shared_kde_kl(
            clean, prediction, bins=args.kde_bins, sharpness=args.kde_sharpness,
            eta=args.kde_eta, epsilon=args.kde_epsilon, bandwidth_floor=args.bandwidth_floor,
        )
        loss = eps + args.lambda_kde * kde - args.lambda_reconstruction * reconstruction
        kde_value = kde.detach().item()
    else:
        raise ValueError(f"Unsupported objective role: {args.objective_role}")
    return loss, {
        "epsilon_mse": eps.detach().item(),
        "clean_mse": reconstruction.detach().item(),
        "kde_kl": kde_value,
        "timestep": timesteps.float().mean().item(),
    }
