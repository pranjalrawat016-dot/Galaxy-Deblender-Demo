"""losses.py  -  permutation-invariant reconstruction + flux + blend-consistency losses.

pred, target : (B, 2, H, W)      blend : (B, 1, H, W)
All terms are 'relative' (divided by the true light), so faint and bright galaxies count equally.
"""
import torch

EPS = 1e-6


def _pair_terms(p, t):
    """p, t: (B,H,W) one galaxy. Returns (recon, flux) each of shape (B,)."""
    tsum = t.sum(dim=(1, 2)) + EPS
    recon = (p - t).abs().sum(dim=(1, 2)) / tsum                 # relative L1 (shape + brightness)
    flux = (p.sum(dim=(1, 2)) - t.sum(dim=(1, 2))).abs() / tsum  # relative integrated-flux error
    return recon, flux


def deblend_loss(pred, target, blend, w_flux=0.0, w_cons=0.0):
    """Returns total loss and a dict of its parts (for logging)."""
    p0, p1 = pred[:, 0], pred[:, 1]
    t0, t1 = target[:, 0], target[:, 1]

    r00, f00 = _pair_terms(p0, t0)
    r11, f11 = _pair_terms(p1, t1)
    r01, f01 = _pair_terms(p0, t1)
    r10, f10 = _pair_terms(p1, t0)

    straight = (r00 + r11) / 2 + w_flux * (f00 + f11) / 2   # slot0=A, slot1=B
    swapped = (r01 + r10) / 2 + w_flux * (f01 + f10) / 2    # slot0=B, slot1=A
    use_swap = swapped < straight
    recon = torch.where(use_swap, (r01 + r10) / 2, (r00 + r11) / 2)
    flux = torch.where(use_swap, (f01 + f10) / 2, (f00 + f11) / 2)
    total = torch.minimum(straight, swapped)                 # permutation-invariant: best assignment

    # squared (not absolute) error: random noise then only adds a constant floor and does not mislead training
    cons = ((blend[:, 0] - p0 - p1) ** 2).sum(dim=(1, 2)) / ((blend[:, 0] ** 2).sum(dim=(1, 2)) + EPS)
    total = total + w_cons * cons

    parts = {"recon": recon.mean().item(), "flux": flux.mean().item(), "cons": cons.mean().item()}
    return total.mean(), parts
