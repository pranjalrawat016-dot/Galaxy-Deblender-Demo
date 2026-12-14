"""
data.py  -  galaxies, splitting, blending, PyTorch Dataset.

Members 1 + 2 in one file:
  * make_pool()        -> a pile of isolated galaxies (synthetic OR your real CANDELS cutouts)
  * split_indices()    -> train/val/test split of the GALAXIES (before any blending!)
  * make_blend()       -> shift + scale + add noise to two galaxies
  * BlendDataset       -> what the neural network reads
"""
import numpy as np
from scipy.ndimage import shift as nd_shift, gaussian_filter
import torch
from torch.utils.data import Dataset

META_KEYS = ["overlap", "flux_ratio", "noise", "separation", "flux_a", "flux_b", "scale"]


# ------------------------------------------------------------------ galaxies
def make_galaxy(rng, size=64):
    """One fake galaxy (Sersic profile) with total flux = 1.
    Random size, steepness (n), squashing (q) and rotation. Blurred a bit like a telescope would."""
    y, x = np.mgrid[:size, :size].astype(np.float32)
    cx, cy = size / 2 + rng.uniform(-1.5, 1.5, 2)
    re = rng.uniform(0.04, 0.11) * size          # half-light radius in pixels
    n = rng.uniform(0.8, 3.5)                    # 1 = disk-like, 4 = elliptical-like
    q = rng.uniform(0.4, 1.0)                    # axis ratio (1 = round)
    th = rng.uniform(0, np.pi)
    dx, dy = x - cx, y - cy
    xr = dx * np.cos(th) + dy * np.sin(th)
    yr = -dx * np.sin(th) + dy * np.cos(th)
    r = np.sqrt(xr ** 2 + (yr / q) ** 2) + 1e-3
    bn = 1.9992 * n - 0.3271
    img = np.exp(-bn * ((r / re) ** (1 / n) - 1))
    img = gaussian_filter(img, 1.2)
    img[img < 1e-4 * img.max()] = 0
    return (img / img.sum()).astype(np.float32)


def make_pool(n=2001, size=64, seed=0, real_path=None):
    """Return array (n, size, size) of isolated unit-flux galaxies.

    real_path: optional .npy file of shape (N, H, W) holding Member 1's cleaned, background-subtracted,
    masked CANDELS cutouts. They are cleaned and normalised to unit flux here.
    """
    if real_path is not None:
        raw = np.load(real_path).astype(np.float32)
        out = []
        for im in raw:
            im = np.nan_to_num(im)
            im = np.clip(im, 0, None)                  # no negative light
            if im.sum() <= 0:
                continue                               # drop empty cutouts
            im = _center_crop_pad(im, size)
            out.append(im / im.sum())
        return np.stack(out)
    rng = np.random.default_rng(seed)
    return np.stack([make_galaxy(rng, size) for _ in range(n)])


def _center_crop_pad(im, size):
    h, w = im.shape
    out = np.zeros((size, size), np.float32)
    ys, xs = max(0, (h - size) // 2), max(0, (w - size) // 2)
    crop = im[ys:ys + size, xs:xs + size]
    oy, ox = (size - crop.shape[0]) // 2, (size - crop.shape[1]) // 2
    out[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
    return out


def split_indices(n, seed=0, frac=(0.70, 0.15, 0.15)):
    """Split galaxy NUMBERS into train/val/test. A galaxy never appears in two groups."""
    idx = np.random.default_rng(seed).permutation(n)
    a, b = int(frac[0] * n), int((frac[0] + frac[1]) * n)
    return {"train": idx[:a], "val": idx[a:b], "test": idx[b:]}


# ------------------------------------------------------------------ blending
def make_blend(a, b, rng, separation=None, flux_ratio=None, noise_frac=None, flux_a=None, angle=None):
    """Blend two unit-flux galaxies a, b.

    separation : distance between centres in pixels (small = heavy overlap)
    flux_ratio : flux_b / flux_a
    noise_frac : noise sigma as a fraction of the blend's peak
    Returns a dict with normalised blend/a/b (peak of blend = 1) plus the 'scale' to undo it.
    """
    size = a.shape[0]
    separation = rng.uniform(0, 0.3 * size) if separation is None else separation
    flux_ratio = np.exp(rng.uniform(np.log(0.1), np.log(10))) if flux_ratio is None else flux_ratio
    noise_frac = rng.uniform(0.0, 0.05) if noise_frac is None else noise_frac
    flux_a = np.exp(rng.uniform(np.log(100), np.log(10000))) if flux_a is None else flux_a
    angle = rng.uniform(0, 2 * np.pi) if angle is None else angle

    dy, dx = separation * np.sin(angle) / 2, separation * np.cos(angle) / 2
    ga = nd_shift(a, (-dy, -dx), order=1) * flux_a            # true galaxy A (physical units)
    gb = nd_shift(b, (dy, dx), order=1) * flux_a * flux_ratio  # true galaxy B
    clean = ga + gb
    sigma = noise_frac * clean.max()
    blend = clean + rng.normal(0, 1, clean.shape) * sigma      # background already subtracted

    overlap = np.minimum(ga, gb).sum() / max(min(ga.sum(), gb.sum()), 1e-9)
    scale = float(clean.max())
    return {
        "blend": (blend / scale).astype(np.float32),
        "a": (ga / scale).astype(np.float32),
        "b": (gb / scale).astype(np.float32),
        "overlap": float(overlap), "flux_ratio": float(flux_ratio), "noise": float(noise_frac),
        "separation": float(separation), "flux_a": float(ga.sum()), "flux_b": float(gb.sum()),
        "scale": scale,
    }


def random_example(pool, rng):
    i, j = rng.choice(len(pool), 2, replace=False)
    return make_blend(pool[i], pool[j], rng)


def build_fixed_set(pool, n, seed):
    """A saved, never-changing set of blends (used for validation and test)."""
    rng = np.random.default_rng(seed)
    exs = [random_example(pool, rng) for _ in range(n)]
    d = {k: np.stack([e[k] for e in exs]) for k in ["blend", "a", "b"]}
    d.update({k: np.array([e[k] for e in exs], np.float32) for k in META_KEYS})
    return d


class BlendDataset(Dataset):
    """fixed=False : new random blends every time (training - endless variety)
       fixed=True  : the same n blends every time (validation / test)"""

    def __init__(self, pool, n, seed, fixed):
        self.pool, self.n, self.fixed = pool, n, fixed
        self.rng = np.random.default_rng(seed)
        self.data = build_fixed_set(pool, n, seed) if fixed else None

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if self.fixed:
            blend, a, b = self.data["blend"][i], self.data["a"][i], self.data["b"][i]
        else:
            e = random_example(self.pool, self.rng)
            blend, a, b = e["blend"], e["a"], e["b"]
        return torch.from_numpy(blend[None]), torch.from_numpy(np.stack([a, b]))


# ------------------------------------------------------------------ user-uploaded images (for the demo)
def load_uploaded_image(file, size, invert=False):
    """Turn an uploaded file into a 2D float array (size x size), ready for the model.

    Accepts .npy (2D array) or .jpg/.jpeg/.png. Colour is collapsed to one grayscale channel,
    non-square images are centre-cropped to a square, then resized, and the sky level
    (the median pixel) is subtracted so the background is ~0. Negative values are clipped.
    NOTE: for photos the pixel values are NOT real light measurements.
    """
    name = getattr(file, "name", str(file)).lower()
    if name.endswith(".npy"):
        arr = np.nan_to_num(np.load(file).astype(np.float32))
        if arr.ndim != 2:
            raise ValueError(f"The .npy file must be a 2D array, but its shape is {arr.shape}.")
        arr = _center_crop_pad(arr, size) if arr.shape != (size, size) else arr
    else:
        from PIL import Image
        img = Image.open(file).convert("L")            # any colour -> one grayscale channel
        w, h = img.size
        s = min(w, h)
        img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))   # square crop
        img = img.resize((size, size), Image.LANCZOS)
        arr = np.asarray(img, dtype=np.float32)
    if invert:
        arr = arr.max() - arr
    arr = arr - np.median(arr)                         # remove sky background
    return np.clip(arr, 0, None).astype(np.float32)
