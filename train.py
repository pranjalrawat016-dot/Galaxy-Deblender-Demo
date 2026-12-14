"""
train.py  -  Member 3's job: train the U-Net.

  python train.py --mode baseline            # reconstruction loss only
  python train.py --mode flux                # + flux loss
  python train.py --mode physics             # + flux + blend-consistency loss
  python train.py --quick                    # tiny smoke test (1-2 minutes on CPU)

Real data:  python train.py --mode physics --real_path galaxies.npy --size 128
"""
import argparse, json, os, time
import numpy as np
import torch
from torch.utils.data import DataLoader

from data import make_pool, split_indices, BlendDataset, build_fixed_set
from model import UNet, get_device
from losses import deblend_loss

MODES = {"baseline": (0.0, 0.0), "flux": (1.0, 0.0), "physics": (1.0, 1.0)}   # (w_flux, w_cons)

p = argparse.ArgumentParser()
p.add_argument("--mode", default="physics", choices=MODES)
p.add_argument("--epochs", type=int, default=30)
p.add_argument("--n_gal", type=int, default=2001)
p.add_argument("--n_train", type=int, default=4000, help="blends generated per epoch")
p.add_argument("--n_val", type=int, default=500)
p.add_argument("--n_test", type=int, default=500)
p.add_argument("--size", type=int, default=64)
p.add_argument("--base", type=int, default=16)
p.add_argument("--depth", type=int, default=3)
p.add_argument("--bs", type=int, default=32)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--real_path", default=None)
p.add_argument("--quick", action="store_true")
args = p.parse_args()
if args.quick:
    args.epochs, args.n_gal, args.n_train, args.n_val, args.n_test, args.base = 3, 300, 256, 64, 64, 8

torch.manual_seed(args.seed); np.random.seed(args.seed)
os.makedirs("data", exist_ok=True); os.makedirs("checkpoints", exist_ok=True); os.makedirs("results", exist_ok=True)
device = get_device()
w_flux, w_cons = MODES[args.mode]
print(f"device={device}  mode={args.mode}  w_flux={w_flux}  w_cons={w_cons}")

# ---- 1. galaxies, split BEFORE blending ----
pool = make_pool(args.n_gal, args.size, args.seed, args.real_path)
split = split_indices(len(pool), args.seed)
json.dump({k: v.tolist() for k, v in split.items()}, open("data/splits.json", "w"))
print({k: len(v) for k, v in split.items()}, "galaxies")

# ---- 2. blends: train on the fly, val/test fixed + saved (same for every mode) ----
train_ds = BlendDataset(pool[split["train"]], args.n_train, args.seed + 1, fixed=False)
val_ds = BlendDataset(pool[split["val"]], args.n_val, args.seed + 2, fixed=True)
for name, n, sd in [("val", args.n_val, args.seed + 2), ("test", args.n_test, args.seed + 3)]:
    path = f"data/{name}.npz"
    if not os.path.exists(path) or args.quick:
        np.savez(path, **build_fixed_set(pool[split[name]], n, sd))
train_dl = DataLoader(train_ds, batch_size=args.bs, shuffle=False, num_workers=0)
val_dl = DataLoader(val_ds, batch_size=args.bs, shuffle=False, num_workers=0)

# ---- 3. model ----
model = UNet(args.base, args.depth).to(device)
opt = torch.optim.Adam(model.parameters(), lr=args.lr)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
print("parameters:", sum(q.numel() for q in model.parameters()))


def run(dl, train):
    model.train(train)
    tot, parts, n = 0.0, {"recon": 0, "flux": 0, "cons": 0}, 0
    for blend, target in dl:
        blend, target = blend.to(device), target.to(device)
        with torch.set_grad_enabled(train):
            pred = model(blend)
            loss, pt = deblend_loss(pred, target, blend, w_flux, w_cons)
            if train:
                opt.zero_grad(); loss.backward(); opt.step()
        b = len(blend); n += b; tot += loss.item() * b
        for k in parts: parts[k] += pt[k] * b
    return tot / n, {k: v / n for k, v in parts.items()}


# ---- 4. training loop ----
hist, best = [], 1e9
ck_path = f"checkpoints/{args.mode}.pt"
for ep in range(1, args.epochs + 1):
    t0 = time.time()
    tr, trp = run(train_dl, True)
    va, vap = run(val_dl, False)
    select = vap["recon"] + vap["flux"]          # same model-selection score for EVERY mode (fair)
    sched.step(select)
    hist.append({"epoch": ep, "train_loss": tr, "val_loss": va, **{f"val_{k}": v for k, v in vap.items()}})
    star = ""
    if select < best:
        best = select; star = "  <- saved"
        torch.save({"state": model.state_dict(), "history": hist,
                    "config": {"base": args.base, "depth": args.depth, "size": args.size,
                               "mode": args.mode, "w_flux": w_flux, "w_cons": w_cons}}, ck_path)
    print(f"ep {ep:3d}  train {tr:.4f}  val {va:.4f}  (recon {vap['recon']:.4f} flux {vap['flux']:.4f} "
          f"cons {vap['cons']:.4f})  {time.time() - t0:.0f}s{star}")

json.dump(hist, open(f"results/{args.mode}_history.json", "w"))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.plot([h["train_loss"] for h in hist], label="Train")
plt.plot([h["val_loss"] for h in hist], label="Validation")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend(); plt.grid(True); plt.title(f"Loss curves ({args.mode})")
plt.savefig(f"results/{args.mode}_curves.png", dpi=120, bbox_inches="tight")
print("best checkpoint:", ck_path)
