"""model.py  -  compact U-Net: 1 input channel (blend) -> 2 output channels (galaxy A, galaxy B)."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, base=16, depth=3):
        super().__init__()
        chans = [base * 2 ** i for i in range(depth + 1)]
        self.enc = nn.ModuleList([block(1 if i == 0 else chans[i - 1], chans[i]) for i in range(depth + 1)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(chans[i + 1], chans[i], 2, stride=2) for i in range(depth)])
        self.dec = nn.ModuleList([block(chans[i] * 2, chans[i]) for i in range(depth)])
        self.head = nn.Conv2d(chans[0], 2, 1)
        self.depth = depth
        nn.init.constant_(self.head.bias, -5.0)   # start with ~dark outputs (galaxies are mostly black sky)

    def forward(self, x):
        skips = []
        for i in range(self.depth):
            x = self.enc[i](x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.enc[self.depth](x)
        for i in reversed(range(self.depth)):
            x = self.up[i](x)
            x = self.dec[i](torch.cat([x, skips[i]], dim=1))   # skip connection
        return F.softplus(self.head(x))                        # light can't be negative


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_checkpoint(path, device=None):
    device = device or get_device()
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck["config"]
    model = UNet(cfg["base"], cfg["depth"]).to(device)
    model.load_state_dict(ck["state"])
    model.eval()
    return model, cfg


@torch.no_grad()
def predict_batch(model, blend, device=None, bs=64):
    """blend: numpy (N,H,W) normalised -> numpy (N,2,H,W) normalised predictions."""
    device = device or next(model.parameters()).device
    model.eval()
    out = []
    for i in range(0, len(blend), bs):
        x = torch.from_numpy(np.asarray(blend[i:i + bs], np.float32))[:, None].to(device)
        out.append(model(x).cpu().numpy())
    return np.concatenate(out)
