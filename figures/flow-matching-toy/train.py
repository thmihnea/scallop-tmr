"""Train a toy 1D flow matching model and save everything the plot needs to data.npz.

Noise N(0, 1) is transported to a skewed mixture of three Gaussians along the linear interpolant.
Run once (under a minute on a GPU); plot.py then only reads data.npz.

    python figures/flow-matching-toy/train.py
"""
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).parent
SEED, STEPS, BATCH, LR = 0, 10_000, 4096, 2e-3
WEIGHTS = np.array([0.52, 0.30, 0.18])   # p_data: one value per peak, from bottom to top
MEANS = np.array([-2.2, 0.9, 3.6])
STDS = np.array([0.50, 0.45, 0.35])
N_ODE = 400                              # RK4 steps from t=0 to t=1

torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"


W, M, S = (torch.tensor(a, dtype=torch.float32, device=device) for a in (WEIGHTS, MEANS, STDS))


def sample_data(n):
    k = torch.multinomial(W, n, replacement=True)
    return M[k] + S[k] * torch.randn(n, device=device)


def exact(x, t):
    """Density p_t(x) and velocity E[x1 - x0 | x_t = x], known in closed form for a Gaussian mixture."""
    x = np.asarray(x)[..., None]
    var = (1 - t) ** 2 + (t * STDS) ** 2
    comp = WEIGHTS * np.exp(-(x - t * MEANS) ** 2 / (2 * var)) / np.sqrt(2 * np.pi * var)
    p = comp.sum(-1)
    v = MEANS + (t * STDS**2 - (1 - t)) / var * (x - t * MEANS)
    return p, (comp * v).sum(-1) / np.maximum(p, 1e-300)


class Velocity(nn.Module):
    def __init__(self, width=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))

    def forward(self, x, t):
        return self.net(torch.stack([x, t], -1)).squeeze(-1)


# ---------- training: regress v(x_t, t) onto x1 - x0 ----------
model = Velocity().to(device)
ema = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999))
opt = torch.optim.Adam(model.parameters(), lr=LR, fused=True)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
losses = []
for step in range(STEPS):
    x1 = sample_data(BATCH)
    x0, t = torch.randn_like(x1), torch.rand_like(x1)
    loss = (model((1 - t) * x0 + t * x1, t) - (x1 - x0)).square().mean()
    opt.zero_grad(); loss.backward(); opt.step(); sched.step(); ema.update_parameters(model)
    losses.append(loss.detach())
losses = torch.stack(losses).cpu().numpy()
model = ema.module.eval()


# ---------- evaluation ----------
@torch.no_grad()
def velocity(x, t):
    x = torch.as_tensor(x, dtype=torch.float32, device=device)
    return model(x, torch.full_like(x, t)).cpu().numpy()


def integrate(x):
    """Solve dx/dt = v(x, t) from noise to data with RK4; returns the whole path."""
    h, path = 1 / N_ODE, [x]
    for i in range(N_ODE):
        t = i * h
        k1 = velocity(x, t); k2 = velocity(x + h / 2 * k1, t + h / 2)
        k3 = velocity(x + h / 2 * k2, t + h / 2); k4 = velocity(x + h * k3, t + h)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        path.append(x)
    return np.stack(path)


rng = np.random.default_rng(SEED)
t = np.linspace(0, 1, 201)
x = np.linspace(-5, 5, 401)
v = np.stack([velocity(x, s) for s in t])                       # learned velocity on a grid, shape (t, x)
p, v_exact = map(np.stack, zip(*[exact(x, s) for s in t]))
paths = integrate(rng.standard_normal(2000).astype(np.float32))  # trajectories, shape (N_ODE + 1, 2000)
samples = integrate(rng.standard_normal(200_000).astype(np.float32))[-1]
pairs = np.stack([rng.standard_normal(2000), sample_data(2000).cpu().numpy()], 1)   # (x0, x1) lines, as in training

np.savez_compressed(HERE / "data.npz", t=t, x=x, v=v, v_exact=v_exact, p=p, paths=paths, t_paths=np.linspace(0, 1, N_ODE + 1),
                    samples=samples, pairs=pairs, losses=losses, weights=WEIGHTS, means=MEANS, stds=STDS)
torch.save(model.state_dict(), HERE / "model.pt")

# ---------- checks ----------
rmse = np.sqrt((p * (v - v_exact) ** 2).sum() / p.sum())
peak = np.digitize(samples, (MEANS[1:] + MEANS[:-1]) / 2)   # nearest peak of each generated sample
print(f"device {device}, final loss {losses[-500:].mean():.4f}")
print(f"velocity RMSE against the exact field {rmse:.3f} (typical size {np.sqrt((p * v_exact**2).sum() / p.sum()):.3f})")
print("weight of each peak:", np.round([np.mean(peak == k) for k in range(3)], 3), "target", WEIGHTS)
print("width of each peak: ", np.round([samples[peak == k].std() for k in range(3)], 3), "target", STDS)
