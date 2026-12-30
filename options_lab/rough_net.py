"""Step 10, task 4: the rough Bergomi pricing network (ROUGH-PLAN section 3).

A feed-forward network maps the inputs (H, eta, rho, log xi_1..xi_8) to the 72 implied
volatilities of the grid of `rough_train` (8 maturities x 9 standardized strikes), as in the
grid-based approach of Horvath, Muguruza and Tomas (2021). Inputs and outputs are standardized
with the training statistics. Labels whose implied volatility could not be inverted are masked
in the loss.

Split of the 64,000 sets by a fixed permutation: 80% training, 10% validation (early stopping
and learning-rate decay), 10% test, never used for any choice. Errors are reported in implied-
volatility points against the Monte Carlo error of the labels: a network that learned the
model exactly would show a test error equal to the label noise.

Requires the optional `rough` dependency group (PyTorch, CPU).
Output: data/rough/net.pt (weights, scalers, history and test errors).
"""

import argparse
import json
import time

import numpy as np
import torch
from torch import nn

from .ingest import ROOT

OUT = ROOT / "rough"
HIDDEN, LAYERS = 256, 4
SPLIT_SEED = 7


def features(x: np.ndarray) -> np.ndarray:
    """(H, eta, rho, xi_1..xi_8) -> (H, eta, rho, log xi_1..log xi_8)."""
    x = np.atleast_2d(np.asarray(x, float))
    return np.hstack([x[:, :3], np.log(x[:, 3:])])


class Net(nn.Module):
    def __init__(self, n_in: int, n_out: int, hidden: int = HIDDEN, layers: int = LAYERS):
        super().__init__()
        sizes = [n_in] + [hidden] * layers
        blocks = []
        for a, b in zip(sizes[:-1], sizes[1:], strict=True):
            blocks += [nn.Linear(a, b), nn.ELU()]
        self.body = nn.Sequential(*blocks, nn.Linear(sizes[-1], n_out))

    def forward(self, x):
        return self.body(x)


class Pricer:
    """A trained network with its scalers: numpy in, implied volatilities out."""

    def __init__(self, net: Net, x_mean, x_std, y_mean, y_std, shape):
        self.net = net.eval()
        self.x_mean, self.x_std = (torch.as_tensor(a, dtype=torch.float64) for a in (x_mean, x_std))
        self.y_mean, self.y_std = (torch.as_tensor(a, dtype=torch.float64) for a in (y_mean, y_std))
        self.shape = tuple(shape)

    def _forward(self, f: torch.Tensor) -> torch.Tensor:
        return self.net((f - self.x_mean) / self.x_std) * self.y_std + self.y_mean

    def __call__(self, x) -> np.ndarray:
        """Implied vols (n, 8, 9) for inputs (n, 11) in natural units."""
        with torch.no_grad():
            f = torch.as_tensor(features(x), dtype=torch.float64)
            return self._forward(f).numpy().reshape(-1, *self.shape)

    def jacobian(self, x) -> tuple[np.ndarray, np.ndarray]:
        """Implied vols (72,) and their derivatives (72, 3) in H, eta, rho at one input."""
        f = torch.as_tensor(features(x), dtype=torch.float64)[0]

        def g(p):
            return self._forward(torch.cat([p, f[3:]])[None])[0]

        p = f[:3].clone()
        jac = torch.autograd.functional.jacobian(g, p)
        return g(p).detach().numpy(), jac.numpy()

    def save(self, path, **extra):
        torch.save({"state": self.net.state_dict(), "x_mean": self.x_mean, "x_std": self.x_std,
                    "y_mean": self.y_mean, "y_std": self.y_std, "shape": self.shape,
                    "hidden": self.net.body[0].out_features,
                    "layers": sum(isinstance(m, nn.Linear) for m in self.net.body) - 1,
                    **extra}, path)  # fmt: skip

    @classmethod
    def load(cls, path=OUT / "net.pt") -> "Pricer":
        d = torch.load(path, weights_only=False)
        n_in, n_out = len(d["x_mean"]), len(d["y_mean"])
        net = Net(n_in, n_out, d["hidden"], d["layers"]).double()
        net.load_state_dict(d["state"])
        p = cls(net, d["x_mean"], d["x_std"], d["y_mean"], d["y_std"], d["shape"])
        p.info = {k: v for k, v in d.items() if k not in ("state",)}
        return p


def split(n: int, seed: int = SPLIT_SEED) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx = np.random.default_rng(seed).permutation(n)
    a, b = int(0.8 * n), int(0.9 * n)
    return idx[:a], idx[a:b], idx[b:]


def _rmse(pred, iv, mask) -> float:
    return float(np.sqrt(np.mean((pred[mask] - iv[mask]) ** 2)))


def train(x: np.ndarray, iv: np.ndarray, err: np.ndarray, epochs: int = 400, batch: int = 256,
          lr: float = 1e-3, patience: int = 30, seed: int = 0, hidden: int = HIDDEN,
          layers: int = LAYERS, verbose: bool = True) -> tuple[Pricer, dict]:  # fmt: skip
    """Adam on the masked mean squared error of standardized implied volatilities, learning rate
    halved when the validation loss stalls for 10 epochs, best validation weights kept."""
    torch.manual_seed(seed)
    shape = iv.shape[1:]
    y = iv.reshape(len(iv), -1)
    e = err.reshape(len(err), -1)
    mask = np.isfinite(y) & np.isfinite(e)
    f = features(x)
    tr, va, te = split(len(x))
    x_mean, x_std = f[tr].mean(0), f[tr].std(0)
    y_mean = np.array([np.nanmean(y[tr][:, j]) for j in range(y.shape[1])])
    y_std = np.array([np.nanstd(y[tr][:, j]) for j in range(y.shape[1])])
    fz = torch.as_tensor((f - x_mean) / x_std, dtype=torch.float64)
    yz = torch.as_tensor(np.where(mask, (y - y_mean) / y_std, 0.0), dtype=torch.float64)
    mz = torch.as_tensor(mask, dtype=torch.float64)
    net = Net(f.shape[1], y.shape[1], hidden, layers).double()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=10)

    def loss(i):
        d = (net(fz[i]) - yz[i]) * mz[i]
        return (d**2).sum() / mz[i].sum()

    best, best_state, wait, history = np.inf, None, 0, []
    tr_t, va_t = torch.as_tensor(tr), torch.as_tensor(va)
    start = time.perf_counter()
    for epoch in range(epochs):
        net.train()
        perm = tr_t[torch.randperm(len(tr_t))]
        for b in range(0, len(perm), batch):
            opt.zero_grad()
            loss(perm[b : b + batch]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = float(loss(va_t))
        sched.step(v)
        history.append(v)
        if v < best - 1e-6:
            best, best_state, wait = v, {k: t.clone() for k, t in net.state_dict().items()}, 0
        else:
            wait += 1
        if verbose and epoch % 10 == 0:
            print(f"epoch {epoch}: validation {v:.3e}, lr {opt.param_groups[0]['lr']:.1e}",
                  flush=True)  # fmt: skip
        if wait >= patience:
            break
    net.load_state_dict(best_state)
    pricer = Pricer(net, x_mean, x_std, y_mean, y_std, shape)
    pred = pricer(x).reshape(len(x), -1)
    report = {"epochs": len(history), "seconds": time.perf_counter() - start,
              "history": history, "sizes": [len(tr), len(va), len(te)]}  # fmt: skip
    for name, idx in (("train", tr), ("validation", va), ("test", te)):
        m = mask[idx]
        report[name] = {"rmse": _rmse(pred[idx], y[idx], m),
                        "label_noise": float(np.sqrt(np.mean(e[idx][m] ** 2))),
                        "rmse_by_point": np.sqrt(np.nanmean(np.where(m, (pred[idx] - y[idx]) ** 2,
                                                                     np.nan), 0)).tolist(),
                        "noise_by_point": np.sqrt(np.nanmean(np.where(m, e[idx] ** 2, np.nan),
                                                             0)).tolist()}  # fmt: skip
    return pricer, report


def load_training(path=OUT / "train.npz") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = np.load(path)
    return d["x"], d["iv"], d["err"]


REPORT = OUT / "net_report.json"


def write_report(pricer: "Pricer", path=REPORT) -> None:
    """Training report without torch objects, for the report and the demo."""
    r = pricer.info["report"]
    out = {"epochs": r["epochs"], "seconds": r["seconds"], "sizes": r["sizes"],
           "hidden": pricer.info["hidden"], "layers": pricer.info["layers"]}  # fmt: skip
    for split in ("train", "validation", "test"):
        out[split] = r[split]
    path.write_text(json.dumps(out, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--report-only", action="store_true", help="rewrite net_report.json only")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=400)
    args = ap.parse_args(argv)
    if args.report_only:
        write_report(Pricer.load())
        return
    torch.set_num_threads(args.threads)
    x, iv, err = load_training()
    pricer, report = train(x, iv, err, epochs=args.epochs)
    pricer.save(OUT / "net.pt", report=report)
    write_report(Pricer.load())
    t = report["test"]
    print(f"test RMSE {100 * t['rmse']:.3f} vol pt, label noise {100 * t['label_noise']:.3f}")


if __name__ == "__main__":
    main()
