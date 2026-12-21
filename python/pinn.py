"""
Python (PyTorch) reference implementation of the PINNs in ../matlab.
Used to check the formulation and to give expected results; the MATLAB
Deep Learning Toolbox version is the competition deliverable.

Steady incompressible Navier-Stokes (rho = 1):
    u_x + v_y = 0
    u u_x + v u_y + p_x - nu (u_xx + u_yy) = 0
    u v_x + v v_y + p_y - nu (v_xx + v_yy) = 0
"""
import json
import sys
import time

import numpy as np
import torch

torch.set_num_threads(2)


class MLP(torch.nn.Module):
    def __init__(self, lo, hi, width=40, depth=4):
        super().__init__()
        layers, d = [], 2
        for _ in range(depth):
            layers += [torch.nn.Linear(d, width), torch.nn.Tanh()]
            d = width
        layers += [torch.nn.Linear(d, 3)]
        self.net = torch.nn.Sequential(*layers)
        self.lo, self.hi = torch.tensor(lo), torch.tensor(hi)
        for m in self.net:
            if isinstance(m, torch.nn.Linear):
                torch.nn.init.xavier_normal_(m.weight); torch.nn.init.zeros_(m.bias)

    def forward(self, xy):
        z = 2 * (xy - self.lo) / (self.hi - self.lo) - 1      # normalise inputs to [-1, 1]
        return self.net(z)


def ns_residual(model, xy, nu):
    xy = xy.requires_grad_(True)
    out = model(xy)
    u, v, p = out[:, 0:1], out[:, 1:2], out[:, 2:3]
    g = lambda f: torch.autograd.grad(f, xy, torch.ones_like(f), create_graph=True)[0]
    du, dv, dp = g(u), g(v), g(p)
    u_x, u_y, v_x, v_y = du[:, 0:1], du[:, 1:2], dv[:, 0:1], dv[:, 1:2]
    u_xx, u_yy = g(u_x)[:, 0:1], g(u_y)[:, 1:2]
    v_xx, v_yy = g(v_x)[:, 0:1], g(v_y)[:, 1:2]
    rc = u_x + v_y
    rx = u * u_x + v * u_y + dp[:, 0:1] - nu * (u_xx + u_yy)
    ry = u * v_x + v * v_y + dp[:, 1:2] - nu * (v_xx + v_yy)
    return rc, rx, ry


def grad_norm(loss, params):
    g = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return torch.sqrt(sum((gi ** 2).sum() for gi in g if gi is not None))


def train(model, loss_terms, extra_params=(), iters=8000, lr=1e-3, lbfgs_iters=300, adaptive=False,
          every=100, log=None):
    """loss_terms() -> dict of named losses. Adaptive = grad-norm weighting (Wang et al. 2023, sec. 3.3)."""
    params = list(model.parameters()) + list(extra_params)
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.9 ** (1 / 1000))
    names = list(loss_terms().keys())
    lam = {k: 1.0 for k in names}
    hist = []
    t0 = time.time()
    for it in range(iters):
        terms = loss_terms()
        if adaptive and it % every == 0:
            norms = {k: grad_norm(terms[k], list(model.parameters())).item() + 1e-12 for k in names}
            tot = sum(norms.values())
            for k in names:
                lam[k] = 0.9 * lam[k] + 0.1 * tot / norms[k]
        loss = sum(lam[k] * terms[k] for k in names)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it % 500 == 0:
            hist.append({"it": it, **{k: terms[k].item() for k in names}, **({"lam_" + k: lam[k] for k in names})})
            if log: log(it, terms, lam)
    if lbfgs_iters:
        opt2 = torch.optim.LBFGS(params, lr=1.0, max_iter=lbfgs_iters, history_size=50,
                                 line_search_fn="strong_wolfe", tolerance_grad=1e-9, tolerance_change=1e-12)

        def closure():
            opt2.zero_grad()
            t = loss_terms()
            l = sum(lam[k] * t[k] for k in names)
            l.backward()
            return l
        opt2.step(closure)
    return hist, time.time() - t0


def rand(n, lo, hi, gen):
    return torch.tensor(lo) + torch.rand(n, 2, generator=gen) * (torch.tensor(hi) - torch.tensor(lo))


# ---------------------------------------------------------------- case 1: Poiseuille
def poiseuille(seed=0, iters=5000):
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    L, H, nu, G = 2.0, 1.0, 0.01, 0.04          # G = pressure drop per unit length -> u_max = G H^2 / (8 nu) = 0.5
    model = MLP([0.0, 0.0], [L, H])
    xc = rand(2000, [0, 0], [L, H], gen)
    s = torch.linspace(0, 1, 101)[:, None]
    wall = torch.cat([torch.cat([s * L, 0 * s], 1), torch.cat([s * L, 0 * s + H], 1)])
    inlet = torch.cat([0 * s, s * H], 1); outlet = torch.cat([0 * s + L, s * H], 1)

    def terms():
        rc, rx, ry = ns_residual(model, xc.clone(), nu)
        w = model(wall); i_ = model(inlet); o = model(outlet)
        return {"pde": (rc ** 2).mean() + (rx ** 2).mean() + (ry ** 2).mean(),
                "bc": (w[:, :2] ** 2).mean() + ((i_[:, 2] - G * L) ** 2).mean() + (o[:, 2] ** 2).mean()
                      + (i_[:, 1] ** 2).mean() + (o[:, 1] ** 2).mean()}
    hist, t = train(model, terms, iters=iters, adaptive=True)
    xs, ys = torch.meshgrid(torch.linspace(0, L, 81), torch.linspace(0, H, 41), indexing="xy")
    pts = torch.stack([xs.ravel(), ys.ravel()], 1)
    with torch.no_grad():
        out = model(pts).numpy()
    y = pts[:, 1].numpy()
    u_ex = G / (2 * nu) * y * (H - y)
    err = np.linalg.norm(out[:, 0] - u_ex) / np.linalg.norm(u_ex)
    return {"case": "poiseuille", "rel_L2_u": float(err), "max_v": float(np.abs(out[:, 1]).max()),
            "train_s": t, "grid": (xs.numpy(), ys.numpy()), "u": out[:, 0].reshape(xs.shape), "u_exact": u_ex.reshape(xs.shape)}


# ---------------------------------------------------------------- case 2/3: cavity
def cavity(seed=0, iters=3000, adaptive=True, inverse=False, n_data=200, noise=0.01, nu_true=0.01, lbfgs=2500):
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    model = MLP([0.0, 0.0], [1.0, 1.0], width=50, depth=5)
    xc = rand(2000, [0, 0], [1, 1], gen)
    s = torch.linspace(0, 1, 201)[:, None]
    walls = torch.cat([torch.cat([0 * s, s], 1), torch.cat([0 * s + 1, s], 1), torch.cat([s, 0 * s], 1)])
    lid = torch.cat([s, 0 * s + 1], 1)
    lid_u = torch.ones(len(s))                    # u = 1 on the lid, including the corners (singular, as in Ghia)
    ref = np.load("data/cavity_cfd_re100.npz")
    log_nu = torch.nn.Parameter(torch.tensor(np.log(0.05))) if inverse else None
    if inverse:
        rng = np.random.default_rng(seed)
        ii, jj = rng.integers(1, len(ref["x"]) - 1, (2, n_data))
        xd = torch.tensor(np.stack([ref["x"][jj], ref["y"][ii]], 1), dtype=torch.float32)
        ud = torch.tensor(ref["u"][ii, jj] + noise * rng.standard_normal(n_data), dtype=torch.float32)
        vd = torch.tensor(ref["v"][ii, jj] + noise * rng.standard_normal(n_data), dtype=torch.float32)

    def terms():
        nu = torch.exp(log_nu) if inverse else nu_true
        rc, rx, ry = ns_residual(model, xc.clone(), nu)
        w = model(walls); l = model(lid); p0 = model(torch.zeros(1, 2))
        t = {"pde": (rc ** 2).mean() + (rx ** 2).mean() + (ry ** 2).mean(),
             "bc": (w[:, :2] ** 2).mean() + ((l[:, 0] - lid_u) ** 2).mean() + (l[:, 1] ** 2).mean() + (p0[:, 2] ** 2).mean()}
        if inverse:
            d = model(xd)
            t["data"] = ((d[:, 0] - ud) ** 2).mean() + ((d[:, 1] - vd) ** 2).mean()
        return t
    hist, t = train(model, terms, extra_params=[log_nu] if inverse else (), iters=iters, adaptive=adaptive,
                    lbfgs_iters=lbfgs)
    X, Y = np.meshgrid(ref["x"], ref["y"])
    with torch.no_grad():
        out = model(torch.tensor(np.stack([X.ravel(), Y.ravel()], 1), dtype=torch.float32)).numpy()
    U, V = out[:, 0].reshape(X.shape), out[:, 1].reshape(X.shape)
    vel = np.sqrt(ref["u"] ** 2 + ref["v"] ** 2)
    err = float(np.linalg.norm(np.sqrt((U - ref["u"]) ** 2 + (V - ref["v"]) ** 2)) / np.linalg.norm(vel))
    r = {"case": "cavity_inverse" if inverse else ("cavity_adaptive" if adaptive else "cavity_fixed"),
         "rel_L2_velocity": err, "train_s": t, "cfd_s": float(ref["runtime_s"]), "U": U, "V": V,
         "hist": hist}
    if inverse:
        r["nu_found"] = float(torch.exp(log_nu)); r["nu_true"] = nu_true
        r["nu_error_pct"] = 100 * abs(r["nu_found"] / nu_true - 1)
    return r


if __name__ == "__main__":
    case = sys.argv[1]
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else None
    kw = {"iters": iters} if iters else {}
    r = {"poiseuille": lambda: poiseuille(**kw),
         "cavity_fixed": lambda: cavity(adaptive=False, **kw),
         "cavity_adaptive": lambda: cavity(adaptive=True, **kw),
         "cavity_inverse": lambda: cavity(adaptive=True, inverse=True, lbfgs=0, **({"iters": 8000} | kw))}[case]()
    np.savez(f"results/{case}.npz", **{k: v for k, v in r.items() if isinstance(v, np.ndarray)},
             **({"gx": r["grid"][0], "gy": r["grid"][1]} if "grid" in r else {}))
    summary = {k: v for k, v in r.items() if isinstance(v, (int, float, str))}
    json.dump(summary, open(f"results/{case}.json", "w"), indent=1)
    json.dump(r.get("hist", []), open(f"results/{case}_history.json", "w"))
    print(summary, flush=True)
