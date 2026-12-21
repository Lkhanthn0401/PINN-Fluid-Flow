"""README figure from the Python reference runs."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sys
sys.path.insert(0, "python")
from cfd_cavity import GHIA_U, GHIA_V, GHIA_X, GHIA_Y

BLUE, ORANGE, AQUA, INK, INK2 = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
ref = np.load("data/cavity_cfd_re100.npz")
fx, ad = np.load("results/cavity_fixed.npz"), np.load("results/cavity_adaptive.npz")
J = {k: json.load(open(f"results/{k}.json")) for k in ["poiseuille", "cavity_fixed", "cavity_adaptive", "cavity_inverse"]}
X, Y = np.meshgrid(ref["x"], ref["y"]); c = len(ref["x"]) // 2
sp = np.hypot(ref["u"], ref["v"])

fig, ax = plt.subplots(2, 3, figsize=(15, 9))
for a, (U, V, t) in zip(ax[0], [(ref["u"], ref["v"], "CFD (finite difference), Re = 100"),
                               (ad["U"], ad["V"], f"PINN, adaptive weights ({100 * J['cavity_adaptive']['rel_L2_velocity']:.1f}% error)")]):
    cs = a.contourf(X, Y, np.hypot(U, V), 20, cmap="Blues")
    a.streamplot(X, Y, U, V, color="white", density=1.1, linewidth=0.6)
    a.set_aspect("equal"); a.set_title(t, loc="left", color=INK); fig.colorbar(cs, ax=a, shrink=0.8)
a = ax[0, 2]
cs = a.contourf(X, Y, np.hypot(ad["U"] - ref["u"], ad["V"] - ref["v"]), 20, cmap="Oranges")
a.set_aspect("equal"); a.set_title("|PINN − CFD| (error concentrates at the lid corners)", loc="left", color=INK)
fig.colorbar(cs, ax=a, shrink=0.8)

a = ax[1, 0]
a.plot(ref["u"][:, c], ref["y"], color=INK, lw=1.5, label="CFD")
a.plot(fx["U"][:, c], ref["y"], color=ORANGE, ls="--", lw=1.8, label=f"PINN fixed ({100 * J['cavity_fixed']['rel_L2_velocity']:.1f}%)")
a.plot(ad["U"][:, c], ref["y"], color=BLUE, lw=1.8, label=f"PINN adaptive ({100 * J['cavity_adaptive']['rel_L2_velocity']:.1f}%)")
a.plot(GHIA_U, GHIA_Y, "o", color=INK, mfc="none", label="Ghia et al. 1982")
a.set_xlabel("u on the vertical centre line"); a.set_ylabel("y"); a.legend(frameon=False, fontsize=8.5)
a.set_title("Centre-line velocity vs benchmark", loc="left", color=INK)

a = ax[1, 1]
a.plot(ref["x"], ref["v"][c, :], color=INK, lw=1.5, label="CFD")
a.plot(ref["x"], fx["V"][c, :], color=ORANGE, ls="--", lw=1.8, label="PINN fixed")
a.plot(ref["x"], ad["V"][c, :], color=BLUE, lw=1.8, label="PINN adaptive")
a.plot(GHIA_X, GHIA_V, "o", color=INK, mfc="none", label="Ghia et al. 1982")
a.set_xlabel("x"); a.set_ylabel("v on the horizontal centre line"); a.legend(frameon=False, fontsize=8.5)
a.set_title("Centre-line velocity vs benchmark", loc="left", color=INK)

a = ax[1, 2]
h = json.load(open("results/cavity_inverse_history.json"))
# nu history is not logged per step in Python; show the final value
inv = J["cavity_inverse"]
labels = ["Start guess", "PINN result", "True value"]
vals = [0.05, inv["nu_found"], 0.01]
bars = a.bar(labels, vals, color=["#cbd5e1", BLUE, INK2], width=0.55)
for b, v in zip(bars, vals):
    a.text(b.get_x() + b.get_width() / 2, v * 1.03, f"{v:.4f}", ha="center", color=INK)
a.set_ylabel("Kinematic viscosity (m²/s, non-dim.)")
a.set_title(f"Inverse problem: viscosity recovered within {inv['nu_error_pct']:.1f}%\n(200 noisy velocity samples)", loc="left", color=INK)
fig.tight_layout(); fig.savefig("figures/pinn_overview.png", dpi=140)
print("ok")
