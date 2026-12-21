"""
Reference CFD: steady lid-driven cavity by the stream function-vorticity method.

    d(omega)/dt + u d(omega)/dx + v d(omega)/dy = (1/Re) lap(omega)
    lap(psi) = -omega,   u = d(psi)/dy,  v = -d(psi)/dx

Second-order central differences, Thom's wall vorticity, explicit pseudo-time
marching to steady state, Poisson solved with a pre-factorised sparse LU.
"""
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

# Ghia, Ghia & Shin (1982), J. Comput. Phys. 48, 387-411, Table I and II, Re = 100
GHIA_Y = np.array([1.0, .9766, .9688, .9609, .9531, .8516, .7344, .6172, .5, .4531, .2813, .1719, .1016, .0703, .0625, .0547, 0.0])
GHIA_U = np.array([1.0, .84123, .78871, .73722, .68717, .23151, .00332, -.13641, -.20581, -.2109, -.15662, -.1015, -.06434, -.04775, -.04192, -.03717, 0.0])
GHIA_X = np.array([1.0, .9688, .9609, .9531, .9453, .9063, .8594, .8047, .5, .2344, .2266, .1563, .0938, .0781, .0703, .0625, 0.0])
GHIA_V = np.array([0.0, -.05906, -.07391, -.08864, -.10313, -.16914, -.22445, -.24533, .05454, .17527, .17507, .16077, .12317, .1089, .10091, .09233, 0.0])


def solve(n=81, re=100.0, tol=1e-7, max_steps=200_000):
    h = 1.0 / (n - 1)
    x = np.linspace(0, 1, n)
    m = n - 2
    lap1 = sp.diags([1, -2, 1], [-1, 0, 1], shape=(m, m)) / h ** 2
    I = sp.identity(m)
    L = (sp.kron(I, lap1) + sp.kron(lap1, I)).tocsc()
    lu = spla.splu(L)
    psi = np.zeros((n, n))      # psi[j, i]: j = y index, i = x index
    w = np.zeros((n, n))
    dt = min(0.25 * h * h * re, 1.0 * h) * 0.8
    t0 = time.time()
    for step in range(max_steps):
        # wall vorticity (Thom)
        w[0, :] = -2 * psi[1, :] / h ** 2                     # bottom
        w[-1, :] = -2 * psi[-2, :] / h ** 2 - 2 * 1.0 / h     # moving lid, u = 1
        w[:, 0] = -2 * psi[:, 1] / h ** 2
        w[:, -1] = -2 * psi[:, -2] / h ** 2
        u = (psi[2:, 1:-1] - psi[:-2, 1:-1]) / (2 * h)
        v = -(psi[1:-1, 2:] - psi[1:-1, :-2]) / (2 * h)
        wx = (w[1:-1, 2:] - w[1:-1, :-2]) / (2 * h)
        wy = (w[2:, 1:-1] - w[:-2, 1:-1]) / (2 * h)
        lapw = (w[1:-1, 2:] + w[1:-1, :-2] + w[2:, 1:-1] + w[:-2, 1:-1] - 4 * w[1:-1, 1:-1]) / h ** 2
        dw = dt * (-u * wx - v * wy + lapw / re)
        w[1:-1, 1:-1] += dw
        psi[1:-1, 1:-1] = lu.solve(-w[1:-1, 1:-1].ravel()).reshape(m, m)
        if step % 200 == 0 and np.abs(dw).max() / dt < tol:
            break
    runtime = time.time() - t0
    U = np.zeros((n, n)); V = np.zeros((n, n))
    U[1:-1, :] = (psi[2:, :] - psi[:-2, :]) / (2 * h); U[-1, :] = 1.0
    V[:, 1:-1] = -(psi[:, 2:] - psi[:, :-2]) / (2 * h)
    # pressure is not needed for the comparison; velocities only
    return {"x": x, "y": x, "u": U, "v": V, "psi": psi, "w": w, "steps": step, "runtime_s": runtime}


if __name__ == "__main__":
    r = solve()
    x = r["x"]; c = len(x) // 2
    u_c = np.interp(GHIA_Y, x, r["u"][:, c]); v_c = np.interp(GHIA_X, x, r["v"][c, :])
    print("steps", r["steps"], "time", round(r["runtime_s"], 1), "s")
    print("max |u - Ghia|", np.abs(u_c - GHIA_U).max().round(4), " max |v - Ghia|", np.abs(v_c - GHIA_V).max().round(4))
    print("psi min", r["psi"].min().round(5))
    np.savez("data/cavity_cfd_re100.npz", **{k: r[k] for k in ("x", "y", "u", "v", "psi")}, runtime_s=r["runtime_s"])
