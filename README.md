# Fluid Flow Simulation Using Physics-Informed Neural Networks

**MathWorks MATLAB & Simulink Challenge, Project 252.** Neural networks that solve the steady incompressible **Navier–Stokes equations** by building the physics into the loss function, validated against an exact solution, a finite-difference CFD solver and the classic Ghia et al. (1982) benchmark. The project also covers the advanced track: an **inverse problem** where the network discovers the fluid's viscosity from sparse, noisy measurements.

![Overview](figures/pinn_overview.png)

*Figure: Python reference implementation. MATLAB results are in the Results section below.*

## How a PINN works

A normal neural network learns from data. A **physics-informed** network (Raissi et al. 2019) learns from the **equations** instead. The network takes a position (x, y) and outputs the velocity and pressure (u, v, p). Automatic differentiation (`dlgradient`) then gives every derivative the Navier–Stokes equations need, and the loss function penalises:

| Loss term | Meaning |
|---|---|
| **PDE residual** at 2,000 random collocation points | continuity: u_x + v_y = 0; momentum: u·∇u + ∇p − ν∇²u = 0 |
| **Boundary conditions** | no-slip walls, moving lid / inlet–outlet pressure, pressure gauge |
| **Data** (inverse problem only) | match 200 noisy velocity measurements |

Training drives all the terms to zero, so the network becomes a smooth, mesh-free solution of the flow.

## The three cases

| Case | Purpose | Reference |
|---|---|---|
| **1. Poiseuille channel** | flow between two plates, driven by a pressure drop | exact analytical solution |
| **2. Lid-driven cavity, Re = 100** | the standard CFD test: a box whose top wall slides and drives a vortex | own CFD solver, validated against Ghia et al. (1982) |
| **3. Inverse problem** | the same cavity, but with the **viscosity unknown**: learn it from 200 noisy velocity samples (1% noise), starting from a wrong guess 5× too large | true ν = 0.01 |

## Data and preprocessing

The reference flow comes from my own CFD solver rather than a downloaded dataset, so the boundary conditions and parameters are known exactly. `cfd_cavity.m` uses the stream-function–vorticity method with second-order finite differences on an 81 × 81 grid. Against **Ghia et al. (1982)**, the standard benchmark, it agrees to within **0.003** in u and **0.007** in v along the centre lines. The minimum stream function is −0.1030, against Ghia's −0.1034. The PINN inputs are normalised to [−1, 1] inside the computation graph, so derivatives stay in physical units.

## Training improvements (advanced track)

- **Adaptive loss weights:** every 100 iterations, each loss term is re-weighted by the ratio of gradient norms, so no term dominates the training. This is the grad-norm balancing in Wang et al. (2023), *An Expert's Guide to Training PINNs*, section 3.3.
- **Adam, then L-BFGS:** 3,000 Adam iterations (`adamupdate`, decaying learning rate) find the right region, then up to 2,500 L-BFGS iterations (`lbfgsupdate`) converge precisely. **This mattered most.** With 6,000 Adam iterations alone the cavity error stayed above 50%. Adding L-BFGS brought it down to about 10%.
- **Log-viscosity** for the inverse problem, which keeps ν positive and makes the optimisation better scaled.

## Results

Official results are from the **MATLAB** implementation (Deep Learning Toolbox, laptop CPU). The Python column is the PyTorch reference run of the same method.

| Case | MATLAB result | MATLAB training time | Python reference |
|---|---|---|---|
| Poiseuille vs exact solution | **5.5%** relative L2 error in u; max \|v\| = 0.002 | 875 s | 1.7% |
| Cavity, fixed weights | **21.6%** velocity error vs CFD | 1,893 s | 11.1% |
| Cavity, adaptive weights | **14.4%** velocity error vs CFD | 1,622 s | 9.4% |
| Inverse problem (viscosity) | ν found = **0.00852** (true 0.0100, **14.8% error**); flow error **4.7%** | 2,406 s | ν = 0.0082 (18% error) |
| CFD solver (reference) | matches Ghia within 0.003 (u), 0.007 (v) | **5.1 s** | 6.4 s |

Once trained, the PINN evaluates the whole 81 × 81 flow field in **0.28 s**.

![MATLAB cavity results](figures/matlab_cavity.png)

**What the results show:**
- **Adaptive loss weighting clearly helps.** In MATLAB it cut the cavity error by a third, from 21.6% to 14.4%, and trained faster. With fixed weights, the network under-fits the boundary conditions: its boundary loss stays higher throughout training, and the centre-line velocity dip reaches only −0.14 instead of the benchmark −0.25. The adaptive run gets to −0.19.
- **The PINN finds the right flow structure**, including the main vortex near (0.62, 0.74) and the small secondary eddy in the bottom-right corner. The remaining error is concentrated at the **two top corners**, where the lid's velocity jumps from 1 to 0. That's a mathematical singularity, which a smooth network can't represent exactly.
- **For a single forward problem, traditional CFD is far faster:** 5 s against about 27 minutes, and more accurate. A PINN pays off when you need what CFD can't easily give: **inverse problems** (finding unknown parameters from measurements), **mesh-free** solutions on awkward geometries, or a trained model that evaluates the flow anywhere in a fraction of a second.
- **The inverse problem works, and was still improving when training stopped.** Starting from a guess 5× too large (ν = 0.05), the network learned ν = 0.00852 from just 200 noisy measurements, within 15% of the true 0.01 (Reynolds number 117 instead of 100). The learned viscosity undershoots to about 0.0084 around iteration 6,000, then climbs back towards the true value (0.00839 → 0.00845 → 0.00852 over the last 500 iterations). Longer training or L-BFGS should close the remaining gap. The sparse data also helped the flow field itself: **4.7% error**, the best of all the cavity runs.
- **MATLAB vs Python:** for the forward problems, the MATLAB errors are about 1.5–3× higher (the inverse problem did better in MATLAB). The most likely cause is the L-BFGS stage. MATLAB's network trains in single precision, where L-BFGS's line search tends to stop early. Random initialisation also differs between the two. Double-precision training is the obvious next experiment.

## Two implementations

| Folder | What | Status |
|---|---|---|
| `matlab/` | **Competition deliverable:** Deep Learning Toolbox (`dlnetwork`, `dlarray`, `dlgradient`, `adamupdate`, `lbfgsupdate`) | run in MATLAB; produces the official results above |
| `python/` | PyTorch reference used to check the formulation and produce the results above | run and verified |

Both use the same equations, network sizes (5 × 50 tanh for the cavity, 4 × 40 for Poiseuille), collocation points, loss weighting and training schedule. **Expect the MATLAB numbers to be similar but not identical**, because of random initialisation and differences between the optimisers.

## How to run (MATLAB R2023b or later, Deep Learning Toolbox)

```matlab
cd matlab
run_all                   % or step by step:
cfd_cavity                % reference CFD + Ghia validation (seconds)
pinn_poiseuille           % PINN vs exact solution
pinn_cavity               % PINN vs CFD: fixed vs adaptive weights (longest step)
pinn_inverse_viscosity    % learn the unknown viscosity
```

Python reference: `pip install torch numpy scipy matplotlib`, then `python python/cfd_cavity.py`, `python python/pinn.py cavity_adaptive` (also `poiseuille`, `cavity_fixed`, `cavity_inverse`) and `python python/make_figures.py`.

## Project structure

```
├── matlab/
│   ├── run_all.m                  runs everything
│   ├── cfd_cavity.m               reference CFD solver + Ghia validation + preprocessing
│   ├── pinn_poiseuille.m          case 1
│   ├── pinn_cavity.m              case 2 (fixed vs adaptive weights, plots, CFD comparison)
│   ├── pinn_inverse_viscosity.m   case 3
│   ├── trainCavity.m              training loop (Adam + L-BFGS, adaptive weights, inverse option)
│   ├── nsResidual.m               Navier–Stokes residuals with dlgradient
│   ├── createPINN.m  predictUVP.m  gradNorm.m
├── python/                        PyTorch reference (pinn.py, cfd_cavity.py, make_figures.py)
├── data/                          CFD reference solution
├── results/                       Python reference results (JSON / NPZ)
└── figures/
```

## Limitations and next steps

- Steady 2-D laminar flow only (Re = 100). Higher Reynolds numbers and unsteady flow are much harder for PINNs.
- Single-seed comparisons. Fixed vs adaptive weights should be repeated over several seeds.
- Next: double-precision training in MATLAB, hard-coding the boundary conditions into the network output, Fourier-feature inputs, causal/curriculum training (Wang et al. 2023), and L-BFGS for the inverse problem.

## References

1. Wang, S. et al. (2023). *An Expert's Guide to Training Physics-informed Neural Networks.* arXiv:2308.08468.
2. Raissi, M., Perdikaris, P., Karniadakis, G. E. (2019). Physics-informed neural networks. *J. Comput. Phys.* 378, 686–707.
3. Ghia, U., Ghia, K. N., Shin, C. T. (1982). High-Re solutions for incompressible flow using the Navier–Stokes equations and a multigrid method. *J. Comput. Phys.* 48, 387–411.

## AI disclosure

An AI assistant (Claude) wrote the code and drafted this README under the author's direction. The author chose the cases, ran and reviewed the code, and checked the results against the engineering principles.

## Author

Lakshmi Khanthn, Mechanical Engineering, Universiti Teknologi PETRONAS

## License

MIT
