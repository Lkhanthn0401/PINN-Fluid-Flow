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
| **4. Flow through a cylinder array** | the geometry on the Challenge cover image: a periodic, staggered array of cylinders, like a tube bank or porous rock | own CFD solver (grid-converged) |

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
| Cylinder array vs CFD | **5.10%** velocity error; superficial velocity 0.330 vs CFD 0.350 | 3,985 s | 5.1% |
| CFD solver (reference) | cavity: matches Ghia within 0.003 (u), 0.007 (v); cylinders: 10,162 steps | **5.1 s** (cavity), **14.7 s** (cylinders) | 6.4 s |

Once trained, the PINN evaluates the whole 81 × 81 flow field in **0.28 s**.

![MATLAB cavity results](figures/matlab_cavity.png)

**What the results show:**
- **Adaptive loss weighting clearly helps.** In MATLAB it cut the cavity error by a third, from 21.6% to 14.4%, and trained faster. With fixed weights, the network under-fits the boundary conditions: its boundary loss stays higher throughout training, and the centre-line velocity dip reaches only −0.14 instead of the benchmark −0.25. The adaptive run gets to −0.19.
- **The PINN finds the right flow structure**, including the main vortex near (0.62, 0.74) and the small secondary eddy in the bottom-right corner. The remaining error is concentrated at the **two top corners**, where the lid's velocity jumps from 1 to 0. That's a mathematical singularity, which a smooth network can't represent exactly.
- **For a single forward problem, traditional CFD is far faster:** 5 s against about 27 minutes, and more accurate. A PINN pays off when you need what CFD can't easily give: **inverse problems** (finding unknown parameters from measurements), **mesh-free** solutions on awkward geometries, or a trained model that evaluates the flow anywhere in a fraction of a second.
- **The inverse problem works, and was still improving when training stopped.** Starting from a guess 5× too large (ν = 0.05), the network learned ν = 0.00852 from just 200 noisy measurements, within 15% of the true 0.01 (Reynolds number 117 instead of 100). The learned viscosity undershoots to about 0.0084 around iteration 6,000, then climbs back towards the true value (0.00839 → 0.00845 → 0.00852 over the last 500 iterations). Longer training or L-BFGS should close the remaining gap. The sparse data also helped the flow field itself: **4.7% error**, the best of all the cavity runs.
- **The cylinder array is the best forward result: 5.1% in both MATLAB and Python.** The periodic Fourier-feature inputs build the repeating geometry into the network, so it only has to learn the flow inside one cell. That suggests encoding known structure into the network matters more than training longer.
- **MATLAB vs Python:** for the cavity and channel, the MATLAB errors are about 1.5–3× higher (the inverse problem did better in MATLAB, and the cylinder array matched exactly). The most likely cause is the L-BFGS stage. MATLAB's network trains in single precision, where L-BFGS's line search tends to stop early. Random initialisation also differs between the two. Double-precision training is the obvious next experiment.

## Case 4: flow through a periodic cylinder array

![Cylinder array](figures/pinn_cylinders.png)

This case matches the Challenge's cover image. Fluid is driven through a staggered array of cylinders (radius 0.9, cell 8 × 4) by a pressure gradient, modelled as a body force G. The array repeats forever in x and y.

**New techniques:**
- **Exact periodicity with Fourier features.** The network never sees x and y directly, only cos/sin(2πkx/L) and cos/sin(2πky/H) for k = 1, 2. Its output is therefore periodic **by construction**, so no loss term is needed for the periodic boundaries (Wang et al. 2023, sec. 4.1).
- **Physics only where the fluid is.** Collocation points are sampled outside the cylinders, and no-slip is imposed on 120 points around each cylinder surface.

**Reference CFD** (`cfd_cylinders.m`):
- **Method:** finite differences, FFT pressure projection, and Brinkman penalisation for the solid cylinders.
- **Grid convergence:** the superficial velocity is 0.3654, 0.3538 and 0.3496 on the 128, 192 and 256-wide grids. The 256 × 128 reference is within about 2% of the grid-converged value.

**Result:** the PINN reproduces the flow, including the jets squeezing between the cylinders and the slow wakes behind them, with **5.10% velocity error in MATLAB** (66 min training on a laptop CPU), exactly matching the Python reference. The flow rate (superficial velocity) is 0.330 against 0.350 for the CFD, about 5.5% low. The MATLAB CFD reproduced the Python reference flow rate exactly (0.3496). The largest errors sit on the cylinder flanks, where the velocity gradients are steepest.

## Two implementations

| Folder | What | Status |
|---|---|---|
| `matlab/` | **Competition deliverable:** Deep Learning Toolbox (`dlnetwork`, `dlarray`, `dlgradient`, `adamupdate`, `lbfgsupdate`) | run in MATLAB; produces the official results above |
| `python/` | PyTorch reference used to check the formulation and produce the results above | run and verified |

Both use the same equations, network sizes (5 × 50 tanh for the cavity, 4 × 40 for Poiseuille, 5 × 64 for the cylinders), collocation points, loss weighting and training schedule. **Expect the MATLAB numbers to be similar but not identical**, because of random initialisation and differences between the optimisers.

## How to run (MATLAB R2023b or later, Deep Learning Toolbox)

```matlab
cd matlab
run_all                   % or step by step:
cfd_cavity                % reference CFD + Ghia validation (seconds)
pinn_poiseuille           % PINN vs exact solution
pinn_cavity               % PINN vs CFD: fixed vs adaptive weights (longest step)
pinn_inverse_viscosity    % learn the unknown viscosity
cfd_cylinders             % cylinder-array reference CFD
pinn_cylinders            % PINN for the cylinder array (cover-image geometry)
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
│   ├── cfd_cylinders.m            cylinder-array CFD (Brinkman penalisation, FFT projection)
│   ├── pinn_cylinders.m           case 4 (Fourier-feature periodic PINN)
│   ├── periodicFeatures.m         exact-periodicity input embedding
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
