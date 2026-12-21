%% Run the whole project (MATLAB R2023b+ with Deep Learning Toolbox)
cfd_cavity                % 1. reference CFD + validation against Ghia et al. (seconds)
pinn_poiseuille           % 2. PINN vs exact solution (a few minutes)
pinn_cavity               % 3. PINN vs CFD, fixed vs adaptive weights (longest step)
pinn_inverse_viscosity    % 4. inverse problem: learn the viscosity
