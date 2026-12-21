%% Inverse problem: discover the fluid's viscosity from 200 noisy velocity measurements
% The PINN starts from a wrong guess (nu = 0.05, i.e. Re = 20) and learns nu together
% with the flow field, using the Navier-Stokes residual plus the measurements.
clear; close all
if ~isfile("../data/cavity_cfd_re100.mat"), cfd_cavity; end
inv = trainCavity(inverse=true, numIter=8000, nData=200, noise=0.01, nuGuess=0.05);   % Adam only
fprintf("Recovered viscosity %.5f (true 0.01000): error %.1f%%, Reynolds number %.1f\n", ...
        inv.nu, inv.nuErrorPct, 1/inv.nu);
figure; semilogy(inv.history.iter, inv.history.nu, LineWidth=2); hold on; yline(0.01, "k--", "true \nu")
xlabel("Adam iteration"); ylabel("\nu"); title("Viscosity learned by the PINN"); grid on
save("../results/matlab_inverse.mat", "inv")
