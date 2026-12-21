%% PINN for the lid-driven cavity (Re = 100), compared with CFD and Ghia et al. (1982)
% Trains twice: fixed loss weights (baseline) and adaptive grad-norm weights
% (Wang et al. 2023, "An Expert's Guide to Training PINNs", sec. 3.3).
clear; close all
if ~isfile("../data/cavity_cfd_re100.mat"), cfd_cavity; end
S = load("../data/cavity_cfd_re100.mat"); cfd = S.cfd;

fixed    = trainCavity(adaptive=false);
adaptive = trainCavity(adaptive=true);

T = table(["Fixed weights"; "Adaptive weights"; "CFD (finite difference)"], ...
          100*[fixed.relErr; adaptive.relErr; 0], [fixed.trainTime; adaptive.trainTime; cfd.time], ...
          [fixed.predictTime; adaptive.predictTime; NaN], ...
          VariableNames=["Method" "VelocityErrorPct" "SolveOrTrainTime_s" "PredictTime_s"]);
disp(T)

c = (numel(cfd.x)+1)/2;
figure(Position=[100 100 1300 750]); tiledlayout(2, 3)
nexttile; contourf(cfd.X, cfd.Y, hypot(cfd.U, cfd.V), 20, "LineColor","none"); axis equal tight; colorbar
hold on; streamslice(cfd.X, cfd.Y, cfd.U, cfd.V, 1.2); title("CFD speed")
nexttile; contourf(cfd.X, cfd.Y, hypot(adaptive.U, adaptive.V), 20, "LineColor","none"); axis equal tight; colorbar
hold on; streamslice(cfd.X, cfd.Y, adaptive.U, adaptive.V, 1.2); title("PINN speed (adaptive weights)")
nexttile; contourf(cfd.X, cfd.Y, hypot(adaptive.U - cfd.U, adaptive.V - cfd.V), 20, "LineColor","none")
axis equal tight; colorbar; title("|PINN - CFD|")
nexttile; plot(cfd.U(:,c), cfd.x, "k", LineWidth=1.5); hold on
plot(fixed.U(:,c), cfd.x, "--", LineWidth=1.5); plot(adaptive.U(:,c), cfd.x, LineWidth=1.5)
plot(cfd.ghia.u, cfd.ghia.y, "ko"); xlabel("u at x = 0.5"); ylabel("y"); grid on
legend("CFD", "PINN fixed", "PINN adaptive", "Ghia 1982", Location="southeast")
nexttile; plot(cfd.x, cfd.V(c,:), "k", LineWidth=1.5); hold on
plot(cfd.x, fixed.V(c,:), "--", LineWidth=1.5); plot(cfd.x, adaptive.V(c,:), LineWidth=1.5)
plot(cfd.ghia.x, cfd.ghia.v, "ko"); xlabel("x"); ylabel("v at y = 0.5"); grid on
nexttile; semilogy(fixed.history.iter, fixed.history.pde, "--"); hold on
semilogy(adaptive.history.iter, adaptive.history.pde); semilogy(fixed.history.iter, fixed.history.bc, "--")
semilogy(adaptive.history.iter, adaptive.history.bc); grid on; xlabel("Adam iteration")
legend("PDE fixed", "PDE adaptive", "BC fixed", "BC adaptive"); title("Training losses")
save("../results/matlab_cavity.mat", "T", "fixed", "adaptive")
