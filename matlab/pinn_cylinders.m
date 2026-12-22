%% PINN for flow through a periodic array of cylinders (the Challenge 252 cover image)
% Steady Navier-Stokes with a body force G driving the flow in x. Periodicity is
% built into the network with Fourier-feature inputs; no-slip is imposed on the
% cylinder surfaces; the PDE residual is evaluated only in the fluid.
% Requires ../data/cylinders_cfd.mat (cfd_cylinders.m). Deep Learning Toolbox R2023b+.
clear; close all; rng(0)
if ~isfile("../data/cylinders_cfd.mat"), cfd_cylinders; end
S = load("../data/cylinders_cfd.mat"); cyl = S.cyl;
L = cyl.L; H = cyl.H; R = cyl.R; nu = cyl.nu; G = cyl.G; C = cyl.C; m = 2;
net = createPINN(64, 5, 4*m);

% collocation points in the fluid only
P = rand(2, 12000) .* [L; H];
d = inf(1, size(P,2));
for k = 1:size(C,1), d = min(d, hypot(P(1,:) - C(k,1), P(2,:) - C(k,2)) - R); end
P = P(:, d > 0); P = P(:, 1:4000);
Xc = dlarray(single(P(1,:)), "CB"); Yc = dlarray(single(P(2,:)), "CB");
% no-slip points on the cylinder surfaces (inside the domain)
th = linspace(0, 2*pi, 121); th(end) = [];
W = [];
for k = 1:size(C,1), W = [W, [C(k,1) + R*cos(th); C(k,2) + R*sin(th)]]; end %#ok<AGROW>
W = W(:, W(1,:) >= 0 & W(1,:) <= L & W(2,:) >= 0 & W(2,:) <= H);
bc.Z  = dlarray(single(periodicFeatures(W(1,:), W(2,:), L, H, m)), "CB");
bc.Z0 = dlarray(single(periodicFeatures(1, 2, L, H, m)), "CB");          % pressure gauge
geo = struct("L", L, "H", H, "m", m, "nu", nu, "G", G);

lam = struct("pde", 1, "bc", 1);
avgG = []; avgSq = []; hist = [];
tic
for it = 1:3000
    if mod(it-1, 100) == 0
        n = dlfeval(@gradNormsCyl, net, Xc, Yc, bc, geo);
        lam.pde = 0.9*lam.pde + 0.1*(n(1)+n(2))/n(1);
        lam.bc  = 0.9*lam.bc  + 0.1*(n(1)+n(2))/n(2);
    end
    [loss, grads, parts] = dlfeval(@cylLoss, net, Xc, Yc, bc, geo, lam);
    [net, avgG, avgSq] = adamupdate(net, grads, avgG, avgSq, it, 1e-3*0.9^(it/1000));
    if mod(it, 250) == 0
        hist = [hist; it parts]; %#ok<AGROW>
        fprintf("it %d  pde %.2e  bc %.2e\n", it, parts(1), parts(2));
    end
end
lossFcn = @(net) dlfeval(@cylLossLBFGS, net, Xc, Yc, bc, geo, lam);
state = [];
for k = 1:2500
    [net, state] = lbfgsupdate(net, lossFcn, state);
    if state.LineSearchStatus == "failed", break; end
end
trainTime = toc;

% compare with CFD on the fluid nodes
Zg = periodicFeatures(cyl.X(:)', cyl.Y(:)', L, H, m);
UVP = extractdata(predict(net, dlarray(single(Zg), "CB")));
U = reshape(UVP(1,:), size(cyl.X)); V = reshape(UVP(2,:), size(cyl.X));
f = cyl.fluid;
relErr = norm(hypot(U(f) - cyl.U(f), V(f) - cyl.V(f))) / norm(hypot(cyl.U(f), cyl.V(f)));
fprintf("Cylinders: relative L2 velocity error vs CFD = %.2f%%, superficial velocity PINN %.4f vs CFD %.4f, training %.0f s\n", ...
        100*relErr, sum(U(f))/numel(U), mean(cyl.U(:)), trainTime);

Um = U; Um(~f) = NaN; Uc = cyl.U; Uc(~f) = NaN;
figure(Position=[100 100 1200 800]); tiledlayout(3, 1)
nexttile; contourf(cyl.X, cyl.Y, Uc, 30, "LineColor","none"); colormap(jet); colorbar; axis equal tight
title("CFD x-velocity"); clim([0 max(Uc(:))])
nexttile; contourf(cyl.X, cyl.Y, Um, 30, "LineColor","none"); colorbar; axis equal tight
title(sprintf("PINN x-velocity (%.1f%% error)", 100*relErr)); clim([0 max(Uc(:))])
nexttile; E = hypot(U - cyl.U, V - cyl.V); E(~f) = NaN;
contourf(cyl.X, cyl.Y, E, 30, "LineColor","none"); colorbar; axis equal tight; title("|PINN - CFD|")
save("../results/matlab_cylinders.mat", "relErr", "trainTime", "U", "V", "hist")

% ------------------------------------------------------------------ local functions
function L_ = terms(net, Xc, Yc, bc, g)
Z = periodicFeatures(Xc, Yc, g.L, g.H, g.m);
UVP = forward(net, Z);
u = UVP(1,:); v = UVP(2,:); p = UVP(3,:);
gu = dlgradient(sum(u,"all"), {Xc, Yc}, EnableHigherDerivatives=true);
gv = dlgradient(sum(v,"all"), {Xc, Yc}, EnableHigherDerivatives=true);
gp = dlgradient(sum(p,"all"), {Xc, Yc}, EnableHigherDerivatives=true);
u_xx = dlgradient(sum(gu{1},"all"), Xc, EnableHigherDerivatives=true);
u_yy = dlgradient(sum(gu{2},"all"), Yc, EnableHigherDerivatives=true);
v_xx = dlgradient(sum(gv{1},"all"), Xc, EnableHigherDerivatives=true);
v_yy = dlgradient(sum(gv{2},"all"), Yc, EnableHigherDerivatives=true);
rc = gu{1} + gv{2};
rx = u.*gu{1} + v.*gu{2} + gp{1} - g.nu*(u_xx + u_yy) - g.G;     % body force drives the flow
ry = u.*gv{1} + v.*gv{2} + gp{2} - g.nu*(v_xx + v_yy);
L_.pde = mean(rc.^2,"all") + mean(rx.^2,"all") + mean(ry.^2,"all");
Wb = forward(net, bc.Z); P0 = forward(net, bc.Z0);
L_.bc = mean(Wb(1:2,:).^2, "all") + sum(P0(3,:).^2, "all");
end

function [loss, grads, parts] = cylLoss(net, Xc, Yc, bc, g, lam)
L_ = terms(net, Xc, Yc, bc, g);
loss = lam.pde*L_.pde + lam.bc*L_.bc;
grads = dlgradient(loss, net.Learnables);
parts = double([extractdata(L_.pde) extractdata(L_.bc)]);
end

function [loss, grads] = cylLossLBFGS(net, Xc, Yc, bc, g, lam)
[loss, grads] = cylLoss(net, Xc, Yc, bc, g, lam);
end

function n = gradNormsCyl(net, Xc, Yc, bc, g)
L_ = terms(net, Xc, Yc, bc, g);
n = [gradNorm(dlgradient(L_.pde, net.Learnables, RetainData=true)), gradNorm(dlgradient(L_.bc, net.Learnables))] + 1e-12;
end
