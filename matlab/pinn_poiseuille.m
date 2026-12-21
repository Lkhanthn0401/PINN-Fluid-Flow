%% PINN for plane Poiseuille flow (channel between two plates), validated against the exact solution
% Domain 0 <= x <= 2, 0 <= y <= 1, nu = 0.01, pressure drop G = 0.04 per unit length.
% The network sees only the physics: Navier-Stokes + no-slip walls + inlet/outlet pressure.
% Exact answer: u = G/(2 nu) y (H - y), v = 0, so u_max = 0.5 at the centre line.
clear; close all; rng(0)
L = 2; H = 1; nu = 0.01; G = 0.04; lo = [0;0]; hi = [L;H];
net = createPINN(40, 4);

P  = rand(2, 2000) .* [L; H];
Xc = dlarray(single(P(1,:)), "CB"); Yc = dlarray(single(P(2,:)), "CB");
s = linspace(0, 1, 101); z = zeros(size(s)); o = ones(size(s));
toZ = @(xy) dlarray(single(2*(xy - lo)./(hi - lo) - 1), "CB");
bc.wall   = toZ([s*L s*L; z o*H]);
bc.inlet  = toZ([z; s*H]);
bc.outlet = toZ([o*L; s*H]);
bc.pIn = single(G*L);

lam = struct("pde", 1, "bc", 1);
avgG = []; avgSq = []; numIter = 5000; hist = zeros(numIter, 2);
tic
for it = 1:numIter
    if mod(it-1, 100) == 0                       % adaptive loss weights
        n = dlfeval(@gradNorms, net, Xc, Yc, bc, nu, lo, hi);
        lam.pde = 0.9*lam.pde + 0.1*(n(1)+n(2))/n(1);
        lam.bc  = 0.9*lam.bc  + 0.1*(n(1)+n(2))/n(2);
    end
    [loss, grads, parts] = dlfeval(@poiseuilleLoss, net, Xc, Yc, bc, nu, lo, hi, lam);
    [net, avgG, avgSq] = adamupdate(net, grads, avgG, avgSq, it, 1e-3*0.9^(it/1000));
    hist(it,:) = parts;
    if mod(it, 500) == 0, fprintf("it %d  pde %.2e  bc %.2e\n", it, parts(1), parts(2)); end
end
lossFcn = @(net) dlfeval(@lbfgsLoss, net, Xc, Yc, bc, nu, lo, hi, lam);
state = [];
for k = 1:300
    [net, state] = lbfgsupdate(net, lossFcn, state);
    if state.LineSearchStatus == "failed", break; end
end
trainTime = toc;

[Xg, Yg] = meshgrid(linspace(0, L, 81), linspace(0, H, 41));
[u, v] = predictUVP(net, Xg, Yg, lo, hi);
uExact = G/(2*nu) * Yg .* (H - Yg);
relErr = norm(u - uExact, "fro") / norm(uExact, "fro");
fprintf("Poiseuille: relative L2 error in u = %.2f%%, max |v| = %.1e, training %.0f s\n", 100*relErr, max(abs(v(:))), trainTime);

figure; tiledlayout(1, 3)
nexttile; contourf(Xg, Yg, u, 20, "LineColor", "none"); colorbar; title("PINN u(x,y)"); axis equal tight
nexttile; plot(u(:,41), Yg(:,41), "LineWidth", 2); hold on; plot(uExact(:,41), Yg(:,41), "k--")
xlabel("u at x = 1"); ylabel("y"); legend("PINN", "Exact"); grid on
nexttile; semilogy(hist); legend("PDE", "BC"); xlabel("Adam iteration"); title("Training losses"); grid on
save("../results/matlab_poiseuille.mat", "relErr", "trainTime", "u", "uExact", "Xg", "Yg")

function L = terms(net, Xc, Yc, bc, nu, lo, hi)
[rc, rx, ry] = nsResidual(net, Xc, Yc, nu, lo, hi);
L.pde = mean(rc.^2, "all") + mean(rx.^2, "all") + mean(ry.^2, "all");
W = forward(net, bc.wall); I = forward(net, bc.inlet); O = forward(net, bc.outlet);
L.bc = mean(W(1:2,:).^2, "all") + mean((I(3,:) - bc.pIn).^2, "all") + mean(O(3,:).^2, "all") ...
     + mean(I(2,:).^2, "all") + mean(O(2,:).^2, "all");
end

function [loss, grads, parts] = poiseuilleLoss(net, Xc, Yc, bc, nu, lo, hi, lam)
L = terms(net, Xc, Yc, bc, nu, lo, hi);
loss = lam.pde*L.pde + lam.bc*L.bc;
grads = dlgradient(loss, net.Learnables);
parts = double([extractdata(L.pde) extractdata(L.bc)]);
end

function [loss, grads] = lbfgsLoss(net, Xc, Yc, bc, nu, lo, hi, lam)
[loss, grads] = poiseuilleLoss(net, Xc, Yc, bc, nu, lo, hi, lam);
end

function n = gradNorms(net, Xc, Yc, bc, nu, lo, hi)
L = terms(net, Xc, Yc, bc, nu, lo, hi);
n = [gradNorm(dlgradient(L.pde, net.Learnables, RetainData=true)), gradNorm(dlgradient(L.bc, net.Learnables))] + 1e-12;
end
