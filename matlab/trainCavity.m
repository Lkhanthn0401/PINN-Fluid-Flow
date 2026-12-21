function out = trainCavity(opts)
%TRAINCAVITY Train a PINN for the steady lid-driven cavity at Re = 100.
%   out = trainCavity()                       forward problem, adaptive loss weights
%   out = trainCavity(adaptive=false)         forward problem, fixed weights (baseline)
%   out = trainCavity(inverse=true)           inverse problem: learn the viscosity from
%                                             200 noisy velocity samples
%   Requires ../data/cavity_cfd_re100.mat (run cfd_cavity.m first) and
%   Deep Learning Toolbox R2023b or later (lbfgsupdate).
arguments
    opts.adaptive (1,1) logical = true
    opts.inverse  (1,1) logical = false
    opts.numIter  (1,1) double = 3000      % Adam iterations
    opts.lbfgsIter (1,1) double = 2500     % L-BFGS iterations (forward problem only)
    opts.nColloc  (1,1) double = 2000
    opts.nData    (1,1) double = 200
    opts.noise    (1,1) double = 0.01
    opts.nuGuess  (1,1) double = 0.05
    opts.lr       (1,1) double = 1e-3
    opts.seed     (1,1) double = 0
end
rng(opts.seed)
S = load("../data/cavity_cfd_re100.mat"); cfd = S.cfd;
lo = [0;0]; hi = [1;1];
net = createPINN(50, 5);

% collocation points (interior) and boundary points
P = rand(2, opts.nColloc);
Xc = dlarray(single(P(1,:)), "CB"); Yc = dlarray(single(P(2,:)), "CB");
s = linspace(0, 1, 201); z = zeros(1,201); o = ones(1,201);
bcXY = [z o s s; s s z o];                      % left, right, bottom, lid
bc.Z  = dlarray(single(2*bcXY - 1), "CB");
bc.u  = dlarray(single([z z z o]), "CB");        % lid moves at u = 1
bc.v  = dlarray(single([z z z z]), "CB");
bc.Z0 = dlarray(single([-1; -1]), "CB");         % pressure gauge p(0,0) = 0

data = [];
if opts.inverse                                  % sparse, noisy "measurements"
    n = numel(cfd.x); idx = randi([2 n-1], 2, opts.nData);
    lin = sub2ind([n n], idx(1,:), idx(2,:));
    data.Z = dlarray(single(2*[cfd.X(lin); cfd.Y(lin)] - 1), "CB");
    data.u = dlarray(single(cfd.U(lin) + opts.noise*randn(1, opts.nData)), "CB");
    data.v = dlarray(single(cfd.V(lin) + opts.noise*randn(1, opts.nData)), "CB");
end
logNu = dlarray(single(log(opts.nuGuess)));
names = ["pde" "bc"]; if opts.inverse, names = [names "data"]; end
for k = names, lam.(k) = 1; end

avgG = []; avgSq = []; avgGn = []; avgSqn = [];
hist = [];
tic
for it = 1:opts.numIter
    if opts.adaptive && mod(it-1, 100) == 0      % grad-norm loss balancing (Wang et al. 2023, sec. 3.3)
        nrm = dlfeval(@termGradNorms, net, Xc, Yc, bc, data, logNu, cfd.nu, opts.inverse);
        tot = sum(cellfun(@(k) nrm.(k), cellstr(names)));
        for k = names, lam.(k) = 0.9*lam.(k) + 0.1*tot/nrm.(k); end
    end
    lr = opts.lr * 0.9^(it/1000);
    [loss, grads, gNu, parts] = dlfeval(@totalLoss, net, Xc, Yc, bc, data, logNu, cfd.nu, lam, opts.inverse);
    [net, avgG, avgSq] = adamupdate(net, grads, avgG, avgSq, it, lr);
    if opts.inverse
        [logNu, avgGn, avgSqn] = adamupdate(logNu, gNu, avgGn, avgSqn, it, lr);
    end
    if mod(it, 250) == 0 || it == 1
        row = struct("iter", it, "loss", double(extractdata(loss)), "pde", double(parts.pde), ...
                     "bc", double(parts.bc), "lam_bc", lam.bc, "nu", double(exp(extractdata(logNu))));
        hist = [hist; row]; %#ok<AGROW>
        fprintf("it %5d  loss %.3e  pde %.3e  bc %.3e  nu %.5f\n", it, row.loss, row.pde, row.bc, row.nu);
    end
end

if ~opts.inverse && opts.lbfgsIter > 0          % polish with L-BFGS
    lossFcn = @(net) dlfeval(@lbfgsLoss, net, Xc, Yc, bc, cfd.nu, lam);
    state = [];
    for k = 1:opts.lbfgsIter
        [net, state] = lbfgsupdate(net, lossFcn, state);
        if state.LineSearchStatus == "failed", break; end
    end
    fprintf("L-BFGS finished: loss %.3e\n", double(extractdata(state.Loss)));
end
out.trainTime = toc;

% compare with CFD on its grid
tic; [U, V] = predictUVP(net, cfd.X, cfd.Y, lo, hi); out.predictTime = toc;
out.relErr = norm(hypot(U - cfd.U, V - cfd.V), "fro") / norm(hypot(cfd.U, cfd.V), "fro");
out.net = net; out.U = U; out.V = V; out.history = struct2table(hist); out.opts = opts;
out.cfdTime = cfd.time;
if opts.inverse
    out.nu = double(exp(extractdata(logNu))); out.nuErrorPct = 100*abs(out.nu/cfd.nu - 1);
    fprintf("Inverse: nu = %.5f (true %.5f), error %.1f%%\n", out.nu, cfd.nu, out.nuErrorPct);
end
fprintf("Relative L2 velocity error vs CFD: %.2f%%  (training %.0f s)\n", 100*out.relErr, out.trainTime);
end

% ------------------------------------------------------------------ local functions
function L = lossTerms(net, Xc, Yc, bc, data, logNu, nuFixed, inverse)
if inverse, nu = exp(logNu); else, nu = nuFixed; end
[rc, rx, ry] = nsResidual(net, Xc, Yc, nu, [0;0], [1;1]);
L.pde = mean(rc.^2, "all") + mean(rx.^2, "all") + mean(ry.^2, "all");
Ub = forward(net, bc.Z); P0 = forward(net, bc.Z0);
L.bc = mean((Ub(1,:) - bc.u).^2, "all") + mean((Ub(2,:) - bc.v).^2, "all") + sum(P0(3,:).^2, "all");
if inverse
    Ud = forward(net, data.Z);
    L.data = mean((Ud(1,:) - data.u).^2, "all") + mean((Ud(2,:) - data.v).^2, "all");
end
end

function [loss, grads, gNu, parts] = totalLoss(net, Xc, Yc, bc, data, logNu, nuFixed, lam, inverse)
L = lossTerms(net, Xc, Yc, bc, data, logNu, nuFixed, inverse);
loss = lam.pde*L.pde + lam.bc*L.bc;
if inverse
    loss = loss + lam.data*L.data;
    [grads, gNu] = dlgradient(loss, net.Learnables, logNu);
else
    grads = dlgradient(loss, net.Learnables); gNu = [];
end
parts = structfun(@extractdata, L, UniformOutput=false);
end

function [loss, grads] = lbfgsLoss(net, Xc, Yc, bc, nu, lam)
L = lossTerms(net, Xc, Yc, bc, [], [], nu, false);
loss = lam.pde*L.pde + lam.bc*L.bc;
grads = dlgradient(loss, net.Learnables);
end

function nrm = termGradNorms(net, Xc, Yc, bc, data, logNu, nuFixed, inverse)
L = lossTerms(net, Xc, Yc, bc, data, logNu, nuFixed, inverse);
nrm.pde = gradNorm(dlgradient(L.pde, net.Learnables, RetainData=true)) + 1e-12;
nrm.bc  = gradNorm(dlgradient(L.bc,  net.Learnables, RetainData=true)) + 1e-12;
if inverse
    nrm.data = gradNorm(dlgradient(L.data, net.Learnables)) + 1e-12;
end
end
