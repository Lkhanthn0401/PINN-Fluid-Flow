%% Reference CFD: steady lid-driven cavity, Re = 100 (stream function - vorticity)
% Second-order central differences, Thom wall vorticity, explicit pseudo-time
% marching, Poisson equation solved with a pre-factorised sparse matrix.
% Validated against Ghia, Ghia & Shin (1982), J. Comput. Phys. 48, 387-411.
% Output: ../data/cavity_cfd_re100.mat  (used as the reference for the PINN)

clear; close all
n = 81; Re = 100; tol = 1e-7;
h = 1/(n-1); x = linspace(0,1,n); m = n-2;
e = ones(m,1);
lap1 = spdiags([e -2*e e], -1:1, m, m)/h^2;
L = kron(speye(m), lap1) + kron(lap1, speye(m));
dL = decomposition(L);                       % factorise once
psi = zeros(n); w = zeros(n);                % psi(j,i): j = y index, i = x index
dt = 0.8*min(0.25*h^2*Re, h);

tic
for step = 0:200000
    w(1,:)   = -2*psi(2,:)/h^2;              % bottom wall
    w(end,:) = -2*psi(end-1,:)/h^2 - 2/h;    % moving lid, u = 1
    w(:,1)   = -2*psi(:,2)/h^2;
    w(:,end) = -2*psi(:,end-1)/h^2;
    u  =  (psi(3:end,2:end-1) - psi(1:end-2,2:end-1))/(2*h);
    v  = -(psi(2:end-1,3:end) - psi(2:end-1,1:end-2))/(2*h);
    wx = (w(2:end-1,3:end) - w(2:end-1,1:end-2))/(2*h);
    wy = (w(3:end,2:end-1) - w(1:end-2,2:end-1))/(2*h);
    lapw = (w(2:end-1,3:end) + w(2:end-1,1:end-2) + w(3:end,2:end-1) + w(1:end-2,2:end-1) - 4*w(2:end-1,2:end-1))/h^2;
    dw = dt*(-u.*wx - v.*wy + lapw/Re);
    w(2:end-1,2:end-1) = w(2:end-1,2:end-1) + dw;
    psi(2:end-1,2:end-1) = reshape(dL \ (-reshape(w(2:end-1,2:end-1), [], 1)), m, m);
    if mod(step,200) == 0 && max(abs(dw(:)))/dt < tol, break; end
end
cfdTime = toc;

U = zeros(n); V = zeros(n);
U(2:end-1,:) = (psi(3:end,:) - psi(1:end-2,:))/(2*h); U(end,:) = 1;
V(:,2:end-1) = -(psi(:,3:end) - psi(:,1:end-2))/(2*h);

%% Validation against Ghia et al. (1982), Re = 100
G = ghiaData();
c = (n+1)/2;
errU = max(abs(interp1(x, U(:,c), G.y) - G.u));
errV = max(abs(interp1(x, V(c,:), G.x) - G.v));
fprintf("CFD: %d steps, %.1f s. Max deviation from Ghia: u %.4f, v %.4f. psi_min = %.5f\n", ...
        step, cfdTime, errU, errV, min(psi(:)));

%% Pre-processing for the PINN: tidy grid, normalised copy, save
[X, Y] = meshgrid(x, x);
cfd.x = x; cfd.X = X; cfd.Y = Y; cfd.U = U; cfd.V = V; cfd.psi = psi;
cfd.Re = Re; cfd.nu = 1/Re; cfd.time = cfdTime; cfd.ghia = G;
cfd.speedNorm = normalize(hypot(U, V), "range");     % for plotting
if ~isfolder("../data"), mkdir("../data"); end
save("../data/cavity_cfd_re100.mat", "cfd");

figure; tiledlayout(1,2)
nexttile; contourf(X, Y, hypot(U,V), 20, "LineColor","none"); colorbar; axis equal tight
hold on; streamslice(X, Y, U, V, 1.5); title("CFD speed and streamlines, Re = 100")
nexttile; plot(U(:,c), x, "LineWidth", 1.5); hold on; plot(G.u, G.y, "ko")
xlabel("u at x = 0.5"); ylabel("y"); legend("This CFD", "Ghia et al. 1982", "Location","southeast"); grid on

function G = ghiaData()
% Ghia, Ghia & Shin (1982), Tables I and II, Re = 100
G.y = [1 .9766 .9688 .9609 .9531 .8516 .7344 .6172 .5 .4531 .2813 .1719 .1016 .0703 .0625 .0547 0]';
G.u = [1 .84123 .78871 .73722 .68717 .23151 .00332 -.13641 -.20581 -.2109 -.15662 -.1015 -.06434 -.04775 -.04192 -.03717 0]';
G.x = [1 .9688 .9609 .9531 .9453 .9063 .8594 .8047 .5 .2344 .2266 .1563 .0938 .0781 .0703 .0625 0]';
G.v = [0 -.05906 -.07391 -.08864 -.10313 -.16914 -.22445 -.24533 .05454 .17527 .17507 .16077 .12317 .1089 .10091 .09233 0]';
end
