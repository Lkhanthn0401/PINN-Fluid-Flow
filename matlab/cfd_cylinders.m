%% Reference CFD: flow through a periodic staggered array of cylinders
% The geometry of the MathWorks Challenge 252 cover image. Domain 8 x 4 (mm in
% plots), doubly periodic, driven by a body force G (= mean pressure gradient).
% Cylinders (radius R) by Brinkman penalisation; 2nd-order central differences;
% FFT pressure projection; marched to steady state.
% Output: ../data/cylinders_cfd.mat
clear; close all
L = 8; H = 4; R = 0.9; nu = 0.1; G = 0.5;
C = [2 2; 6 2; 0 0; 4 0; 8 0; 0 4; 4 4; 8 4];          % cylinder centres

nx = 256; ny = 128; eta = 1e-4; tol = 1e-6;
h = L/nx; hy = H/ny;
x = ((0:nx-1) + 0.5)*h; y = ((0:ny-1) + 0.5)*hy;
[X, Y] = meshgrid(x, y);
dist = inf(size(X));
for k = 1:size(C,1), dist = min(dist, hypot(X - C(k,1), Y - C(k,2)) - R); end
chi = double(dist < 0);
kx = 2*pi/L*[0:nx/2-1, -nx/2:-1]; ky = 2*pi/H*[0:ny/2-1, -ny/2:-1];
[KX, KY] = meshgrid(kx, ky); K2 = KX.^2 + KY.^2; K2(1,1) = 1;
dx  = @(f) (circshift(f,[0 -1]) - circshift(f,[0 1]))/(2*h);
dy  = @(f) (circshift(f,[-1 0]) - circshift(f,[1 0]))/(2*hy);
lap = @(f) (circshift(f,[0 -1]) - 2*f + circshift(f,[0 1]))/h^2 + (circshift(f,[-1 0]) - 2*f + circshift(f,[1 0]))/hy^2;

u = zeros(size(X)); v = u;
dt = 0.2*min(h^2/nu, h/2);
tic
for it = 1:200000
    ru = -(u.*dx(u) + v.*dy(u)) + nu*lap(u) + G;
    rv = -(u.*dx(v) + v.*dy(v)) + nu*lap(v);
    us = (u + dt*ru)./(1 + dt*chi/eta);
    vs = (v + dt*rv)./(1 + dt*chi/eta);
    uh = fft2(us); vh = fft2(vs);
    ph = (1i*KX.*uh + 1i*KY.*vh)./(-K2); ph(1,1) = 0;
    un = real(ifft2(uh - 1i*KX.*ph)); vn = real(ifft2(vh - 1i*KY.*ph));
    change = max(abs(un(:) - u(:)))/dt;
    u = un; v = vn;
    if it > 200 && change < tol, break; end
end
cfdTime = toc;
fluid = dist > 0;
fprintf("Cylinder CFD: %d steps, %.1f s, superficial velocity %.4f, max u %.3f\n", it, cfdTime, mean(u(:)), max(u(:)));

cyl.x = x; cyl.y = y; cyl.X = X; cyl.Y = Y; cyl.U = u; cyl.V = v; cyl.fluid = fluid;
cyl.L = L; cyl.H = H; cyl.R = R; cyl.nu = nu; cyl.G = G; cyl.C = C; cyl.time = cfdTime;
save("../data/cylinders_cfd.mat", "cyl");

U = u; U(~fluid) = NaN;
figure; contourf(X, Y, U, 30, "LineColor", "none"); colormap(jet); colorbar; axis equal tight
title("CFD x-velocity"); xlabel("x"); ylabel("y")
