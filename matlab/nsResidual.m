function [rc, rx, ry] = nsResidual(net, X, Y, nu, lo, hi)
%NSRESIDUAL Residuals of the steady incompressible Navier-Stokes equations (rho = 1).
%   X, Y   : 1-by-N dlarray ("CB") collocation coordinates, traced by dlfeval
%   nu     : kinematic viscosity (number or dlarray for the inverse problem)
%   lo, hi : 2-by-1 domain bounds; inputs are normalised to [-1, 1] inside the graph,
%            so all derivatives are with respect to the physical coordinates.
%
%   continuity : u_x + v_y = 0
%   x-momentum : u u_x + v u_y + p_x - nu (u_xx + u_yy) = 0
%   y-momentum : u v_x + v v_y + p_y - nu (v_xx + v_yy) = 0

XY = cat(1, X, Y);
Z  = 2*(XY - lo)./(hi - lo) - 1;
UVP = forward(net, Z);
u = UVP(1,:); v = UVP(2,:); p = UVP(3,:);

gu = dlgradient(sum(u,"all"), {X, Y}, EnableHigherDerivatives=true);
gv = dlgradient(sum(v,"all"), {X, Y}, EnableHigherDerivatives=true);
gp = dlgradient(sum(p,"all"), {X, Y}, EnableHigherDerivatives=true);
u_x = gu{1}; u_y = gu{2}; v_x = gv{1}; v_y = gv{2};

u_xx = dlgradient(sum(u_x,"all"), X, EnableHigherDerivatives=true);
u_yy = dlgradient(sum(u_y,"all"), Y, EnableHigherDerivatives=true);
v_xx = dlgradient(sum(v_x,"all"), X, EnableHigherDerivatives=true);
v_yy = dlgradient(sum(v_y,"all"), Y, EnableHigherDerivatives=true);

rc = u_x + v_y;
rx = u.*u_x + v.*u_y + gp{1} - nu.*(u_xx + u_yy);
ry = u.*v_x + v.*v_y + gp{2} - nu.*(v_xx + v_yy);
end
