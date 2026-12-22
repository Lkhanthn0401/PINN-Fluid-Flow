function Z = periodicFeatures(X, Y, L, H, m)
%PERIODICFEATURES Fourier features cos/sin(2 pi k x / L), cos/sin(2 pi k y / H), k = 1..m.
%   A network that only sees these inputs is EXACTLY periodic in x and y, so the
%   periodic boundary conditions need no loss term (Wang et al. 2023, sec. 4.1).
parts = cell(1, 4*m);
for k = 1:m
    ax = 2*pi*k*X/L; ay = 2*pi*k*Y/H;
    parts(4*k-3:4*k) = {cos(ax), sin(ax), cos(ay), sin(ay)};
end
Z = cat(1, parts{:});
end
