function [u, v, p] = predictUVP(net, X, Y, lo, hi)
%PREDICTUVP Evaluate a trained PINN on numeric coordinate arrays of any shape.
sz = size(X);
Z = 2*([X(:)'; Y(:)'] - lo)./(hi - lo) - 1;
UVP = extractdata(predict(net, dlarray(single(Z), "CB")));
u = reshape(UVP(1,:), sz); v = reshape(UVP(2,:), sz); p = reshape(UVP(3,:), sz);
end
