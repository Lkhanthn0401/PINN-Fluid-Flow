function net = createPINN(width, depth)
%CREATEPINN Multilayer perceptron (x, y) -> (u, v, p) with tanh activations.
%   tanh is smooth, so the second derivatives in the Navier-Stokes residual exist.
layers = featureInputLayer(2, Normalization="none");
for i = 1:depth
    layers = [layers; fullyConnectedLayer(width); tanhLayer]; %#ok<AGROW>
end
layers = [layers; fullyConnectedLayer(3)];
net = dlnetwork(layers);
end
