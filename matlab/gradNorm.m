function g = gradNorm(gradTable)
%GRADNORM L2 norm of a gradient table returned by dlgradient(loss, net.Learnables).
g = sqrt(sum(cellfun(@(t) sum(extractdata(t).^2, "all"), gradTable.Value)));
end
