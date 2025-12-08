import torch
from torch import nn
from torch import optim
from torch.utils.data import DataLoader
from torch.utils.data import TensorDataset

class LogLikelihoodLoss(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, mu, var, x):
        logvar = torch.log(var)
        minus_log_likelihood = torch.sum( (x - mu)**2 / (2 * var) + logvar/2, axis=-1) # ignoring log(2*pi)/2
        return torch.mean(minus_log_likelihood)

class MSELoss(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, ypred, ytrue):
        return torch.mean(
            torch.sum(
                (ypred - ytrue)**2,
                axis=-1),
            axis=0)
        
class RMSELoss(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, ypred, ytrue, eps=1e-8):
        return torch.sqrt(eps +
            torch.mean(
                torch.sum(
                    (ypred - ytrue)**2,
                    axis=-1),
                axis=0)
            )

class CorrelationLoss(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, z, eps=1e-8):
        '''
        Parameters: 
            z [batch, n dim]: embedding of batch in latent space
            eps (float): arbitrary small number to prevent correlation coefficients from diverging
            
        penalize correlation between latent space features
        '''
        npair = z.shape[-1] * (z.shape[-1]-1) / 2
        cov = torch.triu(torch.cov(z.T), diagonal=1) + eps # covariance in latent space
        std = z.std(dim=0)
        stdij = std * std.unsqueeze(1) + eps # variance of each latent space variable
        return torch.sum( torch.abs(cov/stdij) ) / npair # off-diagonal correlation coefficients

class IsometryLoss(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x, z, eps=1e-8):
        '''
        Structure latent space so that distance between any pair of points is the same as in the base space,
        i.e. so that the encoder isometrically projects from the manifold of the input data to the latent space
            - x [batch, nfeat]
            - z [batch, latent_dim]
        '''
        batch_size = len(x)
        npair = batch_size * (batch_size - 1) # double counting, but also double counting in the sum below
        # distance matrix in latent space
        dij_latent = (((z.unsqueeze(1) - z.unsqueeze(0))**2).sum(axis=-1)+eps).sqrt() # [batch, batch,]
        # distance matrix in base space
        dij_base   = (((x.unsqueeze(1) - x.unsqueeze(0))**2).sum(axis=-1)+eps).sqrt() # [batch, batch,]
        return torch.sum((dij_latent - dij_base)**2) / npair

class VAMP2Loss(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, X, Y, epsilon=1e-6, symmetrize=True):
        """
        Compute the VAMP-2 score between two sets of features.

        Args:
            X (torch.Tensor): Features at time t (shape: [N, D]).
            Y (torch.Tensor): Time-lagged features at time t + tau (shape: [N, D]).
            epsilon (float): Regularization constant to prevent division by zero.

        Returns:
            float: Minus the VAMP-2 score.
        """
        N = X.shape[0] # batch size
        
        # Center the data
        X_centered = X - X.mean(dim=0, keepdim=True)
        Y_centered = Y - Y.mean(dim=0, keepdim=True)
        
        # Covariance matrices
        C_00 = (X_centered.t() @ X_centered) / (N - 1)
        C_0t = (X_centered.t() @ Y_centered) / (N - 1)
        C_tt = (Y_centered.t() @ Y_centered) / (N - 1)
        if symmetrize:
            C_0t = (C_0t + C_0t.t()) / 2
        
        # Add regularization
        C_00 += epsilon * torch.eye(C_00.shape[0], device=C_00.device)
        C_tt += epsilon * torch.eye(C_tt.shape[0], device=C_tt.device)
        
        # Compute the inverse square roots of the covariance matrices
        C_00_inv_sqrt = torch.linalg.inv(torch.linalg.cholesky(C_00)).t()
        C_tt_inv_sqrt = torch.linalg.inv(torch.linalg.cholesky(C_tt)).t()
        
        # Compute the generalized correlation matrix
        K = C_00_inv_sqrt @ C_0t @ C_tt_inv_sqrt
        
        # Singular value decomposition
        U, S, V = torch.linalg.svd(K)
        
        # Compute the VAMP-2 score
        vamp2 = torch.sum(S ** 2)
        
        return -vamp2
