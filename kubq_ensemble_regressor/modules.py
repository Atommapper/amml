import torch
from torch import nn
from torch import optim
from torch.utils.data import DataLoader
from torch.utils.data import TensorDataset

class VarEncoder(nn.Module):
    def __init__(self, init_dim, middle_dim, final_dim, bias=False, device='cuda', dropout=0, **kwargs):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.LayerNorm(init_dim),
            MLP(init_dim, middle_dim, final_dim, device=device, dropout=0, bias=bias),
        )
        self.mean = nn.Linear(final_dim, final_dim, device=device)
        self.logvar = nn.Linear(final_dim, final_dim, device=device)
    def forward(self, x):
        mu, logvar = self.to_mu_logvar(x)
        return self.reparameterize(mu, logvar)
    def to_mu_logvar(self, x):
        y = self.enc(x)
        mu = self.mean(y)
        logvar = self.logvar(y)
        return mu, logvar
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)  # Calculate standard deviation
        eps = torch.randn_like(std)  # Sample epsilon from a standard normal distribution
        z = mu + eps * std  # Reparameterization step
        return z
    def KLLoss(self, x):
        mu, logvar = self.to_mu_logvar(x)
        # Compute the KL divergence
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=-1)
        return kl_loss.mean()
    
class MLP(nn.Module):
    def __init__(self, init_dim, middle_dim, final_dim, device, dropout=0, bias=True):
        '''
        init_dim: number of dims in input
        middle_dim: list-like of number of dims in intermediate layers
        final_dim: numer of dims of output
        '''
        super().__init__()
        self.device=device
        n_hidden_layer = len(middle_dim)
        self.l0 = nn.Linear(init_dim, middle_dim[0], bias=bias)
        hidden = nn.ModuleList()
        for i in range(n_hidden_layer-1):
            hidden.append(
                    nn.Sequential(
                        nn.Linear(middle_dim[i], middle_dim[i+1], bias=bias),   
                        nn.GELU(), 
                        nn.Dropout(p=dropout)
                        )
                    )
        self.hidden = hidden
        self.lfinal = nn.Linear(middle_dim[-1], final_dim, bias=bias)

    def forward(self, x):
        x.to(self.device)
        h = self.l0(x)
        for l in self.hidden:
            h = l(h)
        h = self.lfinal(h)
        return h
       
class MLPClassifier(nn.Module):
    def __init__(self, nfeat, device, nclass, latent_dim=1024, n_hidden_layer=2, dropout=0.0, 
                 label_smoothing=1e-4, bias=True):
        """
        Args:
            nfeat: number of input features
            device: cpu or gpu
            nclass: number of classes
        """
        super().__init__()
        self.device = device
        self.nclass = nclass

        # Build the network
        ndim_hidden = [latent_dim for _ in range(n_hidden_layer)]
        self.norm = nn.LayerNorm(nfeat)
        self.mlp = MLP(nfeat, ndim_hidden, nclass, device=device, dropout=dropout, bias=bias)
        self.sm = nn.Softmax(-1)
        
        # classification loss
        self.XEntLoss = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    def forward(self, z):
        z.to(self.device)
        x = self.norm(z)
        x = self.mlp(x)
        return self.sm(x)
    def accuracy(self, probs, labels):
        pred_labels = probs.argmax(axis=1)
        return (pred_labels==labels).sum() / labels.shape[0]

class Propagator(nn.Module):
    def __init__(self, nfeat, width, depth, device="cuda", dropout=0):
        super().__init__()
        middle_dim = [width for _ in range(depth)]
        self.pred_mu = MLP(init_dim=nfeat, middle_dim=middle_dim, final_dim=nfeat, device=device)
        self.pred_logvar = MLP(init_dim=nfeat, middle_dim=middle_dim, final_dim=nfeat, device=device)
        self.prop_loss = LogLikelihoodLoss()
    def forward(self, z):
        mu_dz = self.pred_mu(z) # mu_dz assumed to be a *step*
        logvar = self.pred_logvar(z)
        var = torch.exp(logvar)
        return z+mu_dz, var

class AttClassifier(nn.Module):
    def __init__(self, nfeat, device, nclass, ndim=256, label_smoothing=1e-4, seq_dim=0, 
                 batch_dim=1, **kwargs):
        """
        Args:
            nfeat: number of input features
            device: cpu or gpu
            nclass: number of classes
        """
        super().__init__()
        self.device = device
        self.nclass = nclass
        self.sq_ndim = torch.sqrt(torch.tensor(ndim))
        assert seq_dim==0
        self.seq_dim = seq_dim
        self.batch_dim = batch_dim

        # Build the network
        self.Q = nn.Linear(nfeat, ndim, bias=False)
        self.K = nn.Linear(nfeat, ndim, bias=False)
        self.V = nn.Linear(nfeat, ndim, bias=False)
        self.pool = lambda x: torch.max(x, axis=seq_dim).values # softmax, mean, max, softmax w/ learnable temp,...
        self.to_logits = nn.Linear(ndim, nclass,)
        self.sm = nn.Softmax(-1)
        
        # classification loss
        self.XEntLoss = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    def forward(self, z):
        '''
        z: torch.Tensor, [batch, seq, h] or [seq, batch, h]?
        '''
        z.to(self.device)
        q = self.Q(z)
        k = self.K(z)
        v = self.V(z)
        
        att = self.sm(torch.einsum('ibx,jbx->ijb', q, k) / self.sq_ndim)
        z = torch.einsum('ijb,jbk->ibk', att, v)
        # att = self.sm(torch.einsum('bix,bjx->bij', q, k) / torch.sqrt(self.ndim))
        # z = torch.einsum('bij,bjk->bik', att, v)
        z = self.pool(z) # [batch, h]
        l = self.to_logits(z) # [batch, nclass]
        
        return self.sm(l) # [batch, nclass]
    def accuracy(self, probs, labels):
        pred_labels = probs.argmax(axis=-1)
        return (pred_labels==labels).sum() / len(labels)
    
class EnsembleRegressor(nn.Module):
    def __init__(self, nfeat, device, ndim_out, ndim=256, seq_dim=0, batch_dim=1, depth=1, bias=True, **kwargs):
        """
        Args:
            nfeat: number of input features
            ndim: width
            device: cpu or gpu
            nclass: dimensionality of target
        """
        super().__init__()
        self.device = device
        self.ndim_out = ndim_out
        self.sq_ndim = torch.sqrt(torch.tensor(ndim))
        assert seq_dim==0
        self.seq_dim = seq_dim
        self.batch_dim = batch_dim

        # Build the network
        self.Q = nn.Linear(nfeat, ndim, bias=False)
        self.K = nn.Linear(nfeat, ndim, bias=False)
        self.V = nn.Linear(nfeat, ndim, bias=False)
        self.sm = nn.Softmax(-1)
        self.pool = lambda x: torch.mean(x, axis=seq_dim) # mean, max, sum,...
        self.norm = nn.LayerNorm(ndim)
        self.to_output = MLP(ndim, [ndim for _ in range(depth)], ndim_out, bias=bias, device=device)
    def forward(self, z):
        '''
        z: torch.Tensor, [batch, seq, h] or [seq, batch, h]?
        '''
        z.to(self.device)
        q = self.Q(z)
        k = self.K(z)
        v = self.V(z)
        
        att = self.sm(torch.einsum('ibx,jbx->ijb', q, k) / self.sq_ndim)
        z = torch.einsum('ijb,jbk->ibk', att, v)
        z = self.pool(z) # [batch, h]
        l = self.to_output(self.norm(z)) # [batch, ndim_out]
        
        return l # [batch, ndim_out]
    def MSELoss(self, ypred, ytrue):
        '''
        ypred, ytrue: torch.Tensor, [batch, ..., ndim_out]
        '''
        return torch.mean((ypred - ytrue)**2)
    def RMSELoss(self, ypred, ytrue):
        '''
        ypred, ytrue: torch.Tensor, [batch, ..., ndim_out]
        '''
        return torch.mean((ypred - ytrue)**2).sqrt()

class StdNormalRegressor(nn.Module):
    def __init__(self, init_dim, middle_dim, final_dim, device, dropout=0, bias=True,):
        '''
        init_dim: number of dims in input
        middle_dim: list-like of number of dims in intermediate layers
        final_dim: numer of dims of output
        '''
        super().__init__()
        self.device=device
        self.norm = nn.LayerNorm(init_dim)
        self.mu = MLP(init_dim, middle_dim, final_dim, device, dropout, bias)
        self.logvar = MLP(init_dim, middle_dim, final_dim, device, dropout, bias)
    def forward(self, x):
        x.to(self.device)
        h = self.norm(x)
        mu, logvar = self.mu(h), self.logvar(h)
        var = torch.exp(logvar)
        return mu, var
    def loglikelihood_loss(self, mu, var, targets, eps=1e-8):
        '''
        mu = torch.Tensor [..., ndim]
        var = torch.Tensor [..., ndim]
        targets = torch.Tensor [..., ndim, nsamp]
        '''
        mu, var = mu.unsqueeze(-1), var.unsqueeze(-1)
        return torch.sum(
                -(targets - mu)**2 / (2*var + eps) - torch.log( 2 * torch.pi * var + eps)/2., 
            dim=-1).mean()