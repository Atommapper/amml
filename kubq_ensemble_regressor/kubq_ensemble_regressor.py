''' 
KUBQ Ensemble Regressor
'''

from torch import nn

import numpy as np

from model_wrapper import *
from loss import *
from modules import *

        
class KUBQEnsembleRegressor(Model):
    def __init__(self, nfeat, device, latent_dim=24, n_enc_layer=2, n_dec_layer=2, regressor_depth=2, nlys=10,
                 regressor_width=512, kcorr=1e-2, kisom=1e-2, kclass=1, kll=1, dropout=0.01, enc_width=None, dec_width=None, 
                 classifier_depth=2, classifier_width=1024, ndim_out=1, compression='exp', lseq=32, beta=0.01, **kwargs):
        """
        Args:
            nfeat: number of input features
            device: cpu or gpu
            latent_dim: number of dimensions in latent space
            n_*_layer: number of hidden layers in encoder/decoder
            kcorr: weight of correlation loss
            kisom: weight of isometry loss (preserve pairwise distance b/w points)
            dropout: dropout rate; only applied to encoder
        """
        super().__init__()
        self.device = device
        self.lseq = lseq # for renormalization of classifier loss

        # Build the network
        # encoder
        if enc_width is None:
            if compression=='exp':
                ndim_hidden = np.logspace(*np.log10([nfeat, latent_dim]), n_enc_layer).astype(int) # exponential compression
            elif compression=='lin':
                ndim_hidden = np.linspace(nfeat, latent_dim, n_enc_layer).astype(int) # linear compression
        elif type(enc_width).__name__=='int':
            ndim_hidden = [enc_width for _ in range(n_enc_layer)]
        # for traditional non-variational autoencoder
        # self.encoder = nn.Sequential(
        #     nn.Dropout(p=dropout),
        #     nn.LayerNorm(nfeat),
        #     MLP(nfeat, ndim_hidden, latent_dim, device=device, dropout=0, bias=False),
        # )
        self.encoder = VarEncoder(nfeat, ndim_hidden, latent_dim, device=device, dropout=dropout, bias=False)
        
        # classifier 
        self.target_regressor = EnsembleRegressor(nfeat=latent_dim, 
                                                depth=classifier_depth, 
                                                device=device, 
                                                ndim_out=ndim_out,
                                                ndim=classifier_width,)
        self.dkubq_regressor = StdNormalRegressor(
            init_dim=latent_dim, middle_dim=[regressor_width for _ in range(regressor_depth)], 
            final_dim=nlys, dropout=0, bias=True, device=device)

        # decoder
        if dec_width is None:
            if compression=='exp':
                ndim_hidden = np.logspace(*np.log10([latent_dim, nfeat]), n_dec_layer).astype(int) # exponential dim expansion
            elif compression=='lin':
                ndim_hidden = np.linspace(latent_dim, nfeat, n_dec_layer).astype(int) # linear dim expansion
        elif type(dec_width).__name__=='int':
            ndim_hidden = [dec_width for _ in range(n_dec_layer)]
        self.decoder = nn.Sequential(
                        MLP(latent_dim, ndim_hidden, nfeat, device=device, dropout=0),
                        nn.LayerNorm(nfeat),
                        nn.Linear(nfeat, nfeat),
        )
        
        self.recon_loss = RMSELoss()
        self.kcorr = kcorr
        self.correlation_loss = CorrelationLoss()
        self.kisom = kisom
        self.isometry_loss = IsometryLoss()
        self.kclass = kclass
        self.kll = kll
        self.beta = beta
    def forward(self, x):
        z = self.encoder(x.to(self.device))
        target_preds = self.target_regressor(z)
        xhat = self.decoder(z)
        mu, var = self.dkubq_regressor(z)
        return z, target_preds, mu, var, xhat
    def train_batch(self, x, mol_targets, frame_targets):
        z, target_preds, mu, var, xhat = self(x)
        loss, acc = self.batch_loss(x, z, target_preds, mu, var, xhat, mol_targets, frame_targets)
        return loss, acc
    def test_batch(self, x, mol_targets, frame_targets):
        loss, acc = self.train_batch(x, mol_targets, frame_targets)
        return loss.detach(), acc
    def batch_loss(self, x, z, target_preds, mu, var, xhat, mol_targets, frame_targets):
        '''
        Parameters:
        x: torch.Tensor, [lseq, nmol, nfeat]
        xhat: torch.Tensor, [lseq, nmol, nfeat]
        z: torch.Tensor, [lseq, nmol, latent_dim]
        target_preds: torch.Tensor, [nmol, nclass]
        labels: torch.Tensor, [lseq, nmol]
        targets: torc.Tensor, 
        '''
        acc = dict()
        to_2d = lambda h: h.reshape(-1, h.shape[-1])
        acc['recon'] = self.recon_loss(to_2d(x), to_2d(xhat))
        acc['correlation'] = self.correlation_loss(to_2d(z))
        acc['isometry'] = self.isometry_loss(to_2d(x), to_2d(z))
        acc['regression'] = self.target_regressor.RMSELoss(target_preds, mol_targets[0].unsqueeze(-1))
        acc['log_likelihood'] = self.dkubq_regressor.loglikelihood_loss(mu, var, frame_targets)
        acc['regularization'] = self.encoder.KLLoss(x)
        loss = acc['recon'] +\
               self.kcorr*acc['correlation'] +\
               self.kisom*acc['isometry'] +\
               self.kclass*acc['regression'] -\
               self.kll*acc['log_likelihood'] +\
               self.beta*acc['regularization']
        acc = {k:v.item() for k, v in acc.items()}
        return loss, acc  

class KUBQERWrapper(ModelWrapper):
    def initialize_model(self, **kwargs):
        self.model = KUBQEnsembleRegressor(nfeat=kwargs["nfeats_in"], 
                                           device=self.device, 
                                           **kwargs)
        self.model.to(self.device)
    