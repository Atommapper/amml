from copy import deepcopy
from tqdm import tqdm

import numpy as np
import pandas as pd

import torch
from torch import nn
from torch import optim
from torch.utils.data import DataLoader
from torch.utils.data import TensorDataset

from abc import ABC, abstractmethod

class ModelWrapper(ABC):
    def __init__(self, train_data, val_data, batch_size, nepoch, lr, lr_min, 
                 grad_accumulation=1, test_data=None, shuffle_val=False, 
                 **kwargs):
        '''
        Abstract base class for wrappers for NN models
        Subclasses must have initialize_model method
        Model objects must have train_batch and test_batch methods
        Both should return the total loss and a dictionary of contributions to the loss
        
        Parameters:
            train_data: list of tensors of training data
            val_data: list of tensors of val data
            test_data (optional): list of tensors of test data
            batch_size: number of samples to process at once
        
        '''
        if torch.cuda.is_available():
            self.device = torch.device('cuda:0')
        else:
            self.device = torch.device('cpu')
        print(f"Loading model on device={self.device}")
        self.grad_accumulation = grad_accumulation
        
        # Initialize train, val, and (optional) test dataloaders
        self.initialize_dataloaders(train_data, val_data, test_data, 
                                    batch_size=batch_size, shuffle_val=shuffle_val)
                
        # Initialize model
        self.initialize_model(**kwargs)
        # Summarize model and data
        self.summarize()
        
        # Intialize optimizer
        self.initialize_optimizer(nepoch, lr, lr_min)
        
    def initialize_optimizer(self, nepoch, lr, lr_min):
        # Optimizer initialization
        self.nepoch = nepoch
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(self.optimizer, 
                            self.nepoch, eta_min=lr_min)
    def initialize_dataloaders(self, train_data, val_data, test_data=None, batch_size=64, shuffle_val=False):
        train_data = [t.to(self.device) for t in train_data]
        val_data = [t.to(self.device) for t in val_data]
        self.train_loader = DataLoader(TensorDataset(*train_data), batch_size=batch_size, 
                                       shuffle=True, drop_last=True)
        self.val_loader = DataLoader(TensorDataset(*val_data), batch_size=batch_size, 
                                     shuffle=shuffle_val, drop_last=True)
        if test_data is not None:
            test_data = [t.to(self.device) for t in test_data]
            self.test_loader = DataLoader(TensorDataset(*test_data), batch_size=batch_size, 
                                          shuffle=False, drop_last=True)
    def initialize_test_dataloader(self, test_data, batch_size=64):
        test_data = [t.to(self.device) for t in test_data]
        self.test_loader = DataLoader(TensorDataset(*test_data), batch_size=batch_size, 
                                        shuffle=False, drop_last=True)
    def summarize(self):        
        nparam = np.sum([p.numel() for p in self.model.parameters()])
        print(f'Model has {nparam} parameters')
        print(f'Training set will be processed in {len(self.train_loader)} batches')
        print(f'Val set will be processed in {len(self.val_loader)} batches')
    def train(self, early_stopping=False, early_stop_lag=30, early_stop_cutoff=-0.01, save_freq=10, 
              keep_best=True):
        train_loss = dict()
        train_acc = dict()
        val_loss = dict()
        val_acc = dict()
        best_loss = 0
        
        progress_bar = tqdm(range(self.nepoch), desc=f"Training model",)
        for iepoch in progress_bar:
            train_loss[iepoch], train_acc[iepoch] = self.train_epoch(iepoch)
            val_loss[iepoch], val_acc[iepoch] = self.val_epoch(iepoch)
            # save best model, lowest loss, and best epoch
            if iepoch==0 or val_loss[iepoch] <= best_loss:
                best_loss = val_loss[iepoch]
                best_epoch = iepoch
                if keep_best:
                    self.best_model = deepcopy(self.model)
                
            # save loss
            if iepoch % save_freq==0:
                self.df_loss = pd.DataFrame(val_acc).T.join(pd.DataFrame(train_acc).T, lsuffix="_val", rsuffix="_train")
                self.df_loss['train_loss'] = pd.Series(train_loss)
                self.df_loss['val_loss'] = pd.Series(val_loss)
            
            # stop if converged
            if early_stopping and iepoch > early_stop_lag:
                if val_loss[iepoch] / val_loss[iepoch-early_stop_lag] - 1 > early_stop_cutoff:
                    break
            
            progress_bar.set_postfix({
                "Train": f"{train_loss[iepoch]:0.4f}",
                "Val": f"{val_loss[iepoch]:0.4f}"
            })
            # num_lines_to_overwrite = len(val_acc[iepoch]) # number of accuracy metrics
            # for _ in range(num_lines_to_overwrite):
            #     print("\033[F\033[K", end="")
            # # Print the updated data
            # for k, v in val_acc[iepoch].items():
            #     print(f"\t{k}: {v:.04f}")
            # Update the progress bar
            progress_bar.update(1)
                
        self.df_loss = pd.DataFrame(val_acc).T.join(pd.DataFrame(train_acc).T, lsuffix="_val", rsuffix="_train")
        self.df_loss['train_loss'] = pd.Series(train_loss)
        self.df_loss['val_loss'] = pd.Series(val_loss)
        print(f"Best model attained on epoch {best_epoch} with validation loss {best_loss}")
        if keep_best:
            self.model = self.best_model
        return self.df_loss
    def train_epoch(self, iepoch):
        # training epoch
        self.model.train()
        self.optimizer.zero_grad()
        
        loss_epoch = 0
        acc_epoch = {}
        num_iters = len(self.train_loader)
        for istep, X in enumerate(self.train_loader):
            global_step = iepoch + istep/num_iters 
            loss, acc = self.model.train_batch(*X)
            
            if(istep==0):
                for k in acc.keys():
                    acc_epoch[k] = 0
            for k in acc.keys():
                acc_epoch[k] += acc[k]/len(self.train_loader)
            loss_epoch += loss.item()/len(self.train_loader)
            
            loss = loss / self.grad_accumulation
            loss.backward()
            if (istep+1) % self.grad_accumulation == 0:
                self.optimizer.step()
                self.scheduler.step(global_step)
                self.optimizer.zero_grad()
        return loss_epoch, acc_epoch
    def val_epoch(self, iepoch):
        # validation epoch
        self.model.eval()
        loss_epoch = 0
        acc_epoch = {}
        for istep, X in enumerate(self.val_loader):
            loss, acc = self.model.test_batch(*X)
            if(istep==0):
                for k in acc.keys():
                    acc_epoch[k] = 0
            for k in acc.keys():
                acc_epoch[k] += acc[k]/len(self.val_loader)
            loss_epoch += loss/len(self.val_loader)
        # print(f"Val epoch ({iepoch:4d}/{self.nepoch:4d}): loss={loss_epoch:.04f}")
        # for k, v in acc_epoch.items():
        #     print(f"\t{k}: {v:.04f}")
        return loss_epoch.item(), acc_epoch
    def test_epoch(self,):
        # test epoch
        loss_epoch = 0
        acc_epoch = {}
        for istep, X in enumerate(self.test_loader):
            loss, acc = self.model.test_batch(*X)
            if(istep==0):
                for k in acc.keys():
                    acc_epoch[k] = 0
            for k in acc.keys():
                acc_epoch[k] += acc[k]
            loss_epoch += loss
        loss_epoch /= len(self.test_loader)
        acc_epoch = {k: v/len(self.test_loader) for k, v in acc_epoch.items()}
        print(f"Test set: loss={loss_epoch:.04f}")
        for k, v in acc_epoch.items():
            print(f"\t{k}: {v:.04f}")
        return loss_epoch.item(), acc_epoch
    @abstractmethod
    def initialize_model(self):
        """Subclasses must have a 'model' setter"""
        pass
        
class Model(ABC, nn.Module):
    def __init__(self):
        super().__init__()
        
    @abstractmethod
    def train_batch(self):
        """Subclasses must have a 'train_batch' method"""
        pass
    @abstractmethod
    def test_batch(self):
        """Subclasses must have a 'test_batch' method"""
        pass
    @abstractmethod
    def batch_loss(self):
        """Subclasses must have a 'batch_loss' method"""
        pass
   