

"""@package task_processing.py
Code for thread processing.
"""


############################
# basic stuff
import os
from datetime import datetime
import time
import random
import sys
from glob import glob
import pickle
import copy

import torch.nn.functional as F
    
import numpy as np
import seaborn as sns

############################
# experiment tracking
import mlflow
from mlflow import MlflowClient


############################
# ml stuff
import sklearn
from sklearn.model_selection import GridSearchCV, train_test_split
import torch
import torch.nn as nn
from torch.optim import SGD, Adam #, Adagrad, Adamax, NAdam, Adadelta, RMSprop
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from skorch import dataset
from skorch.callbacks import MlflowLogger, Checkpoint


############################
# internal modules

from src.experiment_tracking.mlflow_utils import MLFlowUtils, MLFlowDataAndModelsLogger
from src.experiment_tracking.mlflow import MLFlow
from src.experiment_tracking.mlflow_skorch_callbacks import ParamLogger

from src.processing.gs_grid import GridSearchElementResult
from src.processing.ml_models_builder import SkorchEncoderDecoderModelBuilder, ScoredSkorchModel, SkorchGeneratorInversionBuilder, SkorchGeneratorModelBuilder, SkorchEncoderModelBuilder
from src.processing.ml_models import EncoderDecoder 
from src.processing.ml_models_utils import MLModelsUtils

from src.utl.logging import Log as log
from src.utl.fm_types import is_multiscale, SCALE_VERSION_NAMES

from src.utl.classes import Utils as utl
from src.utl.classes import Graph as graph

from src.visualization.data_viewer import DataAndModelsViewer as viewer

from src.preprocessing.pipeline import Preprocessing

from src.apps.command_line_interface import TrainCLI
from src.apps.global_vars import GlobalVars

def get_result(index=None, gs=None):
    print(f"index = {index}")
    print(gs)
    return GridSearchElementResult(
        index=index,
        mean_train_score = -gs.cv_results_['mean_train_score'][0],
        std_train_score = -gs.cv_results_['std_train_score'][0],
        mean_valid_score = -gs.cv_results_['mean_test_score'][0],
        std_valid_score = -gs.cv_results_['std_test_score'][0],
    )

class Task:
    """
    The task to be processed.
    """
    def __init__(self, id=0, device='cpu', idxs=None, items=None, verbose_level=0):
        self.verbose_level = verbose_level
        self.verbose = True if verbose_level > 0 else False
        self.device = device
        self.id = id # task index inside global grid.

        assert len(idxs) == len(items), f"'idxs' and 'items' must have the same size! #idxs={len(idxs)} and #items={len(items)}"
        self.items = items
        self.global_idxs = idxs

    def get_id(self):
        return self.id

    def get_device(self):
        return self.device

    def set_device(self, device='cpu'):
        self.device = device

    def get_item_global_idx(self, idx):
        assert idx >= 0 and idx < self.get_n_items(), f'Invalid index! (idx = {idx})'
        return self.global_idxs[idx]

    def get_item(self, idx):
        assert idx >= 0 and idx < self.get_n_items(), f'Invalid index! (idx = {idx})'
        return self.items[idx]

    def get_all_items_global_idxs(self):
        return self.global_idxs

    def get_all_items(self):
        return self.items

    def get_n_items(self):
        return len(self.items)

class BuildTasks:
    """
    The task to be processed.
    """
    def __init__(self, verbose_level=None):
        self.verbose_level = verbose_level
        self.verbose = True if verbose_level > 0 else False

    def build(self, expanded_grid=None, device='cpu', n=1):
        '''
        n is the number of workers.
        '''
        tasks = list()
        l = len(expanded_grid)
        log.info(f"l = {l}")
        for i in range(0,min(l,n)): 
            idxs = range(i,l,n) #using rounding robin in order to try to keep work balance
            log.info(f"idxs = {idxs}")
            log.info(f"idxs.len = {len(idxs)}")
            items= list()
            for j in range(0,len(idxs)):
                #print(expanded_grid[j])
                items.append(expanded_grid[idxs[j]])
            #for j in idxs:
            #    items.append(expanded_grid[j])
            tasks.append(Task(id=i, device=device, idxs=idxs, items=items, verbose_level=self.verbose_level))

        # treat for 'gpu:all' case
        if  device == 'cuda:all':
            for i in range(0,len(tasks)):
                tasks[i].set_device(f'cuda:{i}')

        if self.verbose:
            log.info(f"Number of tasks = {len(tasks)}")
            log.info(f"----- TASKS -----")
            for i, t in enumerate(tasks):
                log.info(f"task number = {i}")
                log.info(f"id          = {t.id}")
                log.info(f"global idxs = {t.global_idxs}")
                log.info(f"device      = {t.device}")
                log.line()

        return tasks

class GridSearchProcessing:
    """
    Execute the grid search with cross validation using scilearn framework.
    """
    def __init__(self, estimator=None, grid=None, cv=5, verbose_level=0):
        self.verbose_level = verbose_level
        self.verbose = True if verbose_level > 0 else False

        self.estimator = estimator
        self.grid = grid
        self.cv = cv

        self.x_train = None
        self.y_train = None

        self.gs = GridSearchCV(
                estimator=self.estimator, 
                param_grid=self.grid, 
                cv=self.cv, 
                error_score='raise', 
                return_train_score=True, 
                n_jobs=1, 
                refit=False, 
                verbose=True
            )

    def fit(self, x_train=None, y_train=None):
        self.x_train = x_train
        self.y_train = y_train

        if self.verbose:
            log.info(f"[ START ] Grid search with cv = {self.cv}.")

        results = self.gs.fit(x_train, y_train)

        if self.verbose:
            log.info(f"[ END ] Grid search")

        return self.gs, results




class TaskProcessing:
    def __init__(self, task_processing_globals=None, task=None):
        self.g = task_processing_globals
        self.task = task

        self.model_data_size = None
        self.model = None
        self.cropped_x = None
        self.cropped_y = None
        self.cropped_x_test = None
        self.cropped_y_test = None
        self.device = None
        self.device = torch.device(self.task.get_device()) # construct an object of class torch.device

    def run(self):
        assert str(self.device) == self.task.get_device(), f"Logical internal error"
        utl.set_seed(self.g.gvars.get_seed())

        # find model architecture compatible sizes
        self.model_data_size = self.get_model_data_size()
        if self.g.verbose:
            log.info(f"model_data_size: {self.model_data_size}")

        # set the target device
        if torch.cuda.is_available():
            print (f"-----------------------")
            print (f"cuda current device : {torch.cuda.current_device()}")
            print (f"self.device : {self.device}")
            print (f"-----------------------")
            torch.cuda.device(self.device)
            print (f"[ thread {self.task.get_id()}cuda current device : {torch.cuda.current_device()}")
            torch.cuda.empty_cache()
            self.stream = torch.cuda.Stream(device=self.device)
        #self.set_torch_device(self.task.get_device())
        
        with torch.cuda.stream(self.stream):

            # deal with mlflow client and run
            mlflow_client, run = MLFlowUtils.create_client_and_get_run(
                mlflow_=self.g.mlflow, 
                experiment_id=self.g.gvars.get_experiment_tracking_id(),
                execution_id=self.g.gvars.get_execution_id(), 
                execution_name=self.g.gvars.get_execution_name()
            )

            # create callbacks for trainning
            gs_cbs, _, lr_scheduler, patience = self.create_callbacks(
                mlflow_client=mlflow_client, 
                run=run, 
                is_one_step_training=self.g.gvars.is_one_step_training()
            )

            # create model
            print (f"-----------------------")
            print (f"[ thread {self.task.get_id()} cuda current device : {torch.cuda.current_device()}")
            self.model = self.create_model(cb=gs_cbs, device=self.device)

            # create a view of the data from self.model_data_size
            self.cropped_x, self.cropped_y, _, _ = self.crop_data(device=None) #self.device) # Testar com True

            if self.g.verbose:
                log.info(f"[ START ] Grid search for task id {self.task.get_id()} with {self.task.get_n_items()} hyper-parameters instances.")

            # Deal with mlflow run setup
            #with mlflow.start_run(run_id=self.g.gvars.get_execution_id(), log_system_metrics=True) as run:
            best_result = GridSearchElementResult()
            for i,t in enumerate(self.task.get_all_items()):
                log.info(f"[ {i} ]")
                gscv = GridSearchProcessing(
                    estimator=self.model, 
                    grid=[t], #task.get_item(i), 
                    verbose_level=self.g.verbose_level,
                    cv=self.g.cv, 
                    )
                gs, results = gscv.fit(x_train=self.cropped_x, y_train=self.cropped_y)
                new_result =  get_result(index=self.task.get_item_global_idx(i),gs=gs)
                updated = best_result.update(r=new_result)
                if self.g.verbose:
                    log.info(f"New best value! global index:{best_result.index}, mean_valid_score={best_result.mean_valid_score} ")
                #print(f"gs.param_grid = {gs.param_grid}")
                
                torch_model = self.model.module_
                model_size=sum(p.numel() for p in torch_model.parameters())
                # log in mlflow the result
                MLFlowUtils.log_results(
                    mlflow_client=mlflow_client, experiment_id=self.g.mlflow.get_experiment_id(), run=run, base_id=self.task.get_item_global_idx(i),
                    gridsearch=gs, model_size=model_size, lr_scheduler=lr_scheduler,
                    patience=patience, seed=self.g.gvars.get_seed(),
                    test_perc=self.g.gvars.get_test_perc(), train_indexes=self.g.gvars.get_train_indexes(), test_indexes=self.g.gvars.get_test_indexes()

                ) #, tags={}, log_only_best=False)
                # save checkpoint
                # save()
                #update best result
                #best_result = ....
        if self.g.verbose:
            log.info(f"[ END ] Grid search finished.")

        return best_result

    def crop_data(self, device=None):

        if self.g.verbose_level > 0: 
            log.info(f"DEVICE = {device}")
    
        # X - expected shape (batch, nchannels, nz, nx)
        nz_cut = self.model_data_size['nz_cut']
        nx_cut = self.model_data_size['nx_cut']
        x_train = self.g.train_data.get_current_data().get_X()[:,:,:nz_cut,:nx_cut]
        x_test = self.g.test_data.get_current_data().get_X()[:,:,:nz_cut,:nx_cut]
        if self.g.verbose_level > 0: 
            log.info(f"x_train.shape = {x_train.shape}")
            log.info(f"x_test.shape = {x_test.shape}")
        
        # y_train - expected shape (batch, nz, nx)
        y_train = self.g.train_data.get_current_data().get_Y()[:,:nz_cut,:nx_cut]
        y_test = self.g.test_data.get_current_data().get_Y()[:,:nz_cut,:nx_cut]
        if self.g.verbose_level > 0: 
            log.info(f"y_train.shape = {y_train.shape}    --- original shape")
            log.info(f"y_test.shape = {y_test.shape}    --- original shape")

        # y_train - reshaped: from (batch, nz, nx) to (batch, 1, nz, nx)
        y_shape = y_train.shape
        y_new_shape = (y_shape[0], 1, y_shape[1], y_shape[2])
        y_train = y_train.reshape(y_new_shape)

        y_test_shape = y_test.shape
        y_test_new_shape = (y_test_shape[0], 1, y_test_shape[1], y_test_shape[2])
        y_test = y_test.reshape(y_test_new_shape)

        assert y_train.shape[1:-1] == y_test.shape[1:-1], f"Internal Error! y_train and y_test must have the same shape (y_train.shape = {y_train.shape}, y_test.shape = {y_test.shape})"


        if self.g.verbose_level > 0: 
            log.info(f"y_train.shape = {y_train.shape}    --- after reshaping")
            log.info(f"y_test.shape = {y_test.shape}    --- after reshaping")
        
        if self.g.verbose_level > 0: 
            log.info(f"x_train,y_train current devices = {x_train.device}, {y_train.device}")
            log.info(f"x_test,y_test current devices = {x_test.device}, {y_test.device}")

        if device is not None:
            x_train = x_train.to(device)
            y_train = y_train.to(device)
            x_test = x_test.to(device)
            y_test = y_test.to(device)
            if self.g.verbose_level > 0: 
                log.info(f"x_train,y_train after to(device) = {x_train.device}, {y_train.device}")
                log.info(f"x_test,y_test after to(device) = {x_test.device}, {y_test.device}")

        return x_train, y_train, x_test, y_test

    def get_model_data_size(self):
        return utl.get_model_data_size(self.g.train_data, depth=5)

    #def set_torch_device(self, device):
    #    self.device = torch.device(device)
    #    if torch.cuda.is_available():
    #        torch.cuda.empty_cache()

    def create_callbacks(self, mlflow_client=None, run=None, is_one_step_training=True, is_inversion=False):
        return utl.get_train_callbacks(global_vars=self.g.gvars, mlflow_client=mlflow_client, run=run,
            is_one_step_training=is_one_step_training, is_inversion=is_inversion)

    def _check_fm_type(self):
        """Dispatch guard: VAE foundation models are registered but not implemented."""
        fm_type = self.g.gvars.get_fm_type()
        if fm_type is not None and fm_type.startswith("VAE"):
            raise NotImplementedError(
                f"fm_type '{fm_type}': VAE foundation models are registered in "
                f"src/utl/fm_types.py but not implemented yet (AE-only training).")

    def create_model(self, cb=None, device=None):

        self._check_fm_type()
        if self.g.verbose_level > 0:
            n_channels = self.model_data_size['nchannels']
            log.info(f"N_CHANNELS = {n_channels}")
            log.info(f"is_transformer = {self.g.gvars.is_transformer()}")
            log.info(f"task device = {self.task.get_device()}")
            log.info(f"device = {device}")
            log.info(f"device type = {type(device)}")
            log.info(f"cuda current device = {torch.cuda.current_device()}")
            log.info(f"is_one_step_training = {self.g.gvars.is_one_step_training()}")

        # size of the attention size
        if self.g.gvars.get_data_type() == "shallow":
            attention_img_size=(11,28) #10x28=280, sequence length quando patches.size=(1,1)
        elif self.g.gvars.get_data_type() == "deep": 
            attention_img_size=(21, 25) #21x25 = 525, sequence length quando patches.size=(1,1)
        else:
            raise ValueError

        model = SkorchEncoderDecoderModelBuilder(verbose=self.g.verbose).build(
            seed=self.g.gvars.get_seed(),
            max_epochs=self.g.gvars.get_max_epochs(),
            conv_kernel_size=self.g.gvars.get_conv_filter_size(),
            conv_dilation_size=self.g.gvars.get_conv_dilation_size(),
            transposed_conv_kernel_size=self.g.gvars.get_transposed_conv_filter_size(),
            use_transformers=self.g.gvars.is_transformer(),
            unembed_type=self.g.gvars.get_unembed_type(),

            callbacks=cb,

            device=device,
            batch_size=16,
            #criterion=nn.SSIM(),
            criterion=nn.MSELoss(),
            optimizer=torch.optim.Adam,
            lr=0.0001,
            in_channels=n_channels, out_channels=1, n_filters_init=16,
            pool_kernel_size=(2,2), pool_stride=(2,2),
            batch_normalization=True, dropout=0.2,
            #img_size=(672,800),
            attention_img_size=attention_img_size, #21x25=525 == sequence length quando patches.size=(1,1)
            attention_in_channels=512,  # n_channels of the last encoding feature map
            attention_hidden_size=512, # D, embedding size 
            attention_num_heads=16,
            attention_num_layers=12,
            attention_mlp_dim=4096,
            vis=False,
            )

        if self.g.verbose:
            model.initialize()
            input_size = ( 
                1, 
                self.model_data_size['nchannels'],
                self.model_data_size['nz_cut'], 
                self.model_data_size['nx_cut'],
            )
            print(model.module_.summary(input_size=input_size))

        return model



class RefitTaskProcessing(TaskProcessing):
    def __init__(self, task_processing_globals=None, task=None):
        super().__init__(task_processing_globals=task_processing_globals, task=task)

    def run(self):
        assert str(self.device) == self.task.get_device(), f"Logical internal error"
        utl.set_seed(self.g.gvars.get_seed())

        # find model architecture compatible sizes
        self.model_data_size = self.get_model_data_size()
        if self.g.verbose:
            log.info(f"model_data_size: {self.model_data_size}")
            log.info(f"[ START ] Refit using taks id {self.task.get_id()} with {self.task.get_n_items()} hyper-parameters instances.")

        # set the target device
        if torch.cuda.is_available():
            print (f"-----------------------")
            print (f"cuda current device : {torch.cuda.current_device()}")
            print (f"self.device : {self.device}")
            print (f"-----------------------")
            torch.cuda.device(self.device)
            print (f"[ thread {self.task.get_id()}cuda current device : {torch.cuda.current_device()}")
            torch.cuda.empty_cache()
            self.stream = torch.cuda.Stream(device=self.device)
        #self.set_torch_device(self.task.get_device())
        
        with torch.cuda.stream(self.stream):

            # deal with mlflow client and run
            mlflow_client, run = MLFlowUtils.create_client_and_get_run(
                mlflow_=self.g.mlflow, 
                experiment_id=self.g.gvars.get_experiment_tracking_id(),
                execution_id=self.g.gvars.get_execution_id(), 
                execution_name=self.g.gvars.get_execution_name()
            )

            # create callbacks for trainning
            _, refit_cbs, lr_scheduler, patience = self.create_callbacks(
                mlflow_client=mlflow_client, 
                run=run,
                is_one_step_training=self.g.gvars.is_one_step_training(),
            )
            log.info(f"refit_cbs = {refit_cbs}")

            # create model
            print (f"-----------------------")
            print (f"[ thread {self.task.get_id()} cuda current device : {torch.cuda.current_device()}")
            self.model = self.create_model(cb=refit_cbs, device=self.device, grid=self.task.get_item(0))

            # create a view of the data from self.model_data_size
            self.cropped_x, self.cropped_y, self.cropped_x_test, self.cropped_y_test = self.crop_data(device=None)

            # Refit 
            # Note: model must be parameterized to:
            #   i) splits data into train and validation, 
            #   ii) performs checkpoint and early stopping,
            #   iii) load the best model at the end ('load_best'=True) 
            self.model.fit(self.cropped_x, self.cropped_y) 

            # Evaluate
            # predict (it worked because checkpoint was set with 'load_best=true')
            self.model.module_.eval() # it might not be necessary, because skorch probably does it internally in predict
            y_hat = self.model.predict(self.cropped_x_test)
            # use mse (loss) and ssim (index) metrics
            mae, _  = self.mae(self.cropped_y_test, y_hat)
            mse, _  = self.mse(self.cropped_y_test, y_hat)
            ssim, ssim_qmap = self.ssim(self.cropped_y_test, y_hat)
            if self.g.verbose:
                log.info(f"MSE mean over test set is: {mse.mean()}")
                log.info(f"SSIM mean over test set is: {ssim.mean()}")
            self.log_evaluation_results(
                mlflow_client=mlflow_client, run=run, 
                mae=mae, mse=mse, ssim=ssim, ssim_qmap=ssim_qmap, 
                y=self.cropped_y_test, y_hat=y_hat
            )

            # multiscale FM diagnostics (AE_MR_*): per-version test MSE
            # (primary = true version) and the blur-response trajectory
            fm_type = self.g.gvars.get_fm_type()
            if fm_type is not None and is_multiscale(fm_type):
                self.log_multiscale_metrics(mlflow_client=mlflow_client, run=run, mse=mse)
                self.log_blur_trajectory(mlflow_client=mlflow_client, run=run, device=self.device)

            torch_model = self.model.module_
            model_size=sum(p.numel() for p in torch_model.parameters())
            self.log_parameters(mlflow_client=mlflow_client, run=run, 
                params=self.task.get_item(0), 
                model_size=model_size, lr_scheduler=lr_scheduler,
                patience=patience, seed=self.g.gvars.get_seed(),
                test_perc=self.g.gvars.get_test_perc(), train_indexes=self.g.gvars.get_train_indexes(), test_indexes=self.g.gvars.get_test_indexes()
            )

        if self.g.verbose:
            log.info(f"[ END ] Refit finished.")

        return mse, ssim

    #def set_torch_device(self, device):
    #    self.device = torch.device(device)
    #    if torch.cuda.is_available():
    #        torch.cuda.empty_cache()

    def create_model(self, cb=None, device=None, grid=None):

        self._check_fm_type()
        if self.g.verbose_level > 0:
            n_channels = self.model_data_size['nchannels']
            log.info(f"N_CHANNELS = {n_channels}")
            log.info(f"is_transformer = {self.g.gvars.is_transformer()}")
            log.info(f"task device = {self.task.get_device()}")
            log.info(f"device = {device}")
            log.info(f"device type = {type(device)}")
            log.info(f"cuda current device = {torch.cuda.current_device()}")
            log.info(f"type of grid = {type(grid)}")
            log.info(f"one_step_training = {self.g.gvars.is_one_step_training()}")
            log.info(f"grid = {grid}")


        model = ScoredSkorchModel(
            module=EncoderDecoder,
            device=device,
            callbacks=cb,
            seed=self.g.gvars.get_seed(),
            **grid
        )

        if self.g.verbose:
            model.initialize()
            input_size = ( 
                1, 
                self.model_data_size['nchannels'],
                self.model_data_size['nz_cut'], 
                self.model_data_size['nx_cut'],
            )
            print(model.module_.summary(input_size=input_size))

        return model

    def mae(self, y, y_hat):
        return self.evaluate(y, y_hat, metric=nn.L1Loss(), qmap=False)

    def mse(self, y, y_hat):
        return self.evaluate(y, y_hat, metric=nn.MSELoss(), qmap=False)

    def ssim(self, y, y_hat):
        return self.evaluate(y, y_hat, metric=utl.ssim, qmap=True)

    def evaluate(self, y, y_hat, metric=None, qmap=True):
        assert metric is not None, f"Internal error! A metric must be passed."
        assert y.shape == y_hat.shape, f"Internal error! y and y_hat must have the same size. (y.shape = {y.shape}, y_hat.shape = {y.shape})"

        metric_individual = np.zeros((y.shape[0]))
        if qmap:
            quality_map = np.zeros((y.shape[0],y.shape[2],y.shape[3]))
        else:
            quality_map = None


        for k in range(0,y.shape[0]):
            if qmap:
                metric_individual[k], quality_map[k] = metric(y[k,0], torch.from_numpy(y_hat[k,0]))
            else:
                metric_individual[k] = metric(y[k,0], torch.from_numpy(y_hat[k,0]))

        return  metric_individual, quality_map

    def log_evaluation_results(self, mlflow_client=None, run=None, label="", mae=None, mse=None, ssim=None, ssim_qmap=None, y=None, y_hat=None, fig_samples=None):
        assert y.shape == y_hat.shape, f"y and y_hat must be the same size! y.shape = {y.shape} and y_hat.shape = {y_hat.shape}"
        assert y.shape[0] == len(mae), f"y and mse must be the same size! len(y) = {y.shape[0]} and len(mse) = {len(mae)}"
        assert y.shape[0] == len(mse), f"y and mse must be the same size! len(y) = {y.shape[0]} and len(mse) = {len(mse)}"
        assert y.shape[0] == len(ssim), f"y and ssim must be the same size! len(y) = {y.shape[0]} and len(ssim) = {len(ssim)}"

        run_id = run.info.run_id

        for t,v in enumerate(mae): 
            mlflow_client.log_metric(run_id=run_id, key=label+"_mae_values", value=v, step=t)
        mlflow_client.log_metric(run_id, label+"_mae_mean_test_set", mae.mean())
        mlflow_client.log_metric(run_id, label+"_mae_std_test_set", mae.std())
        mlflow_client.log_metric(run_id, label+"_mae_min_test_set", mae.min())
        mlflow_client.log_metric(run_id, label+"_mae_max_test_set", mae.max())

        for t,v in enumerate(mse): 
            mlflow_client.log_metric(run_id=run_id, key=label+"_mse_values", value=v, step=t)
        mlflow_client.log_metric(run_id, label+"_mse_mean_test_set", mse.mean())
        mlflow_client.log_metric(run_id, label+"_mse_std_test_set", mse.std())
        mlflow_client.log_metric(run_id, label+"_mse_min_test_set", mse.min())
        mlflow_client.log_metric(run_id, label+"_mse_max_test_set", mse.max())

        for t,v in enumerate(ssim):
            mlflow_client.log_metric(run_id=run_id, key=label+"_ssim_values", value=v, step=t)
        mlflow_client.log_metric(run_id, label+"_ssim_mean_test_set", ssim.mean())
        mlflow_client.log_metric(run_id, label+"_ssim_std_test_set", ssim.std())
        mlflow_client.log_metric(run_id, label+"_ssim_min_test_set", ssim.min())
        mlflow_client.log_metric(run_id, label+"_ssim_max_test_set", ssim.max())
        
        y2 = y.reshape((y.shape[0], y.shape[2], y.shape[3]))
        y_hat2 = y_hat.reshape((y_hat.shape[0], y_hat.shape[2], y_hat.shape[3]))

        # qualitative figures only: cap the rendered samples (the complete
        # per-sample arrays are logged as *_values metrics above). Under MR
        # the OOD ladders (Marmousi/Sigsbee) are appended at the end of the
        # test stack — show the first rows and the OOD rows at the end so
        # they appear in the ae/gen figures. Callers may pin the rendered
        # samples explicitly (the final-eval protocol renders only the
        # canonical {1, 10, 20}).
        if fig_samples is None:
            if len(ssim) <= 8:
                fig_samples = list(range(len(ssim)))
            else:
                fm_type_ = self.g.gvars.get_fm_type()
                if fm_type_ and is_multiscale(fm_type_) and len(ssim) % 4 == 0:
                    fig_samples = list(range(4)) + list(range(len(ssim) - 8, len(ssim)))
                else:
                    fig_samples = list(range(8))

        yy_mae_figs = viewer.yy_view(y=y2, y_hat=y_hat2, loss=mae, samples=fig_samples,
                 vmin=0, vmax=1, colorbar=True, title=label+" MAE - Evaluation")

        yy_mse_figs = viewer.yy_view(y=y2, y_hat=y_hat2, loss=mse, samples=fig_samples,
                 vmin=0, vmax=1, colorbar=True, title=label+" MSE - Evaluation")

        yyq_ssim_figs = viewer.yyq_view(y=y2, y_hat=y_hat2, qmap=ssim_qmap, loss=ssim, samples=fig_samples,
                 vmin=0, vmax=1, colorbar=True, title=label+" SSIM - Evaluation")

        mlflow_client.log_figure(run_id, yy_mae_figs, label+"_MAE_EVAL.png")
        mlflow_client.log_figure(run_id, yy_mse_figs, label+"_MSE_EVAL.png")
        mlflow_client.log_figure(run_id, yyq_ssim_figs, label+"_SSIM_EVAL.png")

    def log_parameters(self, mlflow_client=None, run=None, params=None, model_size=None,
                       lr_scheduler=None, patience=None, seed=None, 
                       test_perc=None, train_indexes=None, test_indexes=None):
        run_id=run.info.run_id
        mlflow_client.log_param(run_id=run_id, key="model_size", value=model_size)
        mlflow_client.log_param(run_id=run_id, key="lr_scheduler", value=lr_scheduler)
        mlflow_client.log_param(run_id=run_id, key="patience", value=patience)
        mlflow_client.log_param(run_id=run_id, key="_x_seed", value=seed)
        mlflow_client.log_param(run_id=run_id, key="_x_test_perc", value=test_perc)
        mlflow_client.log_param(run_id=run_id, key="_x_train_indexes", value=train_indexes)
        mlflow_client.log_param(run_id=run_id, key="_x_test_indexes", value=test_indexes)
        MLFlowUtils.log_parameters_by_run(mlflow_client=mlflow_client, run=run, params=params)

    def log_multiscale_metrics(self, mlflow_client=None, run=None, mse=None):
        """Per-version test MSE for multiscale FM runs (decision 2026-11-28).

        The multiscale assembly interleaves the scale versions per Example,
        so row j of the per-sample metric array belongs to version j % k
        (SCALE_VERSION_NAMES order; version 0 = true). The primary selection
        metric is the true-version mean; the other versions are diagnostics.
        """
        from src.utl.fm_types import SCALE_VERSION_NAMES
        k = len(SCALE_VERSION_NAMES)
        assert len(mse) % k == 0, \
            f"Multiscale metric layout broken: {len(mse)} test rows is not a multiple of {k}"
        run_id = run.info.run_id
        for v, name in enumerate(SCALE_VERSION_NAMES):
            version_mse = mse[v::k]
            key = "fm_mse_test_true" if v == 0 else f"fm_mse_test_{name}"
            mlflow_client.log_metric(run_id=run_id, key=key, value=version_mse.mean())
            if self.g.verbose:
                log.info(f"fm metric {key} = {version_mse.mean()}")

    def log_blur_trajectory(self, mlflow_client=None, run=None, device=None, batch_size=64):
        """Blur-response trajectory ||z(suave_k(m)) - z(m)|| (decision 2026-11-28).

        Encodes each scale version of every test Example with the frozen
        trained encoder and logs the mean per-example latent L2 distance to
        the true-version latent (`fm_blurresponse_<version>`, plus `_rel`
        normalized by ||z(m)||). The actual suave versions are the blur
        steps — no synthetic filtering.
        """
        from src.utl.fm_types import SCALE_VERSION_NAMES
        from src.processing.ml_models import Encoder
        import torch

        k = len(SCALE_VERSION_NAMES)
        x = self.cropped_x_test
        assert x.shape[0] % k == 0, \
            f"Multiscale test layout broken: {x.shape[0]} rows is not a multiple of {k}"
        n = x.shape[0] // k
        run_id = run.info.run_id

        ae = self.model.module_
        encoder = Encoder(ae)
        encoder.to(torch.device(device))
        encoder.eval()

        def encode(rows):
            zs = []
            with torch.no_grad():
                for start in range(0, len(rows), batch_size):
                    chunk = torch.as_tensor(rows[start:start + batch_size],
                                            dtype=torch.float32, device=torch.device(device))
                    zs.append(encoder(chunk).flatten(1).cpu())
            return torch.cat(zs, dim=0)

        z_true = encode(x[0::k])
        z_true_norm = z_true.norm(dim=1)
        for v in range(1, k):
            z_v = encode(x[v::k])
            dist = (z_v - z_true).norm(dim=1)
            mlflow_client.log_metric(run_id=run_id,
                                     key=f"fm_blurresponse_{SCALE_VERSION_NAMES[v]}",
                                     value=dist.mean().item())
            mlflow_client.log_metric(run_id=run_id,
                                     key=f"fm_blurresponse_{SCALE_VERSION_NAMES[v]}_rel",
                                     value=(dist / z_true_norm).mean().item())
            if self.g.verbose:
                log.info(f"fm blurresponse {SCALE_VERSION_NAMES[v]}: mean L2 = {dist.mean().item():.6f} "
                         f"(rel = {(dist / z_true_norm).mean().item():.6f})")

    def log_latent_interpolation(self, mlflow_client=None, run=None, encoder=None):
        """Interpolation/extrapolation test across the scale-version ladder.

        For each test Example: walk the straight line in latent space from
        z(suave3) (lowres) to z(true) and project the intermediate versions'
        latents (suave, suave2) onto it:
          fm_interp_alpha_<v>    projection parameter (0 = at lowres, 1 = at
                                 true; inside (0,1) = the path passes through
                                 that version's region; <0 or >1 = the path
                                 only reaches it by extrapolation)
          fm_interp_perp_<v>     perpendicular distance from the version's
                                 latent to the line
          fm_interp_perp_rel_<v> perpendicular / ||z(true)-z(lowres)|| (the
                                 scale-free form to compare across runs)
        "Passes through or near" = alpha in (0,1) with small perp_rel, and
        suave2's alpha below suave's (bandwidth ordering along the path).
        """
        from src.utl.fm_types import SCALE_VERSION_NAMES

        k = len(SCALE_VERSION_NAMES)
        x = self.cropped_x_test
        assert x.shape[0] % k == 0, \
            f"Multiscale test layout broken: {x.shape[0]} rows is not a multiple of {k}"
        Z = self.predict(encoder, x)
        Z = Z.reshape(Z.shape[0], -1)
        z = {name: Z[v::k] for v, name in enumerate(SCALE_VERSION_NAMES)}
        d = z["true"] - z["suave3"]
        dd = (d * d).sum(axis=1)
        dd[dd == 0] = 1e-12
        seg_norm = np.linalg.norm(d, axis=1)
        run_id = run.info.run_id

        for v in ("suave", "suave2"):
            w = z[v] - z["suave3"]
            alpha = (w * d).sum(axis=1) / dd
            perp_norm = np.linalg.norm(w - alpha[:, None] * d, axis=1)
            rel = perp_norm / np.maximum(seg_norm, 1e-12)
            for name, arr in ((f"fm_interp_alpha_{v}", alpha),
                              (f"fm_interp_perp_{v}", perp_norm),
                              (f"fm_interp_perp_rel_{v}", rel)):
                mlflow_client.log_metric(run_id, key=f"{name}_mean", value=float(arr.mean()))
                for i, val in enumerate(arr):
                    mlflow_client.log_metric(run_id, key=f"{name}_values", value=float(val), step=i)
            frac_inside = float(np.mean((alpha > 0) & (alpha < 1)))
            mlflow_client.log_metric(run_id, key=f"fm_interp_inside_{v}", value=frac_inside)
            if self.g.verbose:
                log.info(f"fm interpolation {v}: alpha mean={alpha.mean():.3f} "
                         f"(inside (0,1): {frac_inside:.0%}), perp_rel mean={rel.mean():.3f}")

    def append_ood_to_eval_set(self):
        """Append the OOD model ladders (Marmousi/Sigsbee) to the test stack
        so the ae/gen evaluations and figures include them.

        Rows follow the same interleave invariant as the in-distribution
        stack (row j -> version j%4): for each OOD model, 4 consecutive rows
        in the order (true, suave, suave2, suave3). Y = X (identity pairing).
        """
        ood = getattr(self.g.gvars, "ood_examples", None)
        if not ood:
            return
        from src.utl.fm_types import SCALE_VERSION_NAMES
        k = len(SCALE_VERSION_NAMES)
        x_rows, y_rows = [], []
        for name, versions in ood:
            for v in range(k):
                img = np.asarray(versions[SCALE_VERSION_NAMES[v]], dtype=np.float32)
                x_rows.append(img)
                y_rows.append(img)
        x_block = np.stack(x_rows)[:, None]   # (M, 1, nz, nx)
        y_block = np.stack(y_rows)[:, None]   # (M, 1, nz, nx)
        if torch.is_tensor(self.cropped_x_test):
            self.cropped_x_test = torch.cat(
                [self.cropped_x_test, torch.as_tensor(x_block)], dim=0)
            self.cropped_y_test = torch.cat(
                [self.cropped_y_test, torch.as_tensor(y_block)], dim=0)
        else:
            self.cropped_x_test = np.concatenate([self.cropped_x_test, x_block], axis=0)
            self.cropped_y_test = np.concatenate([self.cropped_y_test, y_block], axis=0)
        log.info(f"OOD appended to eval set: +{len(x_rows)} rows "
                 f"({[nm for nm, _ in ood]})")

    def eval_lower2higher(self, mlflow_client=None, run=None, generator=None, encoder=None,
                          num_interpolations=10, ood_examples=None):
        """lower2higher_<interpolate|extrapolate> plots (user naming, 2026-11-29).

        For each selected Example, walk the latent line from its lowres
        version (suave3) to its true model and render the generator along
        it. The Example's actual suave2/suave latents are appended as the
        last two columns of the strip for direct visual comparison with the
        path renders (does the path pass through/near the other
        resolutions?). Interpolate: alpha in [0,1]. Extrapolate: alpha in
        [-1,2] — beyond both ends (smoother-than-lowres and
        sharper-than-true directions).

        In-distribution selection (user decision (c)): the Examples with the
        largest and smallest ||z(true)-z(lowres)||, plus a seeded random one
        (tags: seg-max, seg-min, seg-rand). `ood_examples`: optional list of
        (name, {version_name: (nz,nx) array}) with the four preprocessed
        versions of an out-of-distribution model (tags: ood-<name>).
        """
        from src.utl.fm_types import SCALE_VERSION_NAMES
        k = len(SCALE_VERSION_NAMES)
        x = self.cropped_x_test
        assert x.shape[0] % k == 0, \
            f"Multiscale test layout broken: {x.shape[0]} rows is not a multiple of {k}"
        row_shape = x.shape[1:]
        # shaped (4N, 512, 21, 25) — the generator consumes this layout
        Z = torch.as_tensor(encoder.predict(x), dtype=torch.float32)
        n = x.shape[0] // k
        z_low, z_true = Z[3::k], Z[0::k]
        seg = (z_true - z_low).flatten(1).norm(dim=1)
        rng = np.random.default_rng(self.g.gvars.get_seed())
        picks = [("seg-max", int(seg.argmax())), ("seg-min", int(seg.argmin())),
                 ("seg-rand", int(rng.integers(0, n)))]
        if ood_examples:
            picks += [(f"ood-{name.lower()}", versions) for name, versions in ood_examples]

        for tag, sel in picks:
            if isinstance(sel, int):
                zl, zt = z_low[sel], z_true[sel]
                mid = {1: Z[1::k][sel], 2: Z[2::k][sel]}
                title_example = f"example {sel}"
            else:
                versions = sel
                Xv = np.stack([np.asarray(versions[v], dtype=np.float32).reshape(row_shape)
                               for v in SCALE_VERSION_NAMES])
                Zv = torch.as_tensor(encoder.predict(Xv), dtype=torch.float32)
                zl, zt = Zv[3], Zv[0]
                mid = {1: Zv[1], 2: Zv[2]}
                title_example = tag[4:]  # strip the "ood-" prefix
            for mode in ("interpolate", "extrapolate"):
                lat, outs, alphas = self._interpolate_latent_points(
                    generator, zl, zt, num_interpolations, mode == "extrapolate")
                # append the actual middle-version latents (suave2, suave)
                lat = torch.cat([lat, mid[2].unsqueeze(0), mid[1].unsqueeze(0)], dim=0)
                outs = np.concatenate([outs,
                                       generator.predict(mid[2].unsqueeze(0).cpu().numpy()),
                                       generator.predict(mid[1].unsqueeze(0).cpu().numpy())], axis=0)
                z_full = self._latent_to_full_image(lat)
                label = (f"lower2higher {mode} ({title_example}) | "
                         f"last two columns: suave2, suave (actual versions)")
                fig = self._plot_zy(lat, z_full, torch.as_tensor(outs), label)
                fname = f"lower2higher_{mode}_latent_space_smoothness__{tag}.png"
                mlflow_client.log_figure(run.info.run_id, fig, fname)
                if self.g.verbose:
                    log.info(f"logged {fname}")


class TaskProcessingGlobals:
    """
    Process the task in thread-safe manner. 
    'gvars', 'train_data' and 'expanded_grid' will not be changed internally
    and must not be changed from outside after threads have started
    """
    def __init__(self, global_vars=None, train_data=None, test_data=None, cv=None,  mlflow_=None, verbose_level=None, processing_class=TaskProcessing):

        # global attributes - keep them constant for thread-safety, don't change them
        self.gvars = global_vars
        self.train_data = train_data
        self.test_data= test_data

        # global attributes - already initialized, 
        # but can be used to log results
        self.mlflow = mlflow_

        # private attribute - free to use, can be changed
        self.verbose_level = verbose_level
        self.verbose = True if verbose_level > 0 else False
        self.cv = cv
        self.processing_class = processing_class

        self.model_data_size = None
        self.task = None
        self.model = None

    def __call__(self, task):
        processing_class = self.processing_class 
        task_processing = processing_class(task_processing_globals=self, task=task)
        return task_processing.run()
    




class InferenceTaskProcessing(RefitTaskProcessing):
    def __init__(self, task_processing_globals=None, task=None):
        super().__init__(task_processing_globals=task_processing_globals, task=task)
        self.generator = None
        self.encoder = None

    def run(self):
        assert str(self.device) == self.task.get_device(), f"Logical internal error"
        utl.set_seed(self.g.gvars.get_seed())

        # find model architecture compatible sizes
        self.model_data_size = self.get_model_data_size()
        if self.g.verbose:
            log.info(f"model_data_size: {self.model_data_size}")
            log.info(f"[ START ] Refit using taks id {self.task.get_id()} with {self.task.get_n_items()} hyper-parameters instances.")

        # set the target device
        if torch.cuda.is_available():
            print (f"-----------------------")
            print (f"cuda current device : {torch.cuda.current_device()}")
            print (f"self.device : {self.device}")
            print (f"-----------------------")
            torch.cuda.device(self.device)
            print (f"[ thread {self.task.get_id()} cuda current device : {torch.cuda.current_device()}")
            torch.cuda.empty_cache()
            self.stream = torch.cuda.Stream(device=self.device)
        #self.set_torch_device(self.task.get_device())
        
        with torch.cuda.stream(self.stream):

            # deal with mlflow client and run
            mlflow_client, run = MLFlowUtils.create_client_and_get_run(
                mlflow_=self.g.mlflow, 
                experiment_id=self.g.gvars.get_experiment_tracking_id(),
                execution_id=self.g.gvars.get_execution_id(), 
                execution_name=self.g.gvars.get_execution_name()
            )

            # Create models
            print (f"-----------------------")
            print (f"[ thread {self.task.get_id()} cuda current device : {torch.cuda.current_device()}")
            log.debug("Calling create_model with device and task")
            log.line()
            log.info(f"grid = {self.task.get_item(0)['skorch_model_params']}")
            log.line()
            self.model, self.encoder, self.generator = self.create_model(device=self.device, grid=self.task.get_item(0))

            # Prepare datasets
            self.cropped_x, self.cropped_y, self.cropped_x_test, self.cropped_y_test = self.crop_data(device=None)

            # Multiscale diagnostics on the pure in-distribution 4x stack,
            # then append the OOD model ladders (Marmousi/Sigsbee) to the
            # test set so the ae/gen evaluations below include them
            fm_type = self.g.gvars.get_fm_type()
            if fm_type is not None and is_multiscale(fm_type):
                self.log_latent_interpolation(mlflow_client=mlflow_client, run=run, encoder=self.encoder)
                self.eval_lower2higher(mlflow_client=mlflow_client, run=run,
                                       generator=self.generator, encoder=self.encoder,
                                       ood_examples=getattr(self.g.gvars, "ood_examples", None))
                self.append_ood_to_eval_set()

            # Evaluate and log results in mlflow (includes the OOD rows under
            # MR, so the ae/gen plots carry the Marmousi/Sigsbee versions)
            mse, mae, ssim, _ = self.eval_autoencoder(mlflow_client, run, self.model)
            mse, mae, ssim, _ = self.eval_generator(mlflow_client, run, self.generator, self.encoder)

            p_diff = self.eval_latent_space_smoothness(mlflow_client, run, self.generator, self.encoder,num_interpolations=15)
            _ = self.eval_latent_space_smoothness(mlflow_client, run, self.generator, self.encoder,num_interpolations=15, extrapolate=True)

            # Follow along the latent direction of the maximum difference between two closest samples in latent space
            self.eval_along_latent_direction( mlflow_client, run, self.generator, self.encoder, self.predict(self.generator, p_diff["max"].unsqueeze(0)), 
                    num_interpolations=6, alpha_min=0.0, alpha_max=2.0, name="global_palette_diffmax_line", global_palette=True)

            # Follow along the latent direction of closest, farthest and random models from test set
            self.eval_along_latent_direction( mlflow_client, run, self.generator, self.encoder, self.cropped_x_test[0:1], 
                    num_interpolations=6, alpha_min=0.0, alpha_max=2.0, name="global_palette_line", global_palette=True)
            self.eval_along_latent_direction( mlflow_client, run, self.generator, self.encoder, self.cropped_x_test[0:1], 
                    num_interpolations=6, alpha_min=0.0, alpha_max=2.0, name="line", global_palette=False)

            # Follow a random latent vector direction (not from the test set) and evaluate the generator along this direction
            random_latent_vector = torch.rand_like(self.cropped_x_test[0:1])
            self.eval_along_latent_direction( mlflow_client, run, self.generator, self.encoder, random_latent_vector,
                    num_interpolations=6, alpha_min=0.0, alpha_max=2.0, name="global_palette_line_random_latent", global_palette=True)
            self.eval_along_latent_direction( mlflow_client, run, self.generator, self.encoder, random_latent_vector,
                    num_interpolations=6, alpha_min=0.0, alpha_max=2.0, name="line_random_latent", global_palette=False)

            # Placeholder for actual evaluation results   
            # mse, mae, ssim = np.random.rand(3), np.random.rand(3), np.random.rand(3)

            # Log parameters in mlflow
            self.log_params(mlflow_client, run, self.model, lr_scheduler=None, patience=None)


        if self.g.verbose:
            log.info(f"[ END ] Prediction finished.")

        return mse, mae, ssim




    def _build_latent_vectors_and_cosine_distance( self, encoder=None, X=None):
        """
        Find the two closest samples in latent space using cosine distance.
        """
    
        latent_vectors = encoder.predict( X )
    
        latent_vectors = torch.as_tensor( latent_vectors, dtype=torch.float32 )
    
        latent_vectors_flat = latent_vectors.reshape( latent_vectors.shape[0], -1 )
    
        latent_vectors_flat = F.normalize( latent_vectors_flat, p=2, dim=1 )
    
        cosine_distance = ( 1.0 - latent_vectors_flat @ latent_vectors_flat.T )

        return latent_vectors, cosine_distance


    def _find_pairs(self, distance_matrix=None, strategy="min"):


        if strategy == "min": 
            pair_idx = distance_matrix.clone().fill_diagonal_( float("inf") ).argmin().item()
        elif strategy == "max": 
            pair_idx = distance_matrix.argmax().item()
        elif strategy == "random":
            pair_idx = np.random.choice(distance_matrix.shape[0] * distance_matrix.shape[1])
        else:
            raise ValueError(f"Invalid strategy: {strategy}. Must be one of ['min', 'max', 'random'].")
    
        i, j = np.unravel_index( pair_idx, distance_matrix.shape )

        return i,j

    def _generate_latent_line( self, generator, p, num_interpolations=10, alpha_min=0.0, alpha_max=2.0,):
        """
        Generate latent vectors along the line
        supported by latent vector p:
    
            z(alpha) = alpha * p
        """

        assert alpha_min < 1., f"alpha_min must be less than 1.0, but got {alpha_min}"
        assert alpha_max > 1., f"alpha_max must be greater than 1.0, but got {alpha_max}"

        alphas = torch.cat([
            torch.linspace(-alpha_max, alpha_min, num_interpolations),
            torch.linspace(alpha_min, 1.0, num_interpolations)[1:],
            torch.linspace(1.0, alpha_max, num_interpolations)[1:]
            ]) 
    
        line_latents = torch.stack( [ alpha * p for alpha in alphas ], dim=0)
    
        generated_outputs = generator.predict( line_latents.cpu().numpy())
    
        return ( line_latents, generated_outputs, alphas,)    

    def _interpolate_latent_points( self, generator, latent1, latent2, num_interpolations=10, extrapolate=False ):
        """
        Interpolate between two latent vectors and generate
        the corresponding velocity models.
        """
        if extrapolate: 
            min_v = -1.0
            max_v = 2.0
        else:
            min_v = 0.0
            max_v = 1.0  

        alphas = torch.linspace( min_v, max_v, num_interpolations)
        interpolated_latents = torch.stack( [ latent1 + (latent2-latent1)*alpha for alpha in alphas ], dim=0)

        #alphas = torch.linspace( 0.0, 1.0, num_interpolations)
        #interpolated_latents = torch.stack( [ (1.0 - alpha) * latent1 + alpha * latent2 for alpha in alphas ], dim=0)
    
        generated_outputs = generator.predict( interpolated_latents.cpu().numpy())

        return ( interpolated_latents, generated_outputs, alphas,)


    def _plot_zy( self, interpolated_latents, full_interpolated_latents, generated_outputs, label, global_palette=False):
        """
        Create a single figure showing
        z.mean, z.std, z.full, y_hat and y.
        """

        # generator.predict() returns numpy; the inversion history path
        # passes torch tensors. Accept both.
        if not torch.is_tensor(generated_outputs):
            generated_outputs = torch.as_tensor(generated_outputs)

        z_flat = interpolated_latents.reshape(interpolated_latents.shape[0], -1)
        vrange = torch.quantile( z_flat.abs(), q=0.99, dim=1)
        z_min = -vrange
        z_max = vrange

        # torch tensor
        #z_min = interpolated_latents.amin(dim=(1, 2, 3))
        #z_max = interpolated_latents.amax(dim=(1, 2, 3)) / 4.

        log.info(f"z_min = {z_min}")
        log.info(f"z_max = {z_max}")

        y_min = generated_outputs.amin(dim=(1, 2, 3))
        y_max = generated_outputs.amax(dim=(1, 2, 3))

        log.info(f"y_min = {y_min}")
        log.info(f"y_max = {y_max}")

        fig = viewer.zy_view( z=interpolated_latents.detach().cpu().numpy(), 
            z_full=full_interpolated_latents.detach().cpu().numpy(), 
            y=generated_outputs.detach().cpu().numpy(),
            z_min=z_min, z_max=z_max, y_min=y_min, y_max=y_max,global_palette=global_palette,
            samples=list(
                range(interpolated_latents.shape[0])
            ),
            colorbar=True,
            title=label,
        )
    
        return fig



    def _latent_to_full_image(self, latents):
        """
        Convert
    
            (N, 512, H, W)
    
        into
    
            (N, H*32, W*16)
    
        where each spatial position (i,j)
        is expanded into a 32x16 tile
        containing the 512 latent values.
    
        Parameters
        ----------
        latents : torch.Tensor
            Shape (N, 512, H, W)
    
        Returns
        -------
        torch.Tensor
            Shape (N, H*32, W*16)
        """
    
        assert torch.is_tensor(latents), f"Expected torch.Tensor, got {type(latents)}"
    
        N, C, H, W = latents.shape
    
        assert C == 512, f"Expected 512 channels but got {C}"
    
        # (N,512,H,W) # -> # (N,32,16,H,W)
        z = latents.reshape( N, 32, 16, H, W)
    
        # (N,32,16,H,W) # -> # (N,H,32,W,16) 
        z = z.permute( 0, 3, 1, 4, 2)
    
        # (N,H,32,W,16) # -> # (N,H*32,W*16)
        z = z.reshape( N, H * 32, W * 16)
    
        return z


    def eval_along_latent_direction( self, mlflow_client, run, generator, encoder, x, global_palette=False,
                                     num_interpolations=10, alpha_min=0.0, alpha_max=2.0, name="latent_direction",):
        """
        Evaluate decoder behaviour along the line
        generated by latent vector p.
    
            z(alpha) = alpha * p
        """
        p = self.predict(encoder, x)
        if p.ndim == 4 and p.shape[0] == 1:
            p = p.squeeze(0)
        p = torch.as_tensor( p, dtype=torch.float32 )

        log.info(f"Latent vector p shape: {p.shape}, min: {p.min()}, max: {p.max()}")
    
        ( line_latents, generated_outputs, alphas,) = self._generate_latent_line(
            generator=generator,
            p=p,
            num_interpolations=num_interpolations,
            alpha_min=alpha_min,
            alpha_max=alpha_max,
        )
    
        label = f"Latent interpolation (alpha in [{alpha_min:.2f}, {alpha_max:.2f}])"
        z_full = self._latent_to_full_image( line_latents)
        fig = self._plot_zy( line_latents, z_full, generated_outputs, label, global_palette=global_palette)
        mlflow_client.log_figure( run.info.run_id, fig, f"{name}.png")
    
        log.info(
            f"Generated {num_interpolations} latent points "
            f"along vector p for "
            f"alpha in [{alpha_min}, {alpha_max}]"
        )


    def _eval_by_strategy(self, mlflow_client, run, generator, num_interpolations, strategy, latent_vectors, distance_matrix, extrapolate):

        if extrapolate:
            extrapolate_label = "_extrapolate"
        else:
            extrapolate_label = "_interpolate"

        idx1, idx2 = self._find_pairs( distance_matrix=distance_matrix, strategy=strategy)
        log.info(
            f"Closest latent samples: "
            f"idx1={idx1}, "
            f"idx2={idx2}, "
            f"distance_matrix={distance_matrix[idx1, idx2].item():.6f}"
        )
    
        latent1 = latent_vectors[idx1]
        latent2 = latent_vectors[idx2]

        # Interpolate between the two latent vectors and generate the corresponding outputs 
        interpolated_latents, generated_outputs, _ = self._interpolate_latent_points( generator,
                                                                                      latent1, latent2, 
                                                                                      num_interpolations,
                                                                                      extrapolate )
        label = f"Interpolation between models ({idx1} -> {idx2})"
        z_full = self._latent_to_full_image(interpolated_latents) 
        fig = self._plot_zy( interpolated_latents, z_full, generated_outputs, label)
        mlflow_client.log_figure( run.info.run_id, fig, strategy + extrapolate_label + "_latent_space_smoothness.png")
    
        log.info( f"Generated {num_interpolations} " f"interpolated latent samples " f"between {idx1} and {idx2}.")

        return latent2 - latent1

    def eval_latent_space_smoothness( self, mlflow_client, run, generator, encoder, num_interpolations=10, extrapolate=False):
        """
        Evaluate latent-space smoothness.

        The endpoint pool is the TRUE velocity models only (highest
        resolution): under the multiscale layout the test stack interleaves
        four versions per Example, and a distance matrix over all rows would
        let max/min/random pick smoothed versions or near-duplicate version
        pairs (user-reported misbehaviour, 2026-11-29). SR runs are
        unaffected (stride 1 over true-only rows).
        """
        fm_type_ = self.g.gvars.get_fm_type()
        k = len(SCALE_VERSION_NAMES) if (fm_type_ and is_multiscale(fm_type_)) else 1
        latent_vectors, distance_matrix = self._build_latent_vectors_and_cosine_distance(encoder=encoder, X=self.cropped_x_test[0::k])

        p_diff = dict()

        strategies=( "max", "min", "random")  # Choose the strategy for selecting latent points: "min", "max", or "random" 
        for s in strategies:
            p_diff[s] = self._eval_by_strategy(mlflow_client, run, generator, num_interpolations, s, latent_vectors, distance_matrix, extrapolate)

        return p_diff

    def eval_generator(self, mlflow_client=None, run=None, generator=None, encoder=None):

        # latent = torch.as_tensor( latent_value, dtype=torch.float32) # for inversion

        # Generate latent space samples
        #n = self.g.gvars.get_raw_test_data().get_current_data().get_X().shape[0]    
        #z = torch.randn(n,512,21,25).to(self.device) # (batch, channels, height, width)

        # Predict 
        #y_hat = self.predict(generator, encoder.predict(self.cropped_x_test))
        y_hat = self.predict(generator, self.predict(encoder, self.cropped_x_test))

        # Evaluate
        mse, mae, ssim, ssim_qmap = self.evaluation(self.cropped_y_test, y_hat)
        # Log results and parameters in mlflow
        self.log_evaluation_results(
                mlflow_client=mlflow_client, run=run, 
                mae=mae, mse=mse, ssim=ssim, ssim_qmap=ssim_qmap, 
                y=self.cropped_y_test, y_hat=y_hat, label="gen"
            )

        return mse, mae, ssim, ssim_qmap

    def eval_autoencoder(self, mlflow_client=None, run=None, model=None):

        # Predict 
        y_hat = self.predict(model, self.cropped_x_test)
        # Evaluate
        mse, mae, ssim, ssim_qmap = self.evaluation(self.cropped_y_test, y_hat)
        # Log results 
        self.log_evaluation_results(
                mlflow_client=mlflow_client, run=run, 
                mae=mae, mse=mse, ssim=ssim, ssim_qmap=ssim_qmap, 
                y=self.cropped_y_test, y_hat=y_hat, label="ae"
            )
        return mse, mae, ssim, ssim_qmap

    def predict(self, skorch_model, X):
        log.info(f"skorch_mode xxx = {type(skorch_model)}")
        skorch_model.module_.eval() # it might not be necessary, because skorch probably does it internally in predict
        return skorch_model.predict(X)

    def evaluation(self, Y, Y_hat):
        mae, _  = self.mae(Y, Y_hat)
        mse, _  = self.mse(Y, Y_hat)
        ssim, ssim_qmap = self.ssim(Y, Y_hat)
        if self.g.verbose:
            log.info(f"MSE over test set is: mean={mse.mean()}, std={mse.std()}, min={mse.min()}, max={mse.max()}")
            log.info(f"MAE over test set is: mean={mae.mean()}, std={mae.std()}, min={mae.min()}, max={mae.max()}")
            log.info(f"SSIM over test set is: mean={ssim.mean()}, std={ssim.std()}, min={ssim.min()}, max={ssim.max()}")
        return mse, mae, ssim, ssim_qmap   

    def log_params(self, mlflow_client, run, skorch_model, lr_scheduler=None, patience=None):   

        model_size=sum(p.numel() for p in skorch_model.module_.parameters())

        self.log_parameters(mlflow_client=mlflow_client, run=run, 
                params=self.task.get_item(0), 
                model_size=model_size, lr_scheduler=lr_scheduler,
                patience=patience, seed=self.g.gvars.get_seed(),
                test_perc=self.g.gvars.get_test_perc(), train_indexes=self.g.gvars.get_train_indexes(), test_indexes=self.g.gvars.get_test_indexes()
            )

    #def set_torch_device(self, device):
    #    self.device = torch.device(device)
    #    if torch.cuda.is_available():
    #        torch.cuda.empty_cache()

    def create_model(self, cb=None, device=None, grid=None):

        self._check_fm_type()
        if self.g.verbose_level > 0:
            n_channels = self.model_data_size['nchannels']
            log.info(f"N_CHANNELS = {n_channels}")
            log.info(f"is_transformer = {self.g.gvars.is_transformer()}")
            log.info(f"task device = {self.task.get_device()}")
            log.info(f"device = {device}")
            log.info(f"device type = {type(device)}")
            log.info(f"cuda current device = {torch.cuda.current_device()}")
            log.info(f"type of grid = {type(grid)}")
            log.info(f"grid = {grid}")

        # NOTE: the inference app passes FLAT grid items (InferenceGrid);
        # the inversion app nests them under 'inference_grid' (InversionGrid).
        # Accept both shapes.
        item_grid = grid.get("inference_grid", grid)

        autoencoder = ScoredSkorchModel(
            module=EncoderDecoder,
            device=device,
            callbacks=cb,
            seed=self.g.gvars.get_seed(),
            **item_grid["skorch_model_params"][0]
        )

        autoencoder.initialize()

        if self.g.verbose:
            input_size = ( 
                1, 
                self.model_data_size['nchannels'],
                self.model_data_size['nz_cut'], 
                self.model_data_size['nx_cut'],
            )
            print(autoencoder.module_.summary(input_size=input_size))

        autoencoder.load_params(
            f_params=item_grid["weights_files"][0],
#            f_optimizer=grid["optimizer_file"],
#            f_criterion=grid["criterion_file"],
        )

        encoder = SkorchEncoderModelBuilder().build(autoencoder=autoencoder.module_, device=device)
        encoder.initialize()    

        decoder = SkorchGeneratorModelBuilder().build(autoencoder=autoencoder.module_, device=device)
        decoder.initialize()

        return autoencoder, encoder, decoder



class InversionTaskProcessing(InferenceTaskProcessing):
    def __init__(self, task_processing_globals=None, task=None):
        super().__init__(task_processing_globals=task_processing_globals, task=task)
        self.generator = None
        self.encoder = None

    def run(self):
        assert str(self.device) == self.task.get_device(), f"Logical internal error"
        utl.set_seed(self.g.gvars.get_seed())

        # find model architecture compatible sizes
        self.model_data_size = self.get_model_data_size()
        if self.g.verbose:
            log.info(f"model_data_size: {self.model_data_size}")
            log.info(f"[ START ] Refit using taks id {self.task.get_id()} with {self.task.get_n_items()} hyper-parameters instances.")

        # set the target device
        if torch.cuda.is_available():
            print (f"-----------------------")
            print (f"cuda current device : {torch.cuda.current_device()}")
            print (f"self.device : {self.device}")
            print (f"-----------------------")
            torch.cuda.device(self.device)
            print (f"[ thread {self.task.get_id()} cuda current device : {torch.cuda.current_device()}")
            torch.cuda.empty_cache()
            self.stream = torch.cuda.Stream(device=self.device)
        #self.set_torch_device(self.task.get_device())
        
        with torch.cuda.stream(self.stream):

            # deal with mlflow client and run
            mlflow_client, run = MLFlowUtils.create_client_and_get_run(
                mlflow_=self.g.mlflow, 
                experiment_id=self.g.gvars.get_experiment_tracking_id(),
                execution_id=self.g.gvars.get_execution_id(), 
                execution_name=self.g.gvars.get_execution_name()
            )

            _, refit_cbs, lr_scheduler, patience = self.create_callbacks(
                mlflow_client=mlflow_client, 
                run=run,
                is_one_step_training=True, is_inversion=True,
            )
            log.info(f"refit_cbs = {refit_cbs}")


            # Create models
            print (f"-----------------------")
            print (f"[ thread {self.task.get_id()} cuda current device : {torch.cuda.current_device()}")
            log.debug("Calling create_model with device and task")
            log.line()
            log.info(f"grid = {self.task.get_item(0)['inference_grid']['skorch_model_params']}")
            log.line()
            grid =self.task.get_item(0)
            self.model, self.encoder, self.generator, self.inversion = self.create_model(device=self.device, grid=grid, cb=refit_cbs)

            # Prepare datasets
            self.cropped_x, self.cropped_y, self.cropped_x_test, self.cropped_y_test = self.crop_data(device=None)


            latent_example_idx = self.g.gvars.get_latent_init_idx()

            # Example indices for the SR campaign's three difficult targets.
            # Under the multiscale layout each Example owns 4 consecutive rows
            # (row = 4*example + version), so the true-model row of Example i
            # is 4*i; SR runs keep scale=1 (rows are Examples). Logged
            # indices stay Example ids for comparability.
            fm_type_ = self.g.gvars.get_fm_type()
            row_scale = len(SCALE_VERSION_NAMES) if (fm_type_ and is_multiscale(fm_type_)) else 1

            # ---- target list ------------------------------------------------
            # Positional test-Example indices. 'all' inverts every test
            # Example (the final-eval protocol: the main metric is computed
            # over the whole held-out set); otherwise a comma-separated list.
            # Backpropagation-history figures stay limited to the canonical
            # {1, 10, 20} (+ the OOD models) regardless of the target count.
            targets_spec = self.g.gvars.get_invert_targets()
            n_test_examples = self.cropped_x_test.shape[0] // row_scale
            if str(targets_spec).strip().lower() == "all":
                models_to_invert = list(range(n_test_examples))
                fig_idx_set = {1, 10, 20}
            else:
                models_to_invert = [int(v) for v in str(targets_spec).split(",")]
                fig_idx_set = set(models_to_invert)

            # suave3 (lowres) image of one Example, cropped like the stacks —
            # used by the lowres inits when the data stack is single-scale
            # (SR): the suave families are loaded as models even though the
            # identity stack holds only the true models.
            def _lowres_family_img(split, idx):
                models = self.g.gvars.get_raw_train_models() if split == "train" \
                    else self.g.gvars.get_raw_test_models()
                arr = models.get_lowres_models().get_models()[idx]
                nz_cut = self.model_data_size['nz_cut']
                nx_cut = self.model_data_size['nx_cut']
                return torch.as_tensor(
                    np.asarray(arr[:nz_cut, :nx_cut], dtype=np.float32)[None, None])

            # 'trained' init latent: shared by every target (train-stack
            # example latent_example_idx, encoded once).
            init_latent = None
            if grid['latent_init'] == "trained":
                latent_row = latent_example_idx * row_scale
                init_latent = self.predict(self.encoder,self.cropped_x[latent_row:latent_row+1])
            elif grid['latent_init'] == "trained_lowres_train":
                # Smooth-start ablation: encode the suave3 (lowres) version of
                # the TRAIN example latent_example_idx — a smooth model that
                # is NOT the target's own suave3 (that is 'trained_lowres').
                # Isolates the effect of starting smooth from the effect of
                # knowing the target (the FWI cycle-skipping analogue).
                if row_scale > 1:
                    lowres_row = latent_example_idx * row_scale + (row_scale - 1)
                    img = self.cropped_x[lowres_row:lowres_row+1]
                else:
                    img = _lowres_family_img("train", latent_example_idx)
                init_latent = self.predict(self.encoder, img)

            inverted_models = dict()

            for idx in models_to_invert:
                row = idx * row_scale
                lowres_img = None
                if row_scale > 1:
                    # FWI-style init source: the low-resolution (suave3)
                    # version of the TARGET Example itself — the smoothed
                    # initial model an FWI loop would start from. The
                    # target's versions live in the TEST stack (row =
                    # 4*idx + version); the train stack holds a different
                    # Example set.
                    lowres_img = self.cropped_x_test[row + row_scale - 1: row + row_scale]
                else:
                    # SR: single-scale stack — take the target's suave3 image
                    # from the loaded model families instead.
                    lowres_img = _lowres_family_img("test", idx)
                inverted_models[idx] = self._invert_single(
                    mlflow_client=mlflow_client, run=run, grid=grid, label=str(idx),
                    x=self.cropped_x_test[row:row+1], y=self.cropped_y_test[row:row+1],
                    init_latent=init_latent, lowres_img=lowres_img,
                    log_history=(idx in fig_idx_set))

            # Log the in-distribution metrics BEFORE touching the OOD
            # targets — a failure in the OOD block must never destroy the
            # main all-example metric.
            results = self._collect_results(inverted_models)

            mse = results["mse"]
            mae = results["mae"]
            ssim = results["ssim"]
            ssim_qmap = results["ssim_qmap"]
            y = results["y"]
            y_hat = results["y_hat"]

            log.info(f"y.shape = {y.shape}")

            self.log_evaluation_results(
                mlflow_client=mlflow_client, run=run, label="inversion",
                mae=mae, mse=mse, ssim=ssim, ssim_qmap=ssim_qmap, 
                y=y, y_hat=y_hat,
                fig_samples=sorted(fig_idx_set)
            )

            # OOD targets (Marmousi/Sigsbee): the identical treatment — same
            # init logic, same backpropagation-history figures — but their
            # metrics are logged under the separate 'inversion_ood' label and
            # do NOT enter the final 'inversion_*_test_set' aggregates
            # (decision 2026-11-30). Target = the OOD model's true version.
            inverted_ood = dict()
            for name, versions in (getattr(self.g.gvars, "ood_examples", None) or []):
                y_ood = torch.as_tensor(np.asarray(versions["true"], dtype=np.float32)[None, None])
                assert y_ood.shape[-2:] == self.cropped_y_test.shape[-2:], (
                    f"OOD '{name}' grid {tuple(y_ood.shape)} differs from the model "
                    f"input grid {tuple(self.cropped_y_test.shape)}")
                # The OOD ladder is engine-agnostic (model images, not stack
                # rows): the target's own suave3 comes straight from the npz
                # for BOTH engines — including single-scale SR runs.
                lowres_img = torch.as_tensor(
                    np.asarray(versions[SCALE_VERSION_NAMES[-1]], dtype=np.float32)[None, None])
                inverted_ood[name.lower()] = self._invert_single(
                    mlflow_client=mlflow_client, run=run, grid=grid, label=name.lower(),
                    x=y_ood, y=y_ood, init_latent=init_latent, lowres_img=lowres_img)

            # OOD models: same figures/metric keys under a separate label so
            # they never blend into the final in-distribution aggregates.
            if inverted_ood:
                ood_results = self._collect_results(inverted_ood)
                self.log_evaluation_results(
                    mlflow_client=mlflow_client, run=run, label="inversion_ood",
                    mae=ood_results["mae"], mse=ood_results["mse"], ssim=ood_results["ssim"],
                    ssim_qmap=ood_results["ssim_qmap"], y=ood_results["y"], y_hat=ood_results["y_hat"])

            torch_model = self.model.module_
            model_size=sum(p.numel() for p in torch_model.parameters())
            self.log_parameters(mlflow_client=mlflow_client, run=run, 
                params=self.task.get_item(0), 
                model_size=model_size, lr_scheduler=lr_scheduler,
                patience=patience, seed=self.g.gvars.get_seed(),
                test_perc=self.g.gvars.get_test_perc(), train_indexes=self.g.gvars.get_train_indexes(), test_indexes=self.g.gvars.get_test_indexes()
            )


            # Placeholder for actual evaluation results   
            #mse, mae, ssim = np.random.rand(3), np.random.rand(3), np.random.rand(3)

        if self.g.verbose:
            log.info(f"[ END ] Inversion finished.")

        return mse, mae, ssim

    def _invert_single(self, mlflow_client=None, run=None, grid=None, label="",
                       x=None, y=None, init_latent=None, lowres_img=None,
                       log_history=True):
        """Invert one target model: optimize the latent so the generator
        regenerates `y`, then log the backpropagation-history figure under
        `{label}_inversion_history.png` and return the per-target metrics.

        init_latent: ready-made starting latent (the shared 'trained' init,
                     encoded once by the caller).
        lowres_img:  low-resolution image for the 'trained_lowres' init (the
                     target's own suave3 version), encoded here.
        'random'/'randomn'/'zeros' inits need no source image and are handled
        by the inversion builder itself.
        """
        self.inversion.initialize() # construct a new inversion object

        if init_latent is not None:
            self.inversion.module_.set_latent(init_latent)
        elif grid['latent_init'] == "trained_lowres":
            assert lowres_img is not None, \
                "latent_init='trained_lowres' requires the target's lowres image (multiscale data)"
            self.inversion.module_.set_latent(self.predict(self.encoder, lowres_img))

        self.inversion.partial_fit(x, y) # it is important to not call inversion.initialize() again after set_latent()

        # Generate from inverted latent
        y_hat = self.predict(self.generator, self.inversion.module_.latent)

        # use mse (loss) and ssim (index) metrics
        mse, _  = self.mse(y, y_hat)
        mae, _  = self.mae(y, y_hat)
        ssim, ssim_qmap = self.ssim(y, y_hat)
        if self.g.verbose:
            log.info(f"\t[ {label} ] MSE mean over test set is: {mse.mean()}")
            log.info(f"\t[ {label} ] MAE mean over test set is: {mae.mean()}")
            log.info(f"\t[ {label} ] SSIM mean over test set is: {ssim.mean()}")

        # Log training history — gated: when inverting the full test set,
        # only the canonical targets (+ OOD) produce figures
        if log_history:
            latent_h, y_hat_h, loss_h, epoch_h = self._collect_history(self.g.gvars.get_training_history())
            self.log_training_history(mlflow_client, run, label, latent_h, y_hat_h, loss_h, epoch_h)

        return { "y_hat": y_hat, "y": y, "mse" : mse, "mae": mae, "ssim": ssim, "ssim_qmap": ssim_qmap}

    def log_training_history(self, mlflow_client, run, idx, z, y, loss, epoch):
        filename = f"{idx}_inversion_history"
        label = f"Inverions history on model {idx}"

        z_full = self._latent_to_full_image( z )
        fig = self._plot_zy( z, z_full, y, label, global_palette=False)
        mlflow_client.log_figure( run.info.run_id, fig, f"{filename}.png")


    def create_model(self, cb=None, device=None, grid=None):

        autoencoder, encoder, generator = super().create_model(cb=None, device=device, grid=grid) 

        inversion = SkorchGeneratorInversionBuilder().build( 
            generator=generator.module_, latent_shape=(1, 512, 21, 25), latent_init=grid['latent_init'], latent_value=None, 
            seed=self.g.gvars.get_seed(), device=device, max_epochs=grid['max_epochs'], lr=grid['lr'], callbacks=cb
        )
        inversion.initialize()    

        return autoencoder, encoder, generator, inversion

    def _collect_results(self, inverted_models):
    
        keys = sorted(inverted_models)
    
        scalar_metrics = ["mse", "mae", "ssim"]
        tensor_metrics = ["ssim_qmap", "y", "y_hat"]
    
        results = {"idx": np.array(keys)}
    
        for metric in scalar_metrics:
            results[metric] = np.array( [inverted_models[idx][metric] for idx in keys])
    
        for metric in tensor_metrics:
            results[metric] = np.concatenate( [inverted_models[idx][metric] for idx in keys])
    
        return results

    def _collect_history(self, history):

        latent_h = torch.cat( [ l for l in history["latent"]], dim=0 )
        y_hat_h  = torch.cat( [ m for m in history["y_hat"]], dim=0 )
        loss_h = torch.as_tensor( history["loss"] )
        epoch_h = torch.as_tensor( history["epoch"] )
    
        return latent_h, y_hat_h, loss_h, epoch_h




