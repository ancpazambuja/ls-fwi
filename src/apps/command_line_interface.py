"""@package commando_line_interface.py
Module with the command line interface.
"""
import argparse

from src.utl.classes import Base
from src.utl.logging import Log as log


class CLI(Base):
    """!
    Base class for command line interface.
    """
    def __init__(self, name="CLI"):
        super().__init__(name=name)
        self.cl = argparse.ArgumentParser()
    
        self.cl.add_argument('--experiment_tracking_uri', type=str,
                            #default="http://bw23b07n01.ep.petrobras.com.br:31947/", help='mlflow uri')
                            default="http://gr14sm02.ep.petrobras.com.br:31947/", help='mlflow uri')
        self.cl.add_argument('--experiment_tracking_name', type=str,
                            default="deep_tomography_2.0_fallback", help='mlflow experiment name')
        self.cl.add_argument('--verbose_level', type=int,
                            default=0, help='verbose level in [0, 3] name')

    def parse_args(self):
        return self.cl.parse_args()


class LoadDataCLI(CLI):
    """!
    Implements the command line interface for base class with load data functionality.
    """
    def __init__(self,name="TrainCLI"):
        super().__init__(name=name)

        from src.utl.fm_types import FM_TYPES
        self.cl.add_argument('--fm_type', type=str, default=None,
                            choices=list(FM_TYPES),
                            help='foundation-model type (recorded as the fm.type tag); '
                                 'omit for unclassified runs')
        cl = self.cl
        cl.add_argument('--checkpoint_basedir', type=str,
                            default=None, help='Path where the checkpoint dir will be created.')
        cl.add_argument('--dataset_max_samples', type=int,
                            default=-1, help='Limits the number of dataset samples. -1 means all data')
        cl.add_argument('--dataset_type', type=str,
                            default=None, help='dataset type. (deep, shallow)')
        cl.add_argument('--dataset_resolution', type=str,
                            default='high', help='dataset resolution. (high, mid, low)')
        cl.add_argument('--seed', type=int,
                            default=-1, help='random seed in [0,inf]. -1 means non-deterministic')
        cl.add_argument('--test_perc', type=float,
                            default=0.1, help='test set holdout percentage')
        cl.add_argument('--execution_id', type=str,
                            default=None, help='execution id (for mlflow logging purposes). Used in case of restarting the job.')
        cl.add_argument('--label_id', type=str,
                            default="undefined", help='main label of the execution (for mlflow logging purposes)')
        cl.add_argument('--device', type=str,
                        default="cuda:0", help="which device the training or evaluation will use ('cpu', 'cuda:all', 'cuda:[0-num_gpus-1).")


class InferenceCLI(LoadDataCLI):
    """!
    Implements the command line interface for inference.
    """
    def __init__(self,name="InferenceCLI"):
        super().__init__(name=name)
        cl = self.cl
        cl.add_argument('--ood_npz', type=str,
            default=None, help='optional .npz with preprocessed OOD model ladders '
                               '(keys <name>__<version>, built by scripts/prepare_ood_models.py) '
                               'for the lower2higher multiscale diagnostics')
        cl.add_argument('--model_path', type=str,
            default=None, help='path to the trained model to be used for inference')
#        cl.add_argument('--model_name', type=str,
#            default=None, help='name of the trained model to be used for inference')
        cl.add_argument('--refit_run_id', type=str,
            default=None, help='run id of the refit execution. Used in case of restarting the job.')
        cl.add_argument('--refit_experiment_tracking_name', type=str,
            default=None, help='Name of the experiment which contains the gs_best_run_id.')
        cl.add_argument('--model_arch', type=str,
                            default="undefined", help='model architecture to be used. (encdec, transencdec)')

class InversionCLI(InferenceCLI):
    """!
    Implements the command line interface for inversion.
    """
    def __init__(self,name="InversionCLI"):
        super().__init__(name=name)
        cl = self.cl
        cl.add_argument('--max_epochs', type=int,
                            default=130, help='maximum number of training epochs')
        cl.add_argument('--latent_init_idx', type=int,
                            default=0, help='EncoderDecoder-training-set-example index for initializing the latent space before inversion')
        cl.add_argument('--latent_init', type=str,
                            default="undefined", help='latent_init must be in (random, randomn, zeros, trained, trained_lowres, trained_lowres_train)')
        cl.add_argument('--lr', type=float,
                            default=0.1, help='learning rate for inversion')
        cl.add_argument('--invert_targets', type=str,
            default="1,10,20", help='"all" = invert every test Example (final-eval protocol: the '
                                   'main metric covers the whole held-out set), or a comma-separated '
                                   'list of positional test-Example indices; backpropagation-history '
                                   'figures stay limited to Examples {1, 10, 20} + the OOD models')



class TrainCLI(LoadDataCLI):
    """!
    Implements the command line interface for training.
    """
    def __init__(self,name="TrainCLI"):
        super().__init__(name=name)
        cl = self.cl
        cl.add_argument('--conv_filter_size_x', type=int,
                            default=13, help='convolution filter size in x direction')
        cl.add_argument('--conv_filter_size_z', type=int,
                            default=13, help='convolution filter size in z direction (depth)')
        cl.add_argument('--conv_dilation_size_x', type=int,
                            default=1, help='convolution filter dilation in x direction')
        cl.add_argument('--conv_dilation_size_z', type=int,
                            default=1, help='convolution filter dilation in z direction')
        cl.add_argument('--transposed_conv_filter_size_x', type=int,
                            default=2, help='transposed convolution filter size in x direction')
        cl.add_argument('--transposed_conv_filter_size_z', type=int,
                            default=2, help='transposed convolution filter size in z direction')
        cl.add_argument('--model_arch', type=str,
                            default="undefined", help='model architecture to be used. (encdec, transencdec)')
        cl.add_argument('--unembed_type', type=str,
                        default="paper", help="if use_transformers is true, indicates the unembed_type ('linear', 'paper', 'none')")
        cl.add_argument('--max_epochs', type=int,
                            default=130, help='maximum number of training epochs')
        cl.add_argument('--cv', type=int,
                            default=5, help='number of cross-validation subsets')
        cl.add_argument('--one_step_training', action=argparse.BooleanOptionalAction,
            default=True, help=' whether the training is in two phase or not.')
        cl.add_argument('--model_path', type=str,
            default=None, help='path to save the trained model after refit')
        
        

class RefitCLI(TrainCLI):
    """!
    Implements the command line interface for refit -- final training -- and evaluation.
    """
    def __init__(self,name="RefitCLI"):
        super().__init__(name=name)
        cl = self.cl
        cl.add_argument('--att_num_layers', type=int,
            default=None, help="Transformer's number of layers.")
        cl.add_argument('--refit', action=argparse.BooleanOptionalAction,
            help='indicates whether this execution is refit or not. Must be passed for double check.')
        cl.add_argument('--gs_best_run_id', type=str,
            default=None, help='Run id. Usually, the id of the best run of a gridsearch.')
        cl.add_argument('--gs_best_run_experiment_tracking_name', type=str,
            default=None, help='Name of the experiment which contains the gs_best_run_id.')

        




