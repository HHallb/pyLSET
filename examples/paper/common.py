"""Shared settings of the scripts that reproduce the examples of the pyLSET paper."""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
# Only needed if pyLSET is not installed: use the source folder of the repository
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', 'src')))
import pylset  # noqa: E402

THREADS = 4


def device_options(device=None, number=0):
    """Settings for `setup_simulation()` that select the GPU `number` if one is available, else the CPU.
    `device` ('GPU' or 'CPU') overrides the choice, as does the environment variable PYLSET_DEVICE."""
    device = device or os.environ.get('PYLSET_DEVICE') or ('GPU' if torch.cuda.is_available() else 'CPU')
    opts = dict(device_type=device.upper(), torch_threads=THREADS, torch_threads_interop=THREADS)
    if opts['device_type'] == 'GPU':
        opts['device_number'] = number
    return opts


def output_dir(name):
    """Folder for the results of one example, next to the scripts."""
    path = os.path.join(HERE, 'output', name)
    os.makedirs(path, exist_ok=True)
    return path
