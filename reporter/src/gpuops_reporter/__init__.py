"""Report a training run to gpuops from wherever it trains.

from gpuops_reporter import Reporter                    # plain Python
from gpuops_reporter.hf import GpuopsCallback           # Hugging Face Trainer
from gpuops_reporter.lightning import GpuopsCallback    # PyTorch Lightning
"""

from .core import Reporter, is_main_process

__all__ = ["Reporter", "is_main_process"]
__version__ = "0.1.0"
