"""The GPU the shared GPU tests run on: NVIDIA if there is one, else Apple."""
from importlib.util import find_spec

import pytest
import torch

from omnipose.core.affinity_triton import device_ok

DEV = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
needs_gpu = pytest.mark.skipif(DEV.type == "cpu", reason="needs an NVIDIA or Apple GPU")
needs_kernels = pytest.mark.skipif(DEV.type == "cpu" or not device_ok(torch.zeros(1, device=DEV)),
                                   reason="needs an NVIDIA GPU with Triton 3 or an Apple GPU")
needs_cuda = pytest.mark.skipif(DEV.type != "cuda", reason="needs CUDA")
needs_noise = pytest.mark.skipif(find_spec("ocdkit.noise") is None, reason="gpu_augment needs an ocdkit newer than 0.0.9")
