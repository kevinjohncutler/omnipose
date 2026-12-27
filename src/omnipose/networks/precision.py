"""Device assignment and CUDA precision lock for reproducible numerics."""

from .imports import *


_CUDA_PRECISION_LOCKED = False
_ALLOW_TF32_ENV = os.environ.get("CELLPOSE_OMNI_ALLOW_TF32", "").lower() in {"1", "true", "yes", "on"}


def _lock_cuda_precision(device):
    """Disable TF32/autotuned kernels so CUDA numerics stay aligned with CPU."""
    global _CUDA_PRECISION_LOCKED

    if _ALLOW_TF32_ENV:
        if not _CUDA_PRECISION_LOCKED:
            core_logger.info(
                "CELLPOSE_OMNI_ALLOW_TF32 is set: CUDA uses TF32"
            )
            _CUDA_PRECISION_LOCKED = True
        return

    if _CUDA_PRECISION_LOCKED:
        return

    if not isinstance(device, torch.device) or device.type != 'cuda':
        return

    cudnn = getattr(torch.backends, 'cudnn', None)
    if cudnn is not None:
        cudnn.deterministic = True
        cudnn.benchmark = False
        if hasattr(cudnn, 'allow_tf32'):
            cudnn.allow_tf32 = False

    cuda_matmul = getattr(torch.backends, 'cuda', None)
    if cuda_matmul is not None:
        matmul = getattr(cuda_matmul, 'matmul', None)
        if matmul is not None and hasattr(matmul, 'allow_tf32'):
            matmul.allow_tf32 = False

    if hasattr(torch, 'set_float32_matmul_precision'):
        try:
            # "highest" is full float32. "high" means TF32 (10-bit mantissa) and would switch the flag above back on: that
            # displaced the sampling points of the GPU augmentation by up to 0.06 px on RTX 30 series and newer.
            torch.set_float32_matmul_precision('highest')
        except Exception:
            pass

    _CUDA_PRECISION_LOCKED = True
    core_logger.debug('CUDA in full precision with deterministic kernels')


_told = None


def _tell(text):
    """Say which device is used, once until it changes."""
    global _told
    if text != _told:
        _told = text
        core_logger.info(text)


def _gpu_name(device):
    if device.type == 'cuda' and torch.cuda.is_available():
        return torch.cuda.get_device_name(device)
    return 'the Apple GPU' if device.type == 'mps' else 'the GPU'


def assign_device(gpu=True, gpu_number=None):
    device, gpu_available = get_device(gpu_number)
    if gpu and gpu_available:
        _tell(f'using {_gpu_name(device)}')
        _lock_cuda_precision(device)
    elif gpu and not gpu_available:
        _tell('no GPU found, using the processor')
        device = torch_CPU
    else:
        _tell('using the processor')
        device = torch_CPU
    return device, gpu_available
