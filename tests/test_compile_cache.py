"""torch.compile in training: when it is on, and that cached traces of custom autograd functions are never stale."""
import types

import pytest
import torch

from gpu_device import DEV, needs_gpu
from omnipose.models import train as T


def test_when_training_compiles():
    m = types.SimpleNamespace(device=torch.device("mps"))
    n = T._COMPILE_AFTER["mps"]
    assert T._use_compile(m, None, n) and not T._use_compile(m, None, n - 1)
    assert T._use_compile(m, True, 1) and not T._use_compile(m, False, 10 ** 6)
    for device in ("cpu", "cuda"):                              # slower on NVIDIA in real training
        assert not T._use_compile(types.SimpleNamespace(device=torch.device(device)), None, 10 ** 6)


@needs_gpu
def test_cached_autograd_functions_are_not_stale(tmp_path, monkeypatch):
    """The cache is allowed for custom autograd functions (_let_compile_cache_ndtorch). Two functions that differ only in their
    backward, or only in their forward, must not share an entry; the same one must."""
    from torch._dynamo.utils import counters
    if DEV.type == "cuda" and torch.cuda.get_device_capability() < (7, 0):
        pytest.skip("torch.compile does not support this GPU")
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path))
    T._let_compile_cache_ndtorch()

    def grad(a, b):
        class F(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return x * a

            @staticmethod
            def backward(ctx, g):
                return g * b
        torch._dynamo.reset()
        counters.clear()
        x = torch.linspace(0, 1, 8, device=DEV, requires_grad=True)
        y = torch.compile(lambda x: F.apply(x.sin()))(x)
        y.sum().backward()
        assert torch.allclose(y, a * x.sin()) and torch.allclose(x.grad, b * x.cos())
        return counters["aot_autograd"].get("autograd_cache_hit", 0)
    first = [grad(2.0, 3.0), grad(2.0, 5.0), grad(4.0, 3.0)]
    assert first == [0, 0, 0]
    assert grad(2.0, 3.0) == 1
    torch._dynamo.reset()
