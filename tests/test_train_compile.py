"""When training runs the network through torch.compile by default (models.train._use_compile)."""
import types

import pytest
import torch

from omnipose.core import fields
from omnipose.models import train as T


@pytest.mark.parametrize("device,dim", [("cuda", 2), ("mps", 2), ("mps", 3)])
def test_long_runs_compile(device, dim, monkeypatch):
    monkeypatch.setattr(fields, "_inductor_compiles_for", lambda d: True)
    m = types.SimpleNamespace(device=torch.device(device), dim=dim)
    n = T._COMPILE_AFTER[device, dim]
    assert T._use_compile(m, None, n) and not T._use_compile(m, None, n - 1)
    assert T._use_compile(m, True, 1) and not T._use_compile(m, False, 10 ** 6)


def test_asking_for_it_where_it_cannot_run_trains_without_it(monkeypatch):
    monkeypatch.setattr(fields, "_inductor_compiles_for", lambda d: False)
    assert not T._use_compile(types.SimpleNamespace(device=torch.device("cuda"), dim=2), True, 1)
    assert T._use_compile(types.SimpleNamespace(device=torch.device("mps"), dim=2), True, 1)


def test_where_it_stays_off(monkeypatch):
    for device, dim, works in (("cpu", 2, True), ("cuda", 3, True), ("cuda", 2, False)):      # False: no Triton, or an old GPU
        monkeypatch.setattr(fields, "_inductor_compiles_for", lambda d: works)
        assert not T._use_compile(types.SimpleNamespace(device=torch.device(device), dim=dim), None, 10 ** 6)
