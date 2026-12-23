"""One-time timing of memory order and torch.compile (models/step_tuning.py), and mixed precision on GPUs without tensor cores."""
import copy
import types

import pytest
import torch
import torch.nn as nn

from gpu_device import needs_cuda
from omnipose.models import step_tuning as st
from omnipose.models import train as T

SHAPE = (2, 3, 16, 16)
NAMES = {(c, o): st._name(c, o) for c in (False, True) for o in (False, True)}


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("OMNIPOSE_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("OMNIPOSE_STEP_TUNING", raising=False)


@pytest.fixture
def fake(cache, monkeypatch):
    """choose() with given step times instead of a GPU. Returns the list of candidates it asked to time."""
    asked = []

    def setup(first, last, cfirst=None, clast=None):
        times = dict(zip(NAMES.values(), (first, last, cfirst, clast)))
        monkeypatch.setattr(st, "setup_key", lambda *a: "gpu")

        def measure(net, shape, autocast, device, wanted, known):
            asked.extend(wanted)
            return {**known, **{NAMES[w]: times[NAMES[w]] for w in wanted}}
        monkeypatch.setattr(st, "_measure", measure)
        return asked
    return setup


def pick(steps, **kw):
    return st.choose(None, SHAPE, True, "cuda", steps, **kw)


def test_picks_the_fastest_and_remembers_it(fake):
    asked = fake(0.26, 0.19, 0.22, 0.17)
    assert pick(32000) == (True, True) and len(asked) == 4
    assert pick(32000) == (True, True) and len(asked) == 4              # from the file
    asked = fake(0.26, 0.26, 0.20, 0.24)
    assert pick(32000, measure=False) == (True, True)                   # what is on file, not what would be measured


def test_short_runs_do_not_compile(fake):
    asked = fake(0.26, 0.19, 0.22, 0.10)
    assert pick(st.ORDER_STEPS - 1) is None and not asked
    assert pick(2000) == (False, True) and asked == [(False, False), (False, True)]
    assert pick(8000) == (True, True) and len(asked) == 4               # 25 minutes at 0.19 s per step


def test_compile_must_win_clearly_and_be_possible(fake):
    fake(0.200, 0.300, 0.196, 0.300)
    assert pick(32000) == (False, False)                                # 2 % is within the margin
    assert pick(32000, can_compile=False) == (False, False)


def test_the_callers_choice_stands(fake):
    asked = fake(0.26, 0.19, 0.22, 0.17)
    assert pick(32000, channels_last=False) == (True, False) and all(not o for _, o in asked)
    assert pick(32000, compile=False) == (False, True)
    assert pick(32000, channels_last=False, compile=False) is None


def test_failed_candidates_are_skipped(fake):
    fake(None, 0.19, None, None)
    assert pick(32000) == (False, True)


def test_nothing_measured_leaves_it_to_the_rules(fake, monkeypatch):
    fake(None, None, None, None)
    assert pick(32000) is None
    assert pick(32000, measure=False) is None
    monkeypatch.setenv("OMNIPOSE_STEP_TUNING", "0")
    assert pick(32000) is None


def test_a_damaged_file_is_ignored(cache):
    st._save("a", {"x": 1.0})
    st._save("b", {"y": 2.0})
    assert st._load() == {"a": {"x": 1.0}, "b": {"y": 2.0}}
    with open(st.cache_file(), "w") as fh:
        fh.write("{broken")
    assert st._load() == {}


@needs_cuda
def test_measuring_leaves_no_trace(cache):
    """Weights, batch-norm statistics, gradients, mode, memory order, and the random stream are as before."""
    dev = torch.device("cuda")
    net = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(), nn.Dropout(0.5), nn.Conv2d(8, 4, 3, padding=1)).to(dev).eval()
    net[0].weight.grad = torch.ones_like(net[0].weight)
    before = copy.deepcopy(net.state_dict())
    torch.manual_seed(5)
    want = torch.rand(4), torch.rand(4, device=dev)
    torch.manual_seed(5)
    best = st.choose(net, SHAPE, True, dev, 1000, compile=False)
    assert best in ((False, False), (False, True)) and len(st._load()) == 1
    assert torch.equal(torch.rand(4), want[0]) and torch.equal(torch.rand(4, device=dev), want[1])
    after = net.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before) and not net.training
    assert net[0].weight.is_contiguous() and net[0].weight.grad.eq(1).all() and net[4].weight.grad is None


@pytest.mark.parametrize("name,mixed", [("NVIDIA GeForce GTX 1660 Ti", False), ("NVIDIA GeForce GTX 1650", False), ("NVIDIA GeForce MX450", False),
                                        ("NVIDIA T1000", False), ("Quadro T2000", False), ("Tesla T4", True), ("NVIDIA GeForce RTX 2080", True),
                                        ("NVIDIA GeForce GTX 1080", True), ("NVIDIA TITAN RTX", True), ("NVIDIA GeForce RTX 4090", True)])
def test_mixed_precision_default_in_3d(name, mixed, monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda d=None: name)
    m = types.SimpleNamespace(device=torch.device("cuda"), dim=3)
    assert T._use_autocast(m, None) is mixed
    assert T._use_autocast(m, True) is True and T._use_autocast(m, False) is False
