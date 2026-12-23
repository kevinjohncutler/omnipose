"""Pick the memory order and torch.compile for training on an NVIDIA GPU by timing them there, once.

Which combination trains fastest depends on the GPU, the network, the precision, and the versions of PyTorch, cuDNN, and ndtorch, and
no table by GPU generation predicts it. So the first long run with a given setup times a few real network steps (forward and
backward on random input) in each candidate, and the timings are kept in ~/.cache/omnipose/step_timings.json for later runs.

    memory order     runs of at least ORDER_STEPS steps; costs a few seconds
    torch.compile    runs whose uncompiled steps would take at least COMPILE_SECONDS; costs one or two compiles (a few minutes), which
                     the run then reuses from PyTorch's own cache

The network, its batch-norm statistics, and the random number generators are left as they were. OMNIPOSE_STEP_TUNING=0 switches the
measurement off; the fixed rules in models/train.py apply then, and wherever nothing was measured."""
from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import time

import torch

log = logging.getLogger(__name__)
ORDER_STEPS = 500
COMPILE_SECONDS = 1200.0
MARGIN = 0.03                       # compile must win by this much: it also has to load at the start of every run


def cache_file():
    return os.path.join(os.environ.get("OMNIPOSE_CACHE_DIR") or os.path.join(os.path.expanduser("~"), ".cache", "omnipose"), "step_timings.json")


def _load():
    try:
        with open(cache_file()) as fh:
            d = json.load(fh)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _save(key, entry):
    """Merge into the file; a cache that cannot be written only costs the next run its measurement."""
    path = cache_file()
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        d = _load()
        d[key] = {**d.get(key, {}), **entry}
        with open(tmp, "w") as fh:
            json.dump(d, fh, indent=1)
        os.replace(tmp, path)
    except OSError as exc:
        log.warning("step timings not saved: %s", exc)


def setup_key(net, shape, autocast, device):
    """Everything the timings depend on, as readable text."""
    layers = hashlib.sha256(repr([(type(m).__module__, type(m).__qualname__) for m in net.modules()]
                                 + [tuple(p.shape) for p in net.parameters()]).encode()).hexdigest()[:12]
    nd = "none"
    if any(type(m).__module__.startswith("ndtorch") for m in net.modules()):
        from ndtorch import _ops
        nd = getattr(_ops, "CODE", None) or getattr(__import__("ndtorch"), "__version__", "unknown")     # CODE: a hash of its source
    c = torch.backends.cudnn
    return " | ".join(map(str, (torch.cuda.get_device_name(device), torch.__version__, f"cudnn {c.version()} deterministic {c.deterministic}",
                                f"ndtorch {nd}", "x".join(map(str, shape)), "mixed" if autocast else "fp32", layers)))


def _step_seconds(run, params, x, autocast, warmup, steps):
    times = []
    for i in range(warmup + steps):
        for p in params:
            p.grad = None
        torch.cuda.synchronize(x.device)
        t = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.float16) if autocast else contextlib.nullcontext():
            y = run(x)
        (y[0] if isinstance(y, (tuple, list)) else y).float().square().mean().backward()
        torch.cuda.synchronize(x.device)
        times.append(time.perf_counter() - t)
    return sorted(times[warmup:])[steps // 2]


@contextlib.contextmanager
def _untouched(net, device, fmt):
    """Restore the buffers, gradients, mode, memory order, and random state on the way out."""
    buffers = [(b, b.detach().clone()) for b in net.buffers()]
    grads = [(p, p.grad) for p in net.parameters()]
    training = net.training
    with torch.random.fork_rng(devices=[device]):
        try:
            net.train()
            yield
        finally:
            net.to(memory_format=torch.contiguous_format)
            with torch.no_grad():
                for b, v in buffers:
                    b.copy_(v)
            for p, g in grads:
                p.grad = g
            net.train(training)


def _measure(net, shape, autocast, device, wanted, known):
    """Seconds per step for each wanted (compiled, channels_last) candidate that is not known yet."""
    fmt = torch.channels_last if len(shape) == 4 else torch.channels_last_3d
    out = dict(known)
    params = list(net.parameters())
    with _untouched(net, device, fmt):
        for compiled, last in wanted:
            name = _name(compiled, last)
            if name in out:
                continue
            order = fmt if last else torch.contiguous_format
            try:
                net.to(memory_format=order)
                x = torch.randn(shape, device=device)
                x = torch.empty_like(x, memory_format=order).copy_(x)
                run = torch.compile(net, dynamic=False) if compiled else net
                out[name] = _step_seconds(run, params, x, autocast, 4, 10)
            except Exception as exc:         # out of memory, or a network torch.compile cannot handle: not a candidate here
                log.warning("%s could not be timed: %s", name, str(exc).split("\n")[0][:200])
                out[name] = None
            finally:
                x = run = None
                for p in params:
                    p.grad = None
                if compiled:
                    torch._dynamo.reset()
        torch.cuda.empty_cache()
    return out


def _name(compiled, last):
    return f"{'compiled' if compiled else 'uncompiled'}, channels-{'last' if last else 'first'}"


def _fastest(timed, candidates):
    t = {c: timed.get(_name(*c)) for c in candidates}
    t = {c: v * (1 + MARGIN if c[0] else 1) for c, v in t.items() if v}
    return min(t, key=t.get) if t else None


def choose(net, shape, autocast, device, steps, channels_last=None, compile=None, can_compile=True, measure=True):
    """The fastest (compile, channels_last) for a training run, or None when nothing was measured.

    The run has ``steps`` steps on input of ``shape`` ``(batch, channels, *spatial)``. ``channels_last`` / ``compile``: True or False keeps the caller's choice, None leaves it open."""
    if os.environ.get("OMNIPOSE_STEP_TUNING", "1") == "0" or steps < ORDER_STEPS or (channels_last is not None and compile is not None):
        return None
    orders = (False, True) if channels_last is None else (bool(channels_last),)
    key = setup_key(net, shape, autocast, device)
    timed = _load().get(key, {})
    start = dict(timed)
    if compile is not True:
        if measure and any(_name(False, o) not in timed for o in orders):
            log.info(">>>> Timing the memory orders for this GPU and network (once, a few seconds)")
            timed = _measure(net, shape, autocast, device, [(False, o) for o in orders], timed)
        best = _fastest(timed, [(False, o) for o in orders])
        long = best is not None and timed[_name(*best)] * steps >= COMPILE_SECONDS
    else:
        long = True
    consider = can_compile and compile is not False and long
    if consider and measure and any(_name(True, o) not in timed for o in orders):
        log.info(">>>> Timing torch.compile for this GPU and network (once, a few minutes; the run reuses the compiled code)")
        timed = _measure(net, shape, autocast, device, [(True, o) for o in orders], timed)
    if timed != start:
        _save(key, timed)
    candidates = ([] if compile is True else [(False, o) for o in orders]) + ([(True, o) for o in orders] if consider else [])
    best = _fastest(timed, candidates)
    if best is not None:
        log.info(">>>> Training %s (%s)", _name(*best), "; ".join(f"{k} {v * 1e3:.0f} ms" for k, v in timed.items() if v))
    return best
