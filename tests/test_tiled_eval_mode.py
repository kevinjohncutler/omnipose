"""Regression test for tiled inference running in training mode (Omnipose 2.0.0).

A freshly constructed network is in training mode. ``eval(..., tile=True)`` called ``model.net`` directly, so
batch norm used each batch of tiles' own statistics and overwrote the stored running statistics: on blank
images this produced thousands of spurious masks, and every such call changed the model in memory.
"""
import numpy as np
import pytest
import torch

from omnipose.models import OmniModel


def _bn_state(net):
    return torch.cat([torch.cat([b.running_mean.flatten(), b.running_var.flatten()])
                      for b in net.modules() if isinstance(b, torch.nn.modules.batchnorm._BatchNorm)]).clone()


@pytest.fixture
def model():
    torch.manual_seed(0)
    m = OmniModel(gpu=False, pretrained_model=False, nclasses=2, nchan=1, dim=2, diam_mean=0)
    # give batch norm non-trivial running statistics, as a trained model has
    for b in m.net.modules():
        if isinstance(b, torch.nn.modules.batchnorm._BatchNorm):
            b.running_mean.normal_(0, 1)
            b.running_var.uniform_(0.5, 2.0)
    m.net.train()                      # the state a freshly constructed network is in
    return m


@pytest.mark.parametrize('tile', [True, False])
def test_eval_does_not_change_batchnorm_statistics(model, tile):
    img = np.random.default_rng(0).random((300, 300)).astype(np.float32)
    before = _bn_state(model.net)
    model.eval([img], tile=tile, compute_masks=False, normalize=False, channels=None)
    assert not model.net.training, 'inference left the network in training mode'
    assert torch.equal(before, _bn_state(model.net)), 'inference changed the batch-norm running statistics'


def test_model_loaded_from_file_starts_in_evaluation_mode(model, tmp_path):
    # the constructor half of the fix: weights loaded from disk are for inference, so a direct call of
    # ``model.net`` (as the tiled path made) cannot run batch norm in training mode on a loaded model
    path = tmp_path / 'custom_model'
    model.net.save_model(str(path))
    loaded = OmniModel(gpu=False, pretrained_model=str(path), nclasses=2, nchan=1, dim=2, diam_mean=0)
    assert not loaded.net.training, 'a model loaded from a file started in training mode'
    assert torch.equal(_bn_state(model.net), _bn_state(loaded.net))


def test_tiled_and_untiled_calls_do_not_depend_on_order(model):
    img = np.random.default_rng(1).random((300, 300)).astype(np.float32)
    kw = dict(compute_masks=False, normalize=False, channels=None)
    first = model.eval([img], tile=True, **kw)
    model.eval([img], tile=False, **kw)
    again = model.eval([img], tile=True, **kw)
    a = np.asarray(first.flows[0].dist if hasattr(first, 'flows') else first[1][0][2])
    b = np.asarray(again.flows[0].dist if hasattr(again, 'flows') else again[1][0][2])
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-5)
