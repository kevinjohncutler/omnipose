"""The command line and io.save_masks write the files the documentation names, one image at a time."""
import numpy as np
import pytest

from omnipose import io, models
from omnipose.cli import runner


def _image(seed=0, shape=(96, 96)):
    return (np.random.default_rng(seed).random(shape) * 60000).astype(np.uint16)


@pytest.fixture
def model_file(tmp_path):
    net = models.OmniModel(pretrained_model=None, nclasses=2, nchan=2, gpu=False)
    path = tmp_path / "untrained"
    net.net.save_model(str(path))
    return path


def test_cli_writes_every_output(tmp_path, model_file):
    d = tmp_path / "imgs"
    d.mkdir()
    for k in range(2):
        io.imwrite(str(d / f"im{k}.tif"), _image(k))
    runner.main(["--dir", str(d), "--pretrained_model", str(model_file), "--nchan", "2", "--mask_threshold", "-1000",
                 "--flow_threshold", "0", "--save_png", "--save_tif", "--save_flows", "--save_ncolor", "--in_folders",
                 "--testing"])
    for k in range(2):
        assert (d / f"im{k}_seg.npy").exists()
        seg = np.load(d / f"im{k}_seg.npy", allow_pickle=True).item()
        assert seg["masks"].shape == (96, 96)
        for ext in ("png", "tif"):
            assert io.imread(str(d / "masks" / f"im{k}_cp_masks.{ext}")).shape == (96, 96)
        for f in (f"flows/im{k}_flows.tif", f"flows/im{k}_dP.tif", f"ncolor_masks/im{k}_cp_ncolor_masks.png"):
            assert (d / f).exists(), f


def test_save_masks_png_keeps_labels(tmp_path):
    masks = np.zeros((40, 40), np.int32)
    masks[5:15, 5:15], masks[20:35, 20:35] = 1, 300
    flow = [np.zeros((40, 40, 3), np.uint8), np.zeros((2, 40, 40), np.float32)]
    io.save_masks(_image(shape=(40, 40)), masks, flow, str(tmp_path / "a.tif"), png=True)
    out = io.imread(str(tmp_path / "a_cp_masks.png"))
    assert out.dtype == np.uint16 and len(np.unique(out)) == 3 and np.array_equal(out > 0, masks > 0)


def test_train_without_links():
    lbl = np.zeros((64, 64), np.int32)
    lbl[10:30, 10:30], lbl[35:55, 35:55] = 1, 2
    net = models.OmniModel(pretrained_model=None, nclasses=2, nchan=1, gpu=False)
    net.train([_image(k, (64, 64)) for k in range(2)], [lbl, lbl.copy()], channels=None, n_epochs=1, batch_size=2,
              min_train_masks=1, tyx=(32, 32), save_path=None)
