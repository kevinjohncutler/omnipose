"""Problems reported on GitHub, one or more tests per report (issue numbers in the test names)."""
import json

import numpy as np
import pytest
import torch
from skimage.draw import ellipse

from omnipose import io, models
from omnipose.cli import runner
from omnipose.models import helpers


def _cells(seed=0, shape=(96, 96), n=9):
    """(image, labels): bright ellipses with one label each."""
    rng = np.random.default_rng(seed)
    lbl = np.zeros(shape, np.int32)
    for _ in range(300):
        rr, cc = ellipse(*(rng.integers(8, s - 8) for s in shape), 6, 9, shape=shape, rotation=rng.uniform(0, np.pi))
        if lbl.max() < n and not lbl[rr, cc].any():
            lbl[rr, cc] = lbl.max() + 1
    img = np.where(lbl > 0, 180, 50) + rng.normal(0, 5, shape)
    return img.clip(0, 255).astype(np.uint8), lbl


def _model(**kw):
    return models.OmniModel(gpu=False, **kw)


def _train(model, images, labels, **kw):
    kw = {**dict(channels=None, channel_axis=None, n_epochs=2, batch_size=2, tyx=(64, 64), SGD=False, learning_rate=0.01,
                 min_train_masks=1, num_workers=0, save_path=None, compile=False), **kw}
    return model.train(images, labels, **kw)


# ---- a saved model knows its own network (#135, #118, #73, #121)

@pytest.mark.parametrize("kw", [dict(), dict(nchan=2, nclasses=3), dict(nchan=3, nclasses=2, nsample=2),
                                dict(dim=3, arch="unet", nsample=2), dict(dim=3, nclasses=3, nsample=2), dict(arch="eq-unet")])
def test_saved_model_needs_no_settings_135_73(tmp_path, kw):
    m = _model(**kw)
    path = tmp_path / "my model"
    m.net.save_model(str(path))
    for given in (str(path), path):
        got = _model(pretrained_model=given)
        assert (got.nchan, got.nclasses, got.dim, got.arch, got.nbase) == (m.nchan, m.nclasses, m.dim, m.arch, m.nbase)
        for a, b in zip(got.net.state_dict().values(), m.net.state_dict().values()):
            assert torch.equal(a, b)


def test_wrong_settings_are_ignored_with_a_warning_73(tmp_path, caplog):
    path = str(tmp_path / "model")
    _model(nchan=2, nclasses=3).net.save_model(path)
    with caplog.at_level("WARNING"):
        m = _model(pretrained_model=path, nchan=1, nclasses=2, dim=2)
    assert (m.nchan, m.nclasses) == (2, 4)
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "nchan=1 (the model has 2)" in text and "nclasses=2 (the model has 3)" in text and "dim" not in text


def test_weights_that_do_not_fit_raise_on_the_cpu(tmp_path):
    path = str(tmp_path / "model")
    _model(nchan=2).net.save_model(path)
    with pytest.raises(RuntimeError, match="size mismatch"):
        _model(nchan=1).net.load_model(path, cpu=True)


def test_unknown_model_raises_instead_of_loading_cyto(tmp_path):
    with pytest.raises(ValueError, match="no model named 'bact_phase'.*bact_phase_omni"):
        _model(model_type="bact_phase")
    with pytest.raises(FileNotFoundError, match="no model file at"):
        _model(pretrained_model=str(tmp_path / "missing"))


def test_channels_with_a_one_channel_model_118():
    img, _ = _cells()
    m = _model(nclasses=3)
    a = m.eval([img], channels=[0, 0], compute_masks=False, show_progress=False).flows[0].dP
    b = m.eval([img], compute_masks=False, show_progress=False).flows[0].dP
    assert np.allclose(a, b, atol=1e-5)


# ---- evaluation

@pytest.mark.parametrize("n", [1, 2, 4])
def test_clustering_with_fewer_than_five_pixels_115(n):
    from omnipose.core import compute_masks
    dist = np.full((32, 32), -5.0, np.float32)
    dist[10, 10:10 + n] = 2
    masks = compute_masks(np.zeros((2, 32, 32), np.float32), dist, bd=None, cluster=True, omni=True, dim=2, nclasses=3,
                          min_size=1, flow_threshold=0)[0]
    assert masks.shape == (32, 32)


@pytest.mark.parametrize("extra", [0, 1])
@pytest.mark.parametrize("nchan", [1, 2])
def test_color_image_is_one_image(nchan, extra):
    img, _ = _cells(shape=(80, 96))
    color = np.repeat(img[..., None], 3 + extra, -1)
    color[..., 3:] = 255        # alpha
    m = _model(nchan=nchan)
    out = m.eval(color, compute_masks=False, show_progress=False)
    gray = m.eval(img, compute_masks=False, show_progress=False)
    assert len(out.flows) == 1
    assert np.allclose(out.flows[0].dP, gray.flows[0].dP, atol=1e-4)


# ---- training

def test_two_channel_model_on_grayscale_images_64_119():
    data = [_cells(k) for k in range(3)]
    m = _model(nchan=2, nclasses=3)
    _train(m, [d[0] for d in data], [d[1] for d in data], n_epochs=3)
    assert np.isfinite(m.loss_history["epoch_loss"]).all()
    assert all(torch.isfinite(p).all() for p in m.net.parameters())


def test_too_many_channels_says_what_to_do():
    img, lbl = _cells()
    with pytest.raises(ValueError, match="has 3 channels.*Set nchan=3"):
        _train(_model(), [np.stack([img] * 3)] * 2, [lbl] * 2, channel_axis=0)


def test_images_without_cells_58(caplog):
    data = [_cells(k) for k in range(2)]
    images, labels = [d[0] for d in data] + [data[0][0]], [d[1] for d in data] + [np.zeros((96, 96), np.int32)]
    with caplog.at_level("WARNING"):
        _train(_model(), list(images), list(labels))
    assert any("leaving out 1 training images" in r.getMessage() for r in caplog.records)
    caplog.clear()
    m = _model()
    with caplog.at_level("WARNING"):
        _train(m, list(images), list(labels), allow_blank_masks=True, n_epochs=3)
    assert not any("leaving out" in r.getMessage() for r in caplog.records)
    assert np.isfinite(m.loss_history["epoch_loss"]).all()
    with pytest.raises(ValueError, match="none of the 2 training images"):
        _train(_model(), images[:2], [np.zeros((96, 96), np.int32)] * 2)


def test_foreground_masks_are_reported_58(caplog):
    data = [_cells(k) for k in range(2)]
    with caplog.at_level("WARNING"):
        _train(_model(), [d[0] for d in data], [(d[1] > 0).astype(np.int32) for d in data], n_epochs=1)
    assert any("one object in several pieces" in r.getMessage() for r in caplog.records)


def test_test_loss_is_logged_and_does_not_change_training_16_86():
    data, held = [_cells(k) for k in range(3)], [_cells(k) for k in (7, 8)]
    weights = []
    for with_test in (True, False):
        torch.manual_seed(0)
        m = _model()
        kw = dict(test_data=[d[0] for d in held], test_labels=[d[1] for d in held], test_every=2) if with_test else {}
        _train(m, [d[0] for d in data], [d[1] for d in data], n_epochs=4, **kw)
        weights.append([v.clone() for v in m.net.state_dict().values()])
        assert m.loss_history["test_epoch"] == ([0, 2, 3] if with_test else [])
        assert len(m.loss_history["test_loss"]) == len(m.loss_history["test_epoch"])
        assert np.isfinite(m.loss_history["test_loss"]).all()
    assert all(torch.equal(a, b) for a, b in zip(*weights))


# ---- command line

@pytest.fixture
def folder(tmp_path):
    for name, seeds in (("train", (0, 1)), ("test", (2,))):
        (tmp_path / name).mkdir()
        for k in seeds:
            img, lbl = _cells(k)
            io.imwrite(str(tmp_path / name / f"im{k}.tif"), img)
            io.imwrite(str(tmp_path / name / f"im{k}_masks.tif"), lbl.astype(np.uint16))
    return tmp_path


def test_cli_train_with_test_dir_and_model_name_16_86_122(folder):
    runner.main(["--train", "--dir", str(folder / "train"), "--test_dir", str(folder / "test"), "--n_epochs", "2",
                 "--batch_size", "2", "--tyx", "64,64", "--RAdam", "--no-compile", "--model_name_out", "cellpose_mine"])
    assert (folder / "train" / "models" / "cellpose_mine").is_file()
    history = json.loads((folder / "train" / "cellpose_mine_loss_history.json").read_text())
    assert history["test_epoch"] == [0, 1] and np.isfinite(history["test_loss"]).all()
    assert "test_loss=" in (folder / "train" / "models" / "cellpose_mine_train.log").read_text()


def test_add_model_122(folder, tmp_path, monkeypatch):
    from ocdkit.viewer import model_registry
    monkeypatch.setattr(model_registry, "_BASE_DIR", tmp_path / "registry")
    monkeypatch.setattr(helpers, "MODEL_DIR", tmp_path / "models")
    trained = tmp_path / "trained"
    _model(nchan=2, nclasses=3).net.save_model(str(trained))
    runner.main(["--add_model", str(trained)])
    trained.unlink()
    assert (tmp_path / "models" / "trained").is_file() and "trained" in models.user_models()
    for kw in (dict(model_type="trained"), dict(pretrained_model="trained")):
        assert _model(**kw).nchan == 2
    from omnipose.gui.ocdkit_plugin import _list_models
    assert "trained" in _list_models()
    with pytest.raises(ValueError, match="built-in"):
        models.add_model(tmp_path / "models" / "trained", name="bact_phase_omni")
    (tmp_path / "text").write_text("not a model")
    with pytest.raises(ValueError, match="not a saved Omnipose model"):
        models.add_model(tmp_path / "text")


def test_viewer_only_lists_models_that_exist():
    from omnipose.gui.ocdkit_plugin import _BUILTIN_MODELS
    assert set(_BUILTIN_MODELS) <= set(models.MODEL_NAMES)


def test_cli_stack_color_and_blank_images_61_75(tmp_path):
    model = tmp_path / "model"
    _model().net.save_model(str(model))
    d = tmp_path / "imgs"
    d.mkdir()
    img, _ = _cells()
    io.imwrite(str(d / "stack.tif"), np.stack([img] * 3))
    io.imwrite(str(d / "color.png"), np.repeat(img[..., None], 3, -1))
    io.imwrite(str(d / "blank.tif"), np.full((96, 96), 100, np.uint8))
    runner.main(["--dir", str(d), "--pretrained_model", str(model), "--mask_threshold", "1000", "--save_tif"])
    for name, shape in (("stack", (3, 96, 96)), ("color", (96, 96)), ("blank", (96, 96))):
        assert io.imread(str(d / f"{name}_cp_masks.tif")).shape == shape
        assert np.load(d / f"{name}_seg.npy", allow_pickle=True).item()["masks"].shape == shape
    runner.main(["--dir", str(d), "--img_filter", "color", "--pretrained_model", str(model), "--mask_threshold", "1000",
                 "--save_png", "--no_npy"])
    assert (d / "color_cp_output.png").is_file()


def test_cli_asks_for_a_model(tmp_path):
    """Without a model, the command line ran an untrained network and saved its output as masks."""
    img, _ = _cells()
    io.imwrite(str(tmp_path / "a.tif"), img)
    for extra in ([], ["--pretrained_model", "None"]):
        with pytest.raises(SystemExit, match="--pretrained_model"):
            runner.main(["--dir", str(tmp_path), "--save_tif", *extra])
    assert [f.name for f in tmp_path.iterdir()] == ["a.tif"]


def test_model_download_waits_for_a_busy_server(tmp_path, monkeypatch):
    """GitHub sometimes answers 429 (too many requests); a missing file must still fail at once."""
    from urllib.error import HTTPError
    from omnipose.models import helpers
    answers, waits = [429, 503, 502, None], []

    def download(url, path, progress=True):
        code = answers.pop(0)
        if code:
            raise HTTPError(url, code, "busy", {429: {"Retry-After": "7"}, 503: {"Retry-After": "0"}}.get(code, {}), None)
        open(path, "w").close()

    monkeypatch.setattr(helpers.io, "download_url_to_file", download)
    monkeypatch.setattr(helpers.time, "sleep", waits.append)
    helpers._download("https://example.org/m", str(tmp_path / "m"))
    assert (tmp_path / "m").is_file() and waits == [7, 10, 30]
    for codes, n in (([404], 0), ([429] * 5, 4)):
        answers[:], waits[:] = codes, []
        with pytest.raises(HTTPError):
            helpers._download("https://example.org/m", str(tmp_path / "x"))
        assert len(waits) == n and not answers


def test_cli_saves_figures_without_a_window_toolkit(tmp_path):
    """--save_png failed on a computer where Tk was broken, because matplotlib prepared a window for the saved figure."""
    import matplotlib
    import matplotlib.pyplot as plt
    model = tmp_path / "model"
    _model().net.save_model(str(model))
    (tmp_path / "imgs").mkdir()
    io.imwrite(str(tmp_path / "imgs" / "a.tif"), _cells()[0])
    before = matplotlib.get_backend()
    plt.switch_backend("svg")  # stands for any other choice
    try:
        runner.main(["--dir", str(tmp_path / "imgs"), "--pretrained_model", str(model), "--mask_threshold", "1000",
                     "--save_png", "--no_npy"])
        assert matplotlib.get_backend().lower() == "agg"
        assert (tmp_path / "imgs" / "a_cp_output.png").is_file()
    finally:
        plt.switch_backend(before)


def test_training_on_color_images_says_how(tmp_path):
    """Color images need their channel axis; the error names it, and the settings it suggests work."""
    img, lbl = _cells()
    io.imwrite(str(tmp_path / "a.png"), np.repeat(img[..., None], 3, -1))
    io.imwrite(str(tmp_path / "a_masks.tif"), lbl.astype(np.uint16))
    cmd = ["--train", "--dir", str(tmp_path), "--mask_filter", "_masks", "--pretrained_model", "None", "--n_epochs", "1",
           "--batch_size", "1", "--tyx", "64,64", "--min_train_masks", "1", "--model_name_out", "m", "--no-compile"]
    with pytest.raises(ValueError, match="--nchan 3 --channel_axis -1"):
        runner.main(cmd)
    runner.main(cmd + ["--nchan", "3", "--channel_axis", "-1"])
    assert (tmp_path / "models" / "m").is_file()


def test_imagej_files_and_their_byte_order_16(tmp_path):
    """ImageJ, Fiji, and QuPath write big-endian TIFF files, and tifffile returns their labels with an explicit byte order."""
    import tifffile
    from omnipose import core
    img, lbl = _cells()
    for sub in ("train", "test"):
        (tmp_path / sub).mkdir()
        tifffile.imwrite(tmp_path / sub / "A.tif", img.astype(np.float32), byteorder=">", imagej=True)
        tifffile.imwrite(tmp_path / sub / "A_masks.tif", lbl.astype(np.uint16), byteorder=">", imagej=True)
    runner.main(["--train", "--dir", str(tmp_path / "train"), "--test_dir", str(tmp_path / "test"), "--pretrained_model", "None",
                 "--n_epochs", "1", "--batch_size", "1", "--tyx", "64,64", "--model_name_out", "m", "--no-compile"])
    history = json.loads((tmp_path / "train" / "m_loss_history.json").read_text())
    assert np.isfinite(history["test_loss"]).all()
    explicit = tifffile.imread(tmp_path / "train" / "A_masks.tif")
    for labels in (explicit, lbl.astype(">u2")):
        assert np.array_equal(core.labels_to_flows([labels])[0][0] > 0, lbl > 0)
        _train(_model(), [img], [labels], n_epochs=1)


def test_3d_masks_are_saved_without_the_tif_option_82(tmp_path):
    """A 3D run with --save_png ended in an error after all the work, on Windows with a file name of ":"."""
    import tifffile
    from omnipose import io
    masks = np.zeros((4, 32, 32), np.int32)
    masks[1:3, 5:15, 5:15] = 1
    folder = tmp_path / "with a space"
    folder.mkdir()
    io.save_masks([masks.astype(np.float32)], [masks], [[None] * 4], [str(folder / "a.tif")], png=True)
    assert [p.name for p in folder.iterdir()] == ["a_cp_masks.tif"]
    assert np.array_equal(tifffile.imread(folder / "a_cp_masks.tif"), masks)


@pytest.mark.parametrize("shape", [(40, 50), (1, 40, 50), (40, 50, 3)])
def test_3d_model_on_a_2d_image_says_so_116(shape):
    """plant_omni is a 3D model. On a 2D picture it returned an empty result without a word."""
    model = _model(dim=3)
    with pytest.raises(ValueError, match="3D model"):
        model.eval([np.random.default_rng(0).random(shape, np.float32)])
    masks, _ = model.eval([np.random.default_rng(0).random((16, 40, 50), np.float32)])
    assert masks[0].shape == (16, 40, 50)


def test_training_log_has_the_details_and_the_terminal_does_not(tmp_path):
    import logging

    from omnipose.models.train import _TrainLog
    shown = []
    log = logging.getLogger("omnipose.test_training_log")
    log.setLevel(logging.INFO)
    log.propagate = False
    keep = logging.Handler()
    keep.emit = lambda record: shown.append(record.getMessage())
    log.addHandler(keep)
    run_log = _TrainLog(tmp_path / "train.log", {}, [log, log])
    log.debug("a detail")
    log.info("a message")
    run_log.close("finished")
    log.debug("later")
    text = (tmp_path / "train.log").read_text()
    assert shown == ["a message"] and log.level == logging.INFO and not log.filters
    assert text.count("a detail") == text.count("a message") == 1 and "later" not in text
