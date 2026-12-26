"""Model file lookup: built-in model names, downloads, and paths."""
import os
import pathlib
import shutil
import time
from urllib.error import HTTPError

from .logging import models_logger
from .. import io

_MODEL_URL = 'https://raw.githubusercontent.com/kevinjohncutler/omnipose-models/main'
_MODEL_DIR_ENV = os.environ.get("CELLPOSE_LOCAL_MODELS_PATH")
_MODEL_DIR_DEFAULT = pathlib.Path.home().joinpath('.cellpose', 'models')
MODEL_DIR = pathlib.Path(_MODEL_DIR_ENV) if _MODEL_DIR_ENV else _MODEL_DIR_DEFAULT


def model_path(model_type, model_index, use_torch):
    torch_str = 'torch' if use_torch else ''
    basename = '%s%s_%d' % (model_type, torch_str, model_index)
    return cache_model_path(basename)



def _download(url, path, waits=(2, 10, 30, 60)):
    """Download a model, and try again after a wait when the server is busy or limits requests."""
    for wait in (*waits, None):
        try:
            return io.download_url_to_file(url, path, progress=True)
        except HTTPError as e:
            if wait is None or e.code not in (429, 500, 502, 503, 504):
                raise
            after = (e.headers or {}).get("Retry-After") or ""
            # never sooner than our own wait: an overloaded server can answer "Retry-After: 0"
            wait = max(wait, min(int(after), 60)) if after.isdigit() else wait
            models_logger.warning("The model server answered %s (%s). Trying again in %d s", e.code, e.reason, wait)
            time.sleep(wait)


def cache_model_path(basename):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    url = f'{_MODEL_URL}/{basename}'
    cached_file = os.fspath(MODEL_DIR.joinpath(basename))
    if not os.path.exists(cached_file):
        models_logger.info('Downloading: "{}" to {}\n'.format(url, cached_file))
        print(url, cached_file)
        _download(url, cached_file)
    return cached_file


def user_models():
    """Models added with :func:`add_model` (or in the viewer): a dict of name to file path."""
    try:
        from ocdkit.viewer.model_registry import list_models
        return {m['name']: m['path'] for m in list_models(plugin='omnipose') if m['exists']}
    except Exception:  # noqa: BLE001 - the list is a convenience; loading by path always works
        return {}


def add_model(filename, name=None):
    """Make your own model available by name, like the built-in ones.

    Copies the file to the model folder and adds the name to the viewer's model list, so that
    ``OmniModel(model_type=name)``, ``--pretrained_model name``, and the viewer can all load it.

    Parameters
    ----------
    filename : str or path
        saved model file
    name : str, optional
        name to use; the file name if None

    Returns
    -------
    path : str
        the copy in the model folder
    """
    from ocdkit.viewer.model_registry import add_model as register
    from ..networks.equivariant import read_model_shape
    from .registry import MODEL_NAMES
    filename = pathlib.Path(filename).expanduser()
    name = name or filename.name
    if not filename.is_file():
        raise FileNotFoundError(f'no model file at {filename}')
    if name in MODEL_NAMES or name != pathlib.Path(name).name:
        raise ValueError(f'{name!r} cannot be used as a model name: it is a built-in model or contains a folder')
    if read_model_shape(filename)[0] is None:
        raise ValueError(f'{filename} is not a saved Omnipose model')
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    path = MODEL_DIR / name
    if not (path.exists() and path.samefile(filename)):
        if path.exists() and user_models().get(name) != os.fspath(path):
            raise FileExistsError(f'{path} exists and was not added by add_model; choose another name')
        shutil.copyfile(filename, path)
    register(name, os.fspath(path), plugin='omnipose')
    return os.fspath(path)


def _unknown_model(what, names):
    return (f'{what}. Built-in models: {", ".join(names)}.'
            + (f' Your models: {", ".join(user_models())}.' if user_models() else ''))


def resolve_model_init_config(
    pretrained_model,
    model_type,
    net_avg,
    model_names,
    bd_model_names,
    c2_model_names,
    omni,
    pretrained_model_exists=None,
):
    """Resolve model defaults without touching the filesystem.

    Returns
    -------
    dict
        Keys: ``model_name``, ``net_avg``, ``updates``,
        ``residual_on``/``style_on``/``concatenation``,
        ``model_indices``, ``warn_bad_path``.
    """
    model_name = None
    updates = {}
    residual_on = style_on = concatenation = None
    warn_bad_path = False

    if pretrained_model_exists is None and pretrained_model:
        # leave as None to avoid filesystem checks in pure config usage
        pretrained_model_exists = None

    # A wrong path or a misspelled name used to load the Cellpose model "cyto" with only a line in the log.
    if model_type is not None and model_type not in model_names:
        raise ValueError(_unknown_model(f'there is no model named {model_type!r}', model_names))
    if model_type is None and pretrained_model and pretrained_model_exists is False:
        raise FileNotFoundError(_unknown_model(f'there is no model file at {pretrained_model[0]!r}', model_names))

    if model_type is not None or (pretrained_model and pretrained_model_exists is False):
        model_name = model_type
        if pretrained_model and pretrained_model_exists is False:
            warn_bad_path = True

        nuclear = "nuclei" in model_name
        bacterial = ("bact" in model_name) or ("worm" in model_name)
        plant = "plant" in model_name

        if nuclear:
            updates["diam_mean"] = 17.0
        elif bacterial or plant:
            net_avg = False

        if model_name in bd_model_names:
            updates["nclasses"] = 3
        else:
            updates["nclasses"] = 2

        if model_name in c2_model_names:
            updates["nchan"] = 2

        if omni:
            net_avg = False

        model_indices = list(range(4)) if net_avg else [0]
        residual_on, style_on, concatenation = True, True, False
    else:
        model_indices = []

    return {
        "model_name": model_name,
        "net_avg": net_avg,
        "updates": updates,
        "residual_on": residual_on,
        "style_on": style_on,
        "concatenation": concatenation,
        "model_indices": model_indices,
        "warn_bad_path": warn_bad_path,
    }


def resolve_pretrained_model(
    pretrained_model,
    model_type,
    net_avg,
    use_torch,
    model_names,
    bd_model_names,
    c2_model_names,
    omni,
):
    """
    Resolve a model name or explicit path into a pretrained model list + model-specific defaults.
    Returns (pretrained_model, pretrained_model_string, net_avg, updates, residual_on, style_on, concatenation).
    """
    pretrained_model_exists = None
    if pretrained_model:
        pretrained_model_exists = os.path.exists(pretrained_model[0])
        if not pretrained_model_exists and model_type is None and len(pretrained_model) == 1:
            model_type = str(pretrained_model[0]) if pretrained_model[0] in model_names else None
            added = user_models().get(str(pretrained_model[0]))
            if added:
                pretrained_model, pretrained_model_exists = [added], True
    if model_type is not None and model_type not in model_names and model_type in (added := user_models()):
        pretrained_model, pretrained_model_exists, model_type = [added[model_type]], True, None

    config = resolve_model_init_config(
        pretrained_model=pretrained_model,
        model_type=model_type,
        net_avg=net_avg,
        model_names=model_names,
        bd_model_names=bd_model_names,
        c2_model_names=c2_model_names,
        omni=omni,
        pretrained_model_exists=pretrained_model_exists,
    )

    if config["warn_bad_path"]:
        models_logger.warning(f"no model file at {pretrained_model[0]}, using {config['model_name']} instead")
    if config["model_name"] is not None:
        models_logger.info(f">>{config['model_name']}<< model set to be used")
        pretrained_model = [
            model_path(config["model_name"], j, use_torch) for j in config["model_indices"]
        ]

    return (
        pretrained_model,
        config["model_name"],
        config["net_avg"],
        config["updates"],
        config["residual_on"],
        config["style_on"],
        config["concatenation"],
    )
