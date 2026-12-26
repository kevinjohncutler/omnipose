"""Shared helpers: stitching, mask cleanup, and neighbor indexing (Layer 0).

``Result`` (the named return container) and the array helpers are re-exported from ocdkit and are not listed
in this reference.
"""

from ocdkit import segmentation

from ..pkg import enable_submodules

enable_submodules(__name__)
_own, _here = __getattr__, frozenset(__all__)


def __getattr__(name):
    """Names shared with other packages come from ocdkit.segmentation, the rest from the modules here."""
    if name in _here or name.startswith("__"):
        return _own(name)
    try:
        return getattr(segmentation, name)
    except AttributeError:
        return _own(name)
