"""The code is in ocdkit.segmentation.masks; this name is the same module."""
import sys

from ocdkit.segmentation import masks as _module

sys.modules[__name__] = _module
