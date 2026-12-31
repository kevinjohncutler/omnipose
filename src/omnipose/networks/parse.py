"""Parse pretrained-model filenames for residual / style / concatenation flags."""

import os
import re


def parse_model_string(pretrained_model):
    """``(residual_on, style_on, concatenation)`` from an automatic model file name
    (``..._residual_on_style_on_concatenation_off_...``). Any other name means the usual network."""
    path = pretrained_model[0] if isinstance(pretrained_model, list) else pretrained_model
    m = re.search(r'residual_(on|off)_style_(on|off)_concatenation_(on|off)', os.path.basename(path))
    return tuple(v == 'on' for v in m.groups()) if m else (True, True, False)
