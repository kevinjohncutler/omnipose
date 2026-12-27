"""omnipose.logger: the look of the messages comes from ``ocdkit.logging``."""

from ocdkit.logging import (
    get_logger, progress, set_color, set_colors, silence, TqdmToLogger,
)

# Backwards compat alias
set_logger_color = set_color
setup_logger = get_logger

# Silence noisy third-party loggers on import.
silence("xmlschema", "bfio", "OpenGL", "qdarktheme", "mip")

set_colors({
    "omnipose.core": "#5c9edc",
    "omnipose.models": "#3fb37f",
    "omnipose.cli": "#a3a03a",
    "omnipose.io": "#d98a3d",
    "omnipose.gpu": "#d9669b",
    "omnipose.networks": "#d9669b",
    "omnipose.gui": "#b07ce8",
})
