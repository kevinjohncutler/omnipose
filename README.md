<img src="https://github.com/kevinjohncutler/omnipose/blob/main/logo.png?raw=true" width="200" alt="Omnipose">

# Omnipose

[![PyPI version](https://badge.fury.io/py/omnipose.svg)](https://pypi.org/project/omnipose/)
[![Downloads](https://static.pepy.tech/personalized-badge/omnipose?period=total&units=international_system&left_color=grey&right_color=green&left_text=Downloads)](https://pepy.tech/project/omnipose)

Omnipose segments cells of any shape in 2D and 3D images. It builds on
[Cellpose](https://github.com/MouseLand/cellpose) in the ways described in our
[paper](https://www.nature.com/articles/s41592-022-01639-4), and comes with trained models for bacteria in phase contrast
and fluorescence, *C. elegans*, and more.

**[Documentation](https://omnipose.readthedocs.io)**

## Install

```bash
pip install omnipose            # Python and command line
pip install "omnipose[gui]"     # with the viewer
pip install "omnipose[fast]"    # with faster training kernels for NVIDIA and Apple GPUs
```

Omnipose needs Python 3.11 or later, and 3.12 is recommended. Apple GPUs work without further steps. On Windows with an
NVIDIA GPU, first install PyTorch with the command from [pytorch.org](https://pytorch.org/get-started/locally/).

## Use

In the viewer, to segment images and correct masks by hand:

```bash
omnipose
```

On the command line, for a folder of images:

```bash
omnipose --dir <folder> --pretrained_model bact_phase_omni --use_gpu --save_tif --no_npy
```

In Python:

```python
from omnipose import models

model = models.OmniModel(gpu=True, model_type="bact_phase_omni")
masks, flows = model.eval(images)   # images: a list of arrays
```

To train on your own images, with label images named `<image>_masks.tif` next to them:

```bash
omnipose --train --use_gpu --dir <folder> --mask_filter _masks --pretrained_model None --n_epochs 500 --learning_rate 0.1
```

The documentation has more on [models](https://omnipose.readthedocs.io/models.html),
[settings](https://omnipose.readthedocs.io/settings.html), and
[training](https://omnipose.readthedocs.io/training.html), including 3D.

## License

Omnipose is free for noncommercial use. See
[LICENSE](https://github.com/kevinjohncutler/omnipose/blob/main/LICENSE) for the terms and the contact for commercial use.
