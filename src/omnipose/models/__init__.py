"""The model class (:class:`OmniModel`), its eval and train methods, and the model registry."""

from .imports import *
from .helpers import resolve_pretrained_model, add_model, user_models



def _model_props(
    omni=True,
    nclasses=None,
    logits=False,
    nsample=None,
    diam_mean=30.0,
    nchan=None,
    allow_blank_masks=False,
    channel_axis=None,
):
    return locals()

class OmniModel:
    """Omnipose model: builds the network, loads the weights, and carries the eval and train methods.

    Built-in models are stored in ``~/.cellpose/models``; set the
    ``CELLPOSE_LOCAL_MODELS_PATH`` environment variable before importing
    ``omnipose.models`` to use a different directory.

    ``OmniModel.eval`` and ``OmniModel.train`` are defined in ``omnipose.models.eval`` and
    ``omnipose.models.train`` and attached to the class at import, so their reference entries
    are on those two pages.

    Parameters
    ----------
    gpu : bool, default False
        whether or not to put the model on the GPU, will check if GPU available

    pretrained_model : str or list of str, default False
        path to pretrained model(s); if None or False, no file is loaded

    model_type : str, optional
        name of a built-in model, e.g. ``'bact_phase_affinity'``, or of your own model added with
        :func:`omnipose.models.add_model`; if None, pretrained_model used

    net_avg : bool, default True
        loads the 4 built-in networks and averages them if True, loads one network if False

    use_torch : bool, default True
        part of the file name of built-in models; leave it on

    device : torch.device, optional
        device that holds the model, overrides gpu input

    Other Parameters
    ----------------
    diam_mean : float, default 30.0
        mean 'diameter' used for rescaling; 17. for ``'nuclei'`` models, 30. for all others

    nchan : int, optional
        number of image channels the network takes; 1 for a new model

    nclasses : int, optional
        number of abstract prediction classes (2 = distance + flow, 3 = + boundary); 2 for a new model

    dim : int, optional
        number of spatial dimensions of the network (2 or 3); 2 for a new model

    nsample : int, optional
        number of resolution levels of the network; 4 for a new model

        ``nchan``, ``nclasses``, ``dim``, and ``nsample`` only matter for new models: a saved model is always built the way it
        was trained, which is read from the file. A different value given here is ignored with a warning.

    arch : str, default None
        ``'unet'`` (UnetND) or ``'eq-unet'`` (networks.equivariant.EquivariantUnetND, whose predictions transform
        exactly with the image under the chosen symmetry group). New 3D models default to ``'eq-unet'``, which merges
        far fewer touching cells (docs/notes/training_findings.md); new 2D models default to ``'unet'``, as do 3D models
        with options that only UnetND has (residual_on=False, concatenation, dropout). A saved eq-unet model carries
        its architecture in the file and is rebuilt from it; files without that header load as UnetND.

    group : str, default None
        eq-unet symmetry group: ``'d4'`` (2D default: 90-degree rotations and flips), ``'d4z2'`` (3D default: in-plane
        d4 plus a depth flip, for anisotropic voxels), ``'oh'`` (all 48 cube symmetries, isotropic 3D only), ``'flips'``.

    fixed_axes : tuple of int, default ()
        eq-unet: axes the symmetry group leaves alone (no swaps, no flips), e.g. (0,) for a leading time axis.
        ``'d4'`` and ``'d4z2'`` already act only on the trailing two or three axes.

    eq_backend : str, default 'auto'
        eq-unet convolution backend: ``'torch'`` (PyTorch's 2D/3D ops), ``'ndtorch'`` (ndtorch's N-dimensional ops,
        1 to 4 spatial dims), or ``'auto'``.

    eq_width : str or float, default 'same-channels'
        eq-unet width: ``'same-channels'`` (UnetND's channel counts, about ``|G|`` times fewer parameters), ``'between'``
        (2x the channels), ``'same-params'`` (``sqrt(|G|)`` times the channels), or a channel multiplier.
    """
    
    def __init__(self, gpu=False, pretrained_model=False,
                 model_type=None, net_avg=True, use_torch=True,
                 device=None, **kwargs):

        arch = kwargs.pop('arch', None)
        group = kwargs.pop('group', None)
        eq_width = kwargs.pop('eq_width', 'same-channels')
        fixed_axes = kwargs.pop('fixed_axes', ())
        eq_backend = kwargs.pop('eq_backend', 'auto')
        if isinstance(pretrained_model, np.ndarray):
            pretrained_model = list(pretrained_model)
        elif isinstance(pretrained_model, (str, os.PathLike)):
            pretrained_model = [os.fspath(pretrained_model)]
                
        # initialize according to arguments
        # these are overwritten if a model requires it (bact_omni the most restrictive)
        # split kwargs by signature: OmniModel props vs UnetND args
        model_kwargs, net_kwargs = split_kwargs([_model_props, UnetND.__init__], kwargs)
        self.__dict__.update(model_kwargs)
        # expose UnetND kwargs on the model (excluding init-only params)
        net_props = {k: v for k, v in net_kwargs.items() if k not in {"self", "nbase", "nout"}}
        self.__dict__.update(net_props)
        
        # channel axis might be useful here 
        pretrained_model, pretrained_model_string, net_avg, updates, residual_on, style_on, concatenation = (
            resolve_pretrained_model(
                pretrained_model=pretrained_model,
                model_type=model_type,
                net_avg=net_avg,
                use_torch=use_torch,
                model_names=MODEL_NAMES,
                bd_model_names=BD_MODEL_NAMES,
                c2_model_names=C2_MODEL_NAMES,
                omni=self.omni,
            )
        )
        # The file knows its network: nchan, nclasses, dim, and nsample are read from it.
        asked = {k: v for k, v in kwargs.items() if k in ('nchan', 'nclasses', 'dim', 'nsample') and v is not None}
        saved, header = None, None
        if pretrained_model and os.path.isfile(str(pretrained_model[0])):
            saved, header = read_model_shape(pretrained_model[0])
        shape = {'nchan': 1, 'nclasses': 2, 'dim': 2, 'nsample': 4, **asked, **(updates or {})}
        if saved is not None:
            shape = dict(saved, nclasses=saved['nout'] - (0 if self.logits else saved['dim'] - 1))
            del shape['nout']
            wrong = [f'{k}={v} (the model has {shape[k]})' for k, v in asked.items() if v != shape[k]]
            if wrong:
                models_logger.warning(f'ignoring {", ".join(wrong)}: a saved model keeps the network it was trained with')
        self.__dict__.update(updates or {})
        self.__dict__.update(shape)
        net_kwargs['dim'] = self.dim

        if not updates:
            if pretrained_model:
                pretrained_model_string = pretrained_model[0]
                params = parse_model_string(pretrained_model_string)
                if params is not None:
                    residual_on, style_on, concatenation = params 
        
        # set omni flag to true if the name contains it
        if pretrained_model_string is not None:
            self.omni = 'omni' in os.path.splitext(Path(pretrained_model_string).name)[0] if self.omni is None else self.omni 

        
        if not self.logits:
            # convert abstract prediction classes number to actual count
            # flow field components increase this by dim-1
            self.nclasses = self.nclasses + (self.dim-1)

        net_kwargs.pop("self", None)
        net_kwargs.pop("nbase", None)
        net_kwargs.pop("nout", None)
        net_kwargs.setdefault("sz", 3)

        if residual_on is not None:
            net_kwargs["residual_on"] = residual_on
            net_kwargs["style_on"] = style_on
            net_kwargs["concatenation"] = concatenation

        residual_on = net_kwargs.get("residual_on", True)
        style_on = net_kwargs.get("style_on", True)
        concatenation = net_kwargs.get("concatenation", False)
        self.residual_on = residual_on
        self.style_on = style_on
        self.concatenation = concatenation

        # initialize network (inlined from former OmniModelCore)
        self.unet = True
        self.gpu = gpu
        if device is None:
            self.device, gpu_available = assign_device(self.gpu)
        else:
            self.device = device
            self.gpu = self.device.type != 'cpu'

        self.nbase = [self.nchan] + [32 * (2**i) for i in range(self.nsample)]
        net_kwargs["residual_on"] = residual_on
        net_kwargs["style_on"] = style_on
        net_kwargs["concatenation"] = concatenation
        if header is not None:
            arch, group, eq_width = header['arch'], header['group'], header['eq_width']
            fixed_axes = tuple(header.get('fixed_axes', ()))
            self.nbase = list(header['nbase'])
        if arch is None:
            eq_3d = (self.dim == 3 and not pretrained_model and self.nclasses >= self.dim and residual_on
                     and not concatenation and not net_kwargs.get('dropout', False)
                     and net_kwargs.get('kernel_size', 2) == net_kwargs.get('scale_factor', 2))
            arch = 'eq-unet' if eq_3d else 'unet'
        self.arch = arch
        if self.arch == 'eq-unet':
            self.net = EquivariantUnetND(self.nbase, self.nclasses, group=group, eq_width=eq_width,
                                         fixed_axes=fixed_axes, backend=eq_backend, **net_kwargs).to(self.device)
            self.group, self.eq_width = self.net.group, self.net.eq_width
            models_logger.debug(f'equivariant u-net: group {self.group} ({self.net.gb.G} orientations), '
                               f'features {self.net.features}, nclasses {self.nclasses}, dim {self.dim}')
        elif self.arch == 'unet':
            self.group = self.eq_width = None
            self.net = UnetND(self.nbase, self.nclasses, **net_kwargs).to(self.device)
            models_logger.debug(f'u-net: features {self.nbase}, nclasses {self.nclasses}, dim {self.dim}')
        else:
            raise ValueError(f"arch must be 'unet' or 'eq-unet', got {self.arch!r}")


        self.unet = False
        self.pretrained_model = pretrained_model

        if self.pretrained_model and len(self.pretrained_model)==1:
            self.net.load_model(self.pretrained_model[0], cpu=(not self.gpu))
            # Loaded weights are for inference until train() says otherwise
            # (train() calls self.net.train() itself).
            self.net.eval()


        ostr = ['off', 'on']
        omnistr = ['','_omni'] #toggle by containing omni phrase
        self.net_type = 'cellpose_residual_{}_style_{}_concatenation_{}{}_abstract_nclasses_{}_nchan_{}_dim_{}'.format(ostr[residual_on],
                                                                                   ostr[style_on],
                                                                                   ostr[concatenation],
                                                                                   omnistr[self.omni],
                                                                                   self.nclasses-(self.dim-1), # "abstract"
                                                                                   self.nchan,
                                                                                   self.dim)
        if self.arch == 'eq-unet':
            self.net_type += f'_eq-{self.group}'

        # Store GPU count for use in _train_net (DataParallel is applied there,
        # only when calibration shows it's faster than single-GPU at the given batch/image size).
        self.n_gpu = torch.cuda.device_count() if (self.gpu and torch.cuda.is_available()) else 1
        if self.n_gpu > 1:
            models_logger.debug(
                f'{self.n_gpu} GPUs. DataParallel will be auto-calibrated at training time '
                'unless train() gets gpus= (gpus=N trains with DistributedDataParallel) or cuda_graph.'
            )
            
            
    # eval contains most of the tricky code handling all the cases for nclasses 
    # to get eval to efficiently run on an entire image set, we could pass a torch dataset
    # this dataset could either parse out images loaded from memory or from storage 

from ..pkg import load_submodules

package_dir = os.path.dirname(__file__)
package_name = __package__
load_submodules(OmniModel, package_dir, package_name, exclude_modules={"imports", "logging", "helpers"})
