"""OmniModel.train and the training loop."""
import re

from .imports import *
from . import run_metadata
from ocdkit.array.convert import native_byte_order


def _dp_device_ids(device, n_gpu):
    """DataParallel device ids with the model's own device first (DataParallel requires the module on
    device_ids[0], so range(n_gpu) crashed for a model on cuda:1)."""
    home = device.index if device.index is not None else torch.cuda.current_device()
    return [home] + [i for i in range(n_gpu) if i != home]


def _calibrate_data_parallel(net, batch_size, tyx, n_gpu, device, n_calib=5):
    """
    Measure 1-GPU vs DataParallel inference speed at the actual batch/image size.

    Returns (use_dp, t_1gpu_ms, t_dp_ms).  Calibration uses forward-only passes;
    the fwd/bwd speedup ratio is virtually identical so the decision transfers to training.
    """
    nchan = net.nbase[0] if hasattr(net, 'nbase') else 1
    dummy = torch.randn((batch_size, nchan) + tuple(tyx), device=device)

    net.eval()
    with torch.no_grad():
        for _ in range(3):
            net(dummy)
    torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_calib):
            net(dummy)
    torch.cuda.synchronize(device)
    t_1gpu = (time.perf_counter() - t0) / n_calib * 1000

    net_dp = nn.DataParallel(net, device_ids=_dp_device_ids(device, n_gpu))
    with torch.no_grad():
        for _ in range(3):
            net_dp(dummy)
    torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_calib):
            net_dp(dummy)
    torch.cuda.synchronize(device)
    t_dp = (time.perf_counter() - t0) / n_calib * 1000

    del net_dp, dummy
    empty_cache()

    return t_dp < t_1gpu, t_1gpu, t_dp



def train(self, train_data, train_labels, train_links=None,
          test_data=None, test_labels=None, test_links=None,
          channels=None, channel_axis=0, normalize=True,
          save_path=None, save_every=100, save_each=False,
          learning_rate=0.2, n_epochs=500, momentum=0.9, SGD=True,
          weight_decay=0.00001, batch_size=8, num_workers=-1, nimg_per_epoch=None,
          do_rescale=False, min_train_masks=5, netstr=None, tyx=None, timing=False, do_autocast=None,
          affinity_field=False, sym_kernels=False,
          symmetry_weight=0.0, compile=None, graph_aug=None, graph_clean="complete", graph_interp="vote",
          cuda_graph=False, gpu_augment=None, gpus=None, channels_last=None, ndtorch=None, test_every=10,
          allow_blank_masks=None, **kwargs):

    """Train the network on images train_data.

        Method of OmniModel: call it as ``model.train(...)``.

        Parameters
        ----------
        train_data : list of arrays (2D or 3D)
            images for training

        train_labels : list of arrays (2D or 3D)
            labels for train_data, where 0=no masks; 1,2,...=mask labels
            can include flows as additional images

        train_links : list, optional
            One entry per image: a list of label pairs, or None for an image without links.
            These lists of label pairs define which labels are "linked",
            i.e. should be treated as part of the same object. This is how
            Omnipose handles internal/self-contact boundaries during training.

        test_data : list of arrays (2D or 3D), optional
            images for testing. The loss on them is computed every ``test_every`` epochs, without training on them,
            and written to the log and to ``test_loss`` in the loss history.

        test_labels : list of arrays (2D or 3D), optional
            See train_labels.

        test_links : list, optional
            See train_links.

        test_every : int, default 10
            epochs between two evaluations of the test loss (the first and the last epoch always get one)

        allow_blank_masks : bool, optional
            True: also train on crops without cells, and on images without any (background only).
            False: leave out images without cells, and draw a new crop when one has no cells.
            None uses the setting of the model, which is False by default.

        channels : list of int, optional
            channels to use for training

        channel_axis : int, default 0
            axis of the image arrays that holds the channels

        normalize : bool, default True
            normalize data so 0.0=0.01st percentile and 1.0=99.99th percentile of image intensities in each channel

        save_path : str, optional
            where to save trained model, if None it is not saved

        save_every : int, default 100
            save network every ``save_every`` epochs

        save_each : bool, default False
            also keep a copy of every checkpoint under its own name (suffix ``_epoch_N``). Without it each save
            overwrites the same file; the last 9 epochs always get their own copies.

        learning_rate : float, list, or np.ndarray, default 0.2
            learning rate for training, if list, must be same length as n_epochs.
            With SGD a single value is the peak of a schedule (10 warmup epochs, the peak, then halvings at the
            end); with RAdam it is constant.

        n_epochs : int, default 500
            how many times to go through whole training set during training

        momentum : float, default 0.9
            momentum of the SGD optimizer

        weight_decay : float, default 0.00001
            weight decay of the optimizer

        SGD : bool, default True
            use SGD as optimization instead of RAdam

        batch_size : int, default 8
            number of tyx-sized patches to run simultaneously on the GPU
            (can make smaller or bigger depending on GPU memory usage)

        num_workers : int, default -1
            number of dataloader workers; -1 picks a number automatically
            (workers when a GPU is available, none otherwise)

        nimg_per_epoch : int, optional
            minimum number of images to train on per epoch,
            with a small training set (< 8 images) it may help to set to 8

        do_rescale : bool, default False
            Deprecated. Rescale each training image so its mean cell diameter matches diam_mean. Omnipose models are
            trained without it (the augmentation draws scales from scale_range instead).

        min_train_masks : int, default 5
            minimum number of masks an image must have to use in training set

        netstr : str, optional
            name of network, otherwise saved with name as params + training start time

        tyx : tuple of int, optional
            size of image patches used for training, one value per spatial dimension, e.g. (224, 224).
            None means (224, 224) in 2D and (128, 128, 128) in 3D. Values are rounded up to a multiple of 8.

        timing : bool, default False
            print data loading and step times

        affinity_field : bool, default False
            experimental: use the number of affinity links of each pixel as the scalar field instead of the
            distance field

        sym_kernels : bool, default False
            keep every convolution kernel equal to its mirror image (all spatial axes flipped) while training

        symmetry_weight : float, default 0.0
            any value above 0 adds a flip-consistency term to the loss, with extra flipped forward passes each
            step; the size of the value makes no difference

        graph_aug : bool, optional
            augment the affinity graph instead of the labels (core/affinity_warp.py, 2D only). None: on for 2D
            Omnipose models, off otherwise.

        graph_clean : str, default 'complete'
            with graph_aug, what happens to the spurs left in the warped graph: ``'complete'``, ``'blocks'``,
            ``'support'``, ``'none'``, ``'redecide'``, ``'fg'``, or ``'graph'``
            (see affinity_warp.graph_to_flows_batch)

        graph_interp : str, default 'vote'
            with graph_aug, how the graph is resampled: ``'vote'`` or ``'nearest'`` (see affinity_warp.vote_sources)

        cuda_graph : bool, default False
            run each step's forward, loss, and backward as a CUDA graph (NVIDIA GPUs only), captured once
            per input shape after a few ordinary steps, and likewise the flow labels computed from each
            batch's masks. Removes the CPU cost of launching hundreds of small kernels, so it helps
            most where the step is short (2D, mixed precision: 1.54x on an RTX 4090) and little where the GPU is the bottleneck (3D). Works with compile
            (the compiled network is captured too); ignored with multi-GPU DataParallel.

        gpu_augment : bool, optional
            augment each batch on the GPU in the main process, batched (transforms.augment_gpu), right before
            the flow labels, with the training images kept on the GPU. Dataloader workers (if any) then only
            fetch arrays. NVIDIA and Apple GPUs; ignored elsewhere. Same augmentation families and parameter
            distributions as the per-crop path, not the same random stream. None: on for the graph route
            (2D) on a GPU, off otherwise.

        gpus : int or list of int, optional
            CUDA devices: train on several GPUs with DistributedDataParallel, one process per GPU. An int N uses the
            model's device plus the next N-1 GPUs; a list names the devices (the model's device, if listed,
            runs first). The calling process is rank 0 on the model's device: logging, the training log, the
            loss history, checkpoints, ``_epoch_callback``, and the returned model all live there, as in
            single-GPU training. The other ranks are spawned processes that get a copy of the model and the
            prepared data. Each GPU runs batches of ``batch_size`` (disjoint shards of every epoch, see
            data.sampler.CyclingRandomBatchSampler), gradients are averaged across GPUs, and the learning
            rate is not rescaled: training on N GPUs is single-GPU training with batch ``N * batch_size``
            and N times fewer steps per epoch, except that BatchNorm statistics are per GPU (running
            statistics are averaged across GPUs every epoch). Works with cuda_graph (the whole step,
            including the gradient all-reduce and the update, is captured; set the environment variable
            ``OMNIPOSE_DDP_GRAPH=eager_allreduce`` to capture forward and backward only and all-reduce
            eagerly), gpu_augment, compile, and ndtorch-converted networks. Needs NCCL (Linux) for
            cuda_graph; elsewhere the gloo backend is used without graphs. ``gpus=1`` trains on one GPU and
            skips the automatic DataParallel calibration that otherwise runs on multi-GPU machines. Inside an
            already initialized process group (torchrun), each process trains as its rank without spawning.

        compile : bool, optional
            run the network through torch.compile while training (eval stays uncompiled), with every batch full. None: on a
            Mac, on for runs of at least 1000 steps. On NVIDIA, runs that would take over 20 minutes time it against the
            uncompiled step, once per GPU and network, and use the faster one (models/step_tuning.py); shorter runs stay
            uncompiled. Where that timing is off or unavailable, 2D runs of at least 5000 steps on NVIDIA are compiled and
            3D runs are not (``_COMPILE_AFTER``). The first run with a given
            batch and crop size, precision, GPU, and PyTorch version compiles for 10 to 25 s on a Mac and up to about 2 minutes on NVIDIA;
            the result is kept in ``~/.cache/torch/inductor`` and later runs start in seconds.

        ndtorch : bool, optional
            train with ndtorch's convolution, batch-norm, and upsampling kernels (Metal and Triton) in place of
            PyTorch's: the same network, weights, and gradients to rounding. PyTorch's layers are put back after
            training. None: on for NVIDIA and Apple GPUs when the ndtorch package is installed. M5 Max, one step
            of the U-Net: 3D fp32 854 to 262 ms, 3D mixed 933 to 131 ms, 2D mixed 197 to 137 ms.

        do_autocast : bool, optional
            mixed-precision training (float16 autocast with a gradient scaler). None picks it for 3D on
            NVIDIA GPUs with tensor cores and full fp32 otherwise. A step whose loss is not finite in mixed
            precision is repeated in full precision. In 3D it matched exact fp32 quality (simulated volumes, 600 epochs:
            Jaccard index at IoU 0.8 of 0.430 against 0.402) at 2.6x less time per epoch, and with
            channels-last a step is 5.7x faster than stock eager fp32 on an RTX 4090. Pass False for fp32.

        channels_last : bool, optional
            train with the network's activations and filters in channels-last order (NHWC in 2D, NDHWC in
            3D), the order cuDNN's tensor-core convolutions read and write, so no layout transposes run
            around each convolution. None picks the order timed as faster on this
            GPU (models/step_tuning.py), or for short runs the one measured for the precision and dimension
            (``_CHANNELS_LAST_AUTO``: channels-last for 2D and 3D autocast on NVIDIA GPUs, channels-first for fp32,
            where the exact and TF32 kernels are faster channels-first). The network is switched back to
            channels-first when training ends, so evaluation and saved weights are unchanged.

        Returns
        -------
        model_path : str or None
            path of the last saved network file (None when save_path is None); also stored in self.pretrained_model
    """
    
    if "rescale_factor" in kwargs:
        do_rescale = bool(kwargs.pop("rescale_factor"))
    if "rescale" in kwargs:
        do_rescale = bool(kwargs.pop("rescale"))

    if do_rescale:
        models_logger.warning('do_rescale=True: rescaling training images by cell diameter is deprecated and off by default')

    # Shallow-copy caller's lists so normalization and format_labels never mutate them.
    # Elements (numpy arrays) are replaced, not modified in-place, so a list copy suffices.
    # Labels straight from tifffile can carry the byte order of an ImageJ file, which the label formatting refuses.
    train_data = list(train_data)
    train_labels = [native_byte_order(lbl) if isinstance(lbl, np.ndarray) else lbl for lbl in train_labels]
    if test_labels is not None:
        test_labels = [native_byte_order(lbl) if isinstance(lbl, np.ndarray) else lbl for lbl in test_labels]
    if train_links is None:
        train_links = [None] * len(train_data)

    # --- Detect lazy mode: train_data is file paths rather than arrays ---
    lazy = len(train_data) > 0 and isinstance(train_data[0], (str, os.PathLike))
    norm_params = None

    if lazy:
        # Single fast pass: compute per-image per-channel normalization params
        # (reads each file once, discards array, keeps ~2 floats/channel/image).
        models_logger.info(f'>>>> Lazy data loading: computing norm params from {len(train_data)} files...')
        norm_params = data.norm.compute_norm_params(
            train_data,
            channel_axis=channel_axis,
            channels=channels,
            normalize=normalize,
            dim=self.dim,
            omni=self.omni,
        )
        # Count masks from label files without storing the arrays
        from ..io import imread as _imread
        nmasks = np.array([_imread(p).max() for p in train_labels])
        run_test = False
    else:
        # Standard eager path: normalize all arrays in the main process
        train_data, train_labels, test_data, test_labels, run_test = transforms.reshape_train_test(
            train_data, train_labels,
            test_data, test_labels,
            channels, channel_axis,
            normalize,
            self.dim, self.omni)

        models_logger.info('No precomputing flows with Omnipose. Computed during training.')

        # format_labels for any image without a link file (lazy mode does this in workers)
        for i, (labels, links) in enumerate(zip(train_labels, train_links)):
            if links is None:
                train_labels[i] = ncolor.format_labels(labels)

        nmasks = np.array([label.max() for label in train_labels])

    if allow_blank_masks is None:
        allow_blank_masks = self.allow_blank_masks
    if not lazy:
        train_data = _match_channels(train_data, self.nchan, channels)
        _warn_binary_labels(train_labels, train_links, self.dim)
    if not lazy and run_test:
        test_data = _match_channels(test_data, self.nchan, channels)
        test_links = list(test_links) if test_links is not None else []
        if len(test_links) != len(test_data):
            test_links = [None] * len(test_data)
        test_labels = [ncolor.format_labels(lbl) if lnk is None else lbl for lbl, lnk in zip(test_labels, test_links)]
    else:
        test_data = test_labels = None

    if not allow_blank_masks:
        min_train_masks = max(1, min_train_masks)
    too_few = nmasks < min_train_masks
    if allow_blank_masks:
        too_few &= nmasks > 0                # background only, kept on purpose
    nremove = too_few.sum()
    if nremove > 0:
        models_logger.warning(f'leaving out {nremove} training images with fewer than {min_train_masks} masks'
                              + ('' if allow_blank_masks else ' (allow_blank_masks=True, or --allow_blank_masks, keeps '
                                 'images without cells)'))
        ikeep = np.nonzero(~too_few)[0]
        if len(ikeep) == 0:
            raise ValueError(f'none of the {len(nmasks)} training images has {min_train_masks} or more masks; '
                             'check that the label files are the ones you expect')
        train_data = [train_data[i] for i in ikeep]
        train_labels = [train_labels[i] for i in ikeep]
        train_links = [train_links[i] for i in ikeep]
        if norm_params is not None:
            norm_params = [norm_params[i] for i in ikeep]
        
    train_kwargs = split_kwargs_for(self._train_net, locals(), exclude={"self", "kwargs"})
    devices = _resolve_gpus(self, gpus)
    if devices == 'external':
        model_path = _train_external_group(self, train_kwargs)
    elif devices is not None:
        model_path = _train_distributed(self, train_kwargs, devices)
    else:
        model_path = self._train_net(**train_kwargs)
    self.pretrained_model = model_path
    return model_path



def _match_channels(images, nchan, channels):
    """Images ``(C, *spatial)`` with the ``nchan`` channels the network takes. Missing channels are blank, as in eval, so a
    two-channel model can be trained on grayscale images."""
    out = []
    for i, img in enumerate(images):
        c = img.shape[0]
        if c > nchan and channels is None:
            raise ValueError(f'training image {i} has {c} channels (shape {img.shape}, channels first) and the network takes '
                             f'{nchan}. Set nchan={c} for a new model, choose channels, or set channel_axis if this axis '
                             'does not hold the channels.')
        if c < nchan:
            img = np.concatenate((img, np.zeros((nchan - c,) + img.shape[1:], img.dtype)))
        out.append(img[:nchan])
    if any(img.shape[0] < nchan for img in images):
        models_logger.info(f'images with fewer than {nchan} channels: the missing ones are blank')
    return out


def _warn_binary_labels(labels, links, dim):
    """A foreground mask (every cell has the value 1) trains the network to join all cells. Say so."""
    from skimage.measure import label as components
    for i, (lbl, lnk) in enumerate(zip(labels, links)):
        lbl = np.asarray(lbl)
        if lnk is None and lbl.max() == 1 and components(lbl > 0, connectivity=dim).max() > 1:
            models_logger.warning(f'the labels of training image {i} are one object in several pieces. If they are a '
                                  'foreground mask, give every cell its own number first: Omnipose learns to separate cells '
                                  'from labels that do.')
            return


def _train_step(self, x, lbl, symmetry_weight=0):
    """One training step: forward (with the symmetry passes), loss, backward, then the update.

    With ``cuda_graph`` on (``train(..., cuda_graph=True)``, CUDA only), forward, loss, and backward run
    as a CUDA graph captured once per input shape, which removes the CPU cost of launching hundreds of
    small kernels; the update stays eager. See _GraphedStep.

    In mixed precision, a step whose forward pass overflows is repeated in full precision. See _HalfOverflow."""
    if getattr(self, 'channels_last', False):
        x = _to_channels_last(x)
    graphed = getattr(self, '_graphed_steps', None) if getattr(self, 'cuda_graph', False) else None
    step = graphed if graphed is not None else partial(_eager_step, self)
    if not getattr(self, 'autocast', False):
        return step(x, lbl, symmetry_weight)
    buffers = _save_buffers(self)
    try:
        out = step(x, lbl, symmetry_weight)
        self._skipped_in_a_row = 0
        return out
    except _HalfOverflow:
        pass            # repeat outside this block: the exception keeps the failed step's tensors alive
    return _repeat_in_full_precision(self, x, lbl, symmetry_weight, buffers)


class _HalfOverflow(RuntimeError):
    """The loss of a mixed-precision step is not finite.

    Values inside the network grow slowly over a long training, because the batch norm after them removes their scale. In half
    precision they become infinite above 65504, and batch norm turns that into NaN for the whole batch. The weights and the
    batch are fine, and the same step works in full precision. GradScaler cannot help: it only scales the gradients."""


_MAX_SKIPPED_IN_A_ROW = 50       # steps skipped one after the other, because the GPU has no memory to repeat them, before giving up


def _copy_buffers(dst, src):
    for float_ in (True, False):                              # one fast copy per type
        pairs = [(a, b) for a, b in zip(dst, src) if a.is_floating_point() == float_]
        if pairs:
            torch._foreach_copy_(*map(list, zip(*pairs)))


def _save_buffers(self):
    """Copy the network's buffers (batch norm's running statistics), which a forward pass with infinite values destroys.
    Returns (the buffers, their copies)."""
    live = list(_bare_net(self.net).buffers())
    saved = getattr(self, '_saved_buffers', None)
    if saved is None or [(b.shape, b.dtype, b.device) for b in saved] != [(b.shape, b.dtype, b.device) for b in live]:
        saved = self._saved_buffers = [b.clone() for b in live]
    else:
        _copy_buffers(saved, live)
    return live, saved


def _repeat_in_full_precision(self, x, lbl, symmetry_weight, buffers):
    """Repeat a step that overflowed in half precision. Returns the raw loss of the repeated step.

    None if one GPU has no memory for a step in full precision: the step is then skipped, as GradScaler does when gradients
    overflow. With several GPUs, all of them come here at the same step (see _loss_not_finite) and repeat it together."""
    def restore():
        _copy_buffers(*buffers)
        self.optimizer.zero_grad()
    restore()
    self._overflows = getattr(self, '_overflows', 0) + 1
    if str(self._overflows).strip('0') == '1':                # the 1st, 10th, 100th ...
        core_logger.warning(f'half precision overflowed in {self._overflows} training step(s) so far; each is repeated in full '
                            'precision. If this happens often, do_autocast=False may train faster')
    net, ddp = self.net, isinstance(self.net, nn.parallel.DistributedDataParallel)
    # the compiled network is compiled for half precision; the original one shares its weights
    self.autocast, self.net = False, getattr(net, '_orig_mod', net)
    try:
        out = _eager_step(self, x, lbl, symmetry_weight)      # raises if the loss is not finite in full precision either
        self._skipped_in_a_row = 0
        return out
    except torch.OutOfMemoryError:
        if ddp:                                               # the other GPUs would wait for this one forever
            raise
    finally:
        self.autocast, self.net = True, net
    restore()
    self._skipped_in_a_row = getattr(self, '_skipped_in_a_row', 0) + 1
    if self._skipped_in_a_row >= _MAX_SKIPPED_IN_A_ROW:
        raise RuntimeError(f'Non-finite loss in {self._skipped_in_a_row} training steps in a row in half precision, without '
                           'the memory to repeat them in full precision; use do_autocast=False and a smaller batch or crop')
    self._last_raw_losses = None
    return None


# Measured on an RTX 5060 Ti: which order trains faster, by precision and dimension.
# Autocast (fp16/bf16) runs cuDNN's tensor-core kernels, which are NHWC kernels: with channels-first tensors cuDNN
# wraps each of them in two layout transposes. In fp32 (exact or TF32) the channels-first kernels (cuDNN's and
# ndtorch's Triton forward) are faster, so channels-last loses there.
_CHANNELS_LAST_AUTO = {('amp', 2): True, ('amp', 3): True, ('fp32', 2): False, ('fp32', 3): False}


# Turing chips without tensor cores (TU116, TU117). They share compute capability 7.5 with the RTX 20 series, so only the name tells
# them apart. Half precision gains nothing there and is known to give NaN in convolutions.
_NO_TENSOR_CORES = re.compile(r'GTX 16\d\d|\bMX[45]50\b|\bT(400|500|550|600|1000|1200|2000)\b')


def _use_autocast(self, requested):
    """Resolve train(do_autocast=...): None means mixed precision for 3D on NVIDIA GPUs with tensor cores, fp32 otherwise."""
    weak = self.device.type == 'cuda' and _NO_TENSOR_CORES.search(torch.cuda.get_device_name(self.device))
    if requested is not None:
        if requested and weak:
            models_logger.warning('>>>> mixed precision is unreliable on this GPU (no tensor cores): watch for a NaN loss')
        return bool(requested)
    use = self.dim == 3 and self.device.type == 'cuda' and not weak
    if use:
        models_logger.info('>>>> 3D on an NVIDIA GPU: training with mixed precision (do_autocast=False for fp32)')
    return use


def _use_ndtorch(self, requested):
    """Resolve train(ndtorch=...): None means on for NVIDIA and Apple GPUs when the package is installed. 2D mixed precision,
    seconds per epoch: RTX 5060 Ti 2.61 to 1.72; with CUDA graphs, TITAN RTX 3.31 to 2.37."""
    if requested is False or self.device.type not in ('cuda', 'mps'):
        return False
    try:
        import ndtorch  # noqa: F401
    except ImportError:
        if requested:
            raise
        return False
    return True


def _ndtorch_layers(net, undo=False):
    """Switch ``net`` to ndtorch's layers and back. ``fuse`` runs each batch norm + ReLU + padding of the U-Net as one
    operation when the step is not compiled; ndtorch before 0.3.0 does not have it."""
    import ndtorch
    ndtorch.convert(net, undo=undo)
    if hasattr(ndtorch, 'fuse'):
        ndtorch.fuse(net, undo=undo)


# Steps after which compiling has paid for itself even from an empty cache (measured, rounded up), by device and dimension. 2D mixed
# precision with ndtorch 0.2.1, seconds per epoch, best memory order: RTX 5060 Ti 1.73 to 1.55, TITAN RTX 2.29 to 1.86. 3D on NVIDIA
# is not here: a compiled channels-last step was slower on the RTX 5060 Ti (52 to 58 ms).
_COMPILE_AFTER = {('cuda', 2): 5000, ('mps', 2): 1000, ('mps', 3): 1000}


def _use_compile(self, requested, steps):
    """Resolve train(compile=...): None compiles runs of at least _COMPILE_AFTER steps where torch.compile works."""
    from ..core.fields import _inductor_compiles_for
    if requested and self.device.type == 'cuda' and not _inductor_compiles_for(self.device):
        models_logger.warning('torch.compile cannot run on this computer (it needs Triton, a C compiler, the Python headers, '
                              'and an NVIDIA GPU newer than Pascal): training without it')
        return False
    if requested is not None:
        return bool(requested)
    return (steps >= _COMPILE_AFTER.get((self.device.type, self.dim), float('inf'))
            and (self.device.type == 'mps' or _inductor_compiles_for(self.device)))


def _channels_last_format(dim):
    return torch.channels_last if dim == 2 else torch.channels_last_3d


def _compile_cache_dir():
    """Where torch.compile keeps its results: a directory that survives reboots. Its keys cover the graph, the tensor shapes, the
    PyTorch version, and the GPU model, so old entries are harmless."""
    path = os.environ.setdefault('TORCHINDUCTOR_CACHE_DIR', os.path.join(os.path.expanduser('~'), '.cache', 'torch', 'inductor'))
    try:
        os.makedirs(path, exist_ok=True)
    except OSError:
        pass
    return path


def _use_channels_last(self, requested):
    """Resolve train(channels_last=...): None picks the measured faster order; only 2D and 3D on CUDA."""
    if self.dim not in (2, 3) or self.device.type != 'cuda':
        if requested:
            models_logger.warning('>>>> channels_last ignored: needs 2D or 3D on an NVIDIA GPU')
        return False
    if requested is not None:
        return bool(requested)
    if self.dim == 2 and torch.cuda.get_device_capability(self.device) < (8, 0):
        return False        # Turing and Volta: channels-first is as fast eagerly and 1.16x faster compiled (TITAN RTX)
    return _CHANNELS_LAST_AUTO.get(('amp' if self.autocast else 'fp32', self.dim), False)


def _to_channels_last(x):
    """x with explicit channels-last strides. With one channel both orders are dense and .contiguous(memory_format=...)
    keeps the channel-first strides, which would make the first convolution pick channel-first output."""
    if x.dim() not in (4, 5):
        return x
    fmt = _channels_last_format(x.dim() - 2)
    if x.is_contiguous(memory_format=fmt) and (not x.is_contiguous() or x.stride(1) == 1):
        return x
    return torch.empty_like(x, memory_format=fmt).copy_(x)


def _eager_step(self, x, lbl, symmetry_weight, graph_warmup=False):
    # graph_warmup: run as a captured step will (autocast's weight-cast cache off), so a compiled network traced
    # here is not traced again during capture, which would fail ("cannot JIT compile during CUDA graph capture")
    self.optimizer.zero_grad()
    self.net.train()
    loss, raw_loss, raw_losses = _forward_loss_backward(self, x, lbl, symmetry_weight, capture=graph_warmup)
    _finish_step(self, loss)
    self._last_raw_losses = raw_losses
    return raw_loss.detach()


def _forward_loss_backward(self, x, lbl, symmetry_weight, capture=False):
    """Forward with the symmetry passes, the loss, and backward: the part a CUDA graph captures.
    Returns (loss, raw_loss, raw_losses)."""
    def sample_op():
        # sequence of single-axis flips; avoids permutations to target pure reflections
        return [tuple(-1 if i == axis else 1 for i in range(self.dim))
                for axis in range(self.dim)]

    def inverse_perm(perm):
        inv = [0] * len(perm)
        for i, p in enumerate(perm):
            inv[p] = i
        return tuple(inv)

    def apply_spatial_transform(tensor, perm, flips):
        if self.dim == 0:  # pragma: no cover
            return tensor
        total_dims = tensor.ndim
        spatial = list(range(total_dims - self.dim, total_dims))
        permuted = [spatial[i] for i in perm]
        order = list(range(total_dims - self.dim)) + permuted
        tensor = tensor.permute(order)
        flip_axes = [total_dims - self.dim + i for i, s in enumerate(flips) if s == -1]
        return torch.flip(tensor, dims=flip_axes) if flip_axes else tensor

    def undo_spatial_transform(tensor, perm, flips):
        if self.dim == 0:  # pragma: no cover
            return tensor
        total_dims = tensor.ndim
        spatial = list(range(total_dims - self.dim, total_dims))
        flip_axes = [total_dims - self.dim + i for i, s in enumerate(flips) if s == -1]
        if flip_axes:
            tensor = torch.flip(tensor, dims=flip_axes)
        inv = inverse_perm(perm)
        permuted = [spatial[i] for i in inv]
        order = list(range(total_dims - self.dim)) + permuted
        return tensor.permute(order)

    def realign_flow_channels(flow, perm, flips):
        if self.dim == 0:  # pragma: no cover
            return flow
        inv = inverse_perm(perm)
        if inv == tuple(range(len(inv))):
            # always the case (single-axis flips, no permutation); indexing with a list would copy
            # an index tensor to the GPU every step, which also blocks CUDA graph capture
            flow = flow.clone()
        else:
            flow = flow[:, list(inv), ...]
        for ax, s in enumerate(flips):
            if s == -1:
                flow[:, ax] = -flow[:, ax]
        return flow

    def align_prediction(pred, perm, flips):
        pred = undo_spatial_transform(pred, perm, flips)
        if self.dim:
            pred[:, :self.dim] = realign_flow_channels(pred[:, :self.dim], perm, flips)
        return pred

    # the symmetry forwards run without gradients, so under DistributedDataParallel they call the wrapped
    # module directly: no DDP bookkeeping and no collectives for them
    sym_net = self.net.module if isinstance(self.net, nn.parallel.DistributedDataParallel) else self.net

    def forward_with_symmetry(batch):
        y_main = self.net(batch)[0]
        if symmetry_weight <= 0 or self.dim < 1:
            return y_main, torch.zeros([], device=self.device)
        sym_losses = []
        for flips in sample_op():
            perm = tuple(range(self.dim))
            batch_sym = apply_spatial_transform(batch, perm, flips)
            # y_sym is only ever used as a detached target, so its autograd graph
            # was pure overhead: each symmetry forward kept a full set of
            # activations alive (in 3D that roughly tripled peak VRAM). Gradients
            # still flow through y_main, and BatchNorm statistics still update
            # under no_grad in training mode, so the optimization is unchanged.
            with torch.no_grad():
                y_sym = sym_net(batch_sym)[0]
                y_sym = align_prediction(y_sym, perm, flips)
            sym_losses.append(self.MSELoss(y_sym, y_main))
        sym_loss = torch.stack(sym_losses).mean()
        return y_main, sym_loss

    # torch.amp.autocast needs the device type; called bare it raised TypeError,
    # so mixed-precision training never ran. Its weight-cast cache must be off while a CUDA graph is
    # being captured (a PyTorch rule); the casts are the same either way.
    amp_ctx = ((lambda: autocast(self.device.type, dtype=torch.float16, cache_enabled=not capture))
               if self.autocast else nullcontext)

    X = x.clone()
    with amp_ctx():
        y, sym_loss = forward_with_symmetry(X)
        del X
    if self.autocast:
        # network in half precision, loss terms (flow integration, derivatives)
        # in full precision
        y, sym_loss = y.float(), sym_loss.float()
    loss, raw_loss, raw_losses = core_loss(self, lbl, y, ext_loss=sym_loss)
    if self.autocast:
        self.scaler.scale(loss).backward()
    else:
        loss.backward()
    return loss, raw_loss, raw_losses


def _loss_not_finite(self, loss):
    """Bool tensor. In mixed precision on several GPUs: true on all of them if it is true on one, so that all repeat the step."""
    bad = ~torch.isfinite(loss.detach())
    if self.autocast and isinstance(self.net, nn.parallel.DistributedDataParallel):
        import torch.distributed as dist
        bad = bad.float()
        dist.all_reduce(bad, op=dist.ReduceOp.MAX)
        bad = bad > 0
    return bad


def _finish_step(self, loss):
    """Everything after backward: the finite checks, clipping, the optimizer (and AMP scaler) step, and
    kernel symmetrization. Always eager; it syncs once, for the checks."""
    if _loss_not_finite(self, loss):
        if self.autocast:
            raise _HalfOverflow("Non-finite loss during training step")
        core_logger.error("Non-finite loss detected during training step")
        raise RuntimeError("Non-finite loss during training step")
    scaler = self.scaler if self.autocast else None
    if scaler:
        scaler.unscale_(self.optimizer)

    torch.nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=1.0)

    # Check for non-finite gradients after clipping. The per-tensor results are
    # combined on the device so this costs one host sync instead of one per
    # parameter tensor. Under mixed precision an occasional overflow is expected
    # and GradScaler.step skips that update itself, so only raise in full precision.
    if scaler is None:
        finite = [torch.isfinite(p.grad).all() for p in self.net.parameters() if p.grad is not None]
        if finite and not torch.stack(finite).all():
            raise RuntimeError("Non-finite gradient detected during training step")

    if scaler:
        scaler.step(self.optimizer)
        scaler.update()
    else:
        self.optimizer.step()
    _symmetrize_kernels(self)


def _update_capturable(optimizer) -> bool:
    """Fused SGD with tensor learning rates: its step has no host syncs and can skip itself on a flag."""
    return (isinstance(optimizer, torch.optim.SGD) and optimizer.defaults.get('fused')
            and all(isinstance(g['lr'], torch.Tensor) for g in optimizer.param_groups))


def _graph_update(self, loss):
    """_finish_step without host syncs, for capture: the finite checks become flags on the GPU, a bad step is
    skipped by the fused optimizer itself (as GradScaler does for overflow), and the caller raises after
    the replay. Returns a (2,) bool tensor: (loss not finite, gradient not finite)."""
    scaler = self.scaler if self.autocast else None
    if scaler:
        scaler.unscale_(self.optimizer)
    total_norm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=1.0)
    loss_bad = _loss_not_finite(self, loss)
    if scaler:
        grad_bad = torch.zeros_like(loss_bad)      # overflow under AMP is expected; the scaler skips it
        scaler.step(self.optimizer)
        scaler.update()
    else:
        grad_bad = ~torch.isfinite(total_norm)     # a non-finite gradient makes the total norm non-finite
        self.optimizer.found_inf = (loss_bad | grad_bad).float()
        try:
            self.optimizer.step()
        finally:
            del self.optimizer.found_inf
    _symmetrize_kernels(self)
    return torch.stack([loss_bad, grad_bad])


class _GraphedStep:
    """_train_step with forward, loss, and backward replayed from CUDA graphs, one per input shape (and
    symmetry weight); the update (_finish_step) stays eager, so learning-rate changes keep working.

    A new shape first runs WARMUP ordinary steps on a side stream (allocator, cuDNN plans, compiled
    kernels), then is captured. Capture records without running, so no step is lost or repeated, and a
    replay runs the same kernels in the same order as the eager step: with deterministic kernels the
    two give bit-identical training. Sizes may change between training runs (each run starts a new
    cache) or between batches, at one capture per new shape; past MAX_GRAPHS shapes, new ones run
    eagerly. Anything that must not change inside a captured step: input shapes, the model's
    parameters (the same tensors), and Python numbers used inside the loss."""

    WARMUP = 3
    DDP_WARMUP = 11     # torch.cuda graphs docs: at least 11 DDP-enabled eager iterations before capture
    MAX_GRAPHS = 4

    def __init__(self, model):
        self.model, self.graphs, self.warm = model, {}, {}
        self.warmup = self.WARMUP
        # under DistributedDataParallel: True captures the gradient all-reduce (DDP's NCCL calls) and the update
        # in the graph; False captures forward and backward without synchronization (DDP no_sync) and
        # all-reduces the gradients and runs the update eagerly after each replay
        self.allreduce_in_graph = True
        # one memory pool for every graph: a second shape (say, an epoch's smaller last batch) then costs
        # only its own gradients and inputs, not a second copy of the activations. Safe because each
        # replay's outputs are read before the next replay, and the tensors that must survive (gradients,
        # inputs, outputs) stay referenced, so a later capture cannot reuse their memory.
        self.pool = torch.cuda.graph_pool_handle()
        self.side = None                    # one side stream for every warm-up step, made on the batch's device

    def _side(self):
        if self.side is None:      # called inside torch.cuda.device(<batch device>)
            self.side = torch.cuda.Stream()
        return self.side

    def __call__(self, x, lbl, symmetry_weight):
        # warm-up, capture and replay on the batch's device: torch.cuda.graph and torch.cuda.Stream() use the
        # current device, which need not be the model's (model on cuda:1 while cuda:0 is current)
        with torch.cuda.device(x.device):
            return self._call(x, lbl, symmetry_weight)

    def _call(self, x, lbl, symmetry_weight):
        m = self.model
        key = (tuple(x.shape), x.dtype, tuple(lbl.shape), lbl.dtype, float(symmetry_weight))
        g = self.graphs.get(key)
        if g is None:
            n = self.warm.get(key, 0)
            if len(self.graphs) >= self.MAX_GRAPHS:
                return _eager_step(m, x, lbl, symmetry_weight)
            if n < self.warmup:
                self.warm[key] = n + 1
                side = self._side()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    out = _eager_step(m, x, lbl, symmetry_weight, graph_warmup=True)
                torch.cuda.current_stream().wait_stream(side)
                return out
            g = self.graphs[key] = self._capture(x, lbl, symmetry_weight)
        graph, sx, sl, loss, raw_loss, raw_losses, grads, flags = g
        sx.copy_(x)
        sl.copy_(lbl)
        graph.replay()
        for p, grad in grads:      # the graph writes these; re-attach in case anything cleared .grad
            p.grad = grad
        if self._eager_allreduce():
            _allreduce_grads([g for _, g in grads])
        if flags is None:
            _finish_step(m, loss)
        else:                      # the update ran in the graph (skipped on the GPU if anything was not finite)
            loss_bad, grad_bad = flags.tolist()
            if loss_bad and m.autocast:
                # the scaler in the graph took this for a gradient overflow; undo that, or a long run of
                # overflows would shrink the scale until all gradients round to zero
                m.scaler.update(m.scaler.get_scale() / m.scaler.get_backoff_factor())
                raise _HalfOverflow("Non-finite loss during training step")
            if loss_bad:
                core_logger.error("Non-finite loss detected during training step")
                raise RuntimeError("Non-finite loss during training step")
            if grad_bad:
                raise RuntimeError("Non-finite gradient detected during training step")
        m._last_raw_losses = {k: v.clone() for k, v in raw_losses.items()}
        return raw_loss.clone()

    def _capture(self, x, lbl, symmetry_weight):
        m = self.model
        models_logger.info(f'>>>> capturing a CUDA graph for the training step at input {tuple(x.shape)}')
        m.optimizer.zero_grad(set_to_none=True)   # backward in the graph allocates .grad, then overwrites it
        m.net.train()
        sx, sl = x.clone(), lbl.clone()
        torch.cuda.empty_cache()     # memory cached by the eager steps cannot serve the graph's pool
        graph = torch.cuda.CUDAGraph()
        eager_allreduce = self._eager_allreduce()
        capture_update = _update_capturable(m.optimizer) and not eager_allreduce
        no_sync = m.net.no_sync() if eager_allreduce else nullcontext()
        # thread_local: other threads (the DataLoader's pin-memory thread when num_workers > 0) keep running
        # during capture, and their CUDA calls must not invalidate it
        # stream=: torch.cuda.graph's default capture stream is one per process, made on whichever device was current
        # at the first capture, so a later capture on another device would record nothing
        with no_sync, torch.cuda.graph(graph, pool=self.pool, stream=self._side(),
                                       capture_error_mode='thread_local'):
            loss, raw_loss, raw_losses = _forward_loss_backward(m, sx, sl, symmetry_weight, capture=True)
            flags = _graph_update(m, loss) if capture_update else None
        grads = [(p, p.grad) for p in m.net.parameters() if p.grad is not None]
        # keep only detached outputs: the captured autograd graph must not stay alive, or later eager
        # backward passes (warm-up of another shape) share its gradient-accumulation nodes across streams
        return graph, sx, sl, loss.detach(), raw_loss.detach(), raw_losses, grads, flags

    def _eager_allreduce(self):
        return (not self.allreduce_in_graph
                and isinstance(self.model.net, nn.parallel.DistributedDataParallel))


def _allreduce_grads(grads):
    """Average gradients across ranks in one all-reduce of a flat buffer (the eager-all-reduce variant of
    graphed DDP training)."""
    import torch.distributed as dist
    flat = torch.cat([g.reshape(-1) for g in grads])
    dist.all_reduce(flat)
    flat.div_(dist.get_world_size())
    torch._foreach_copy_(grads, [v.view_as(g) for v, g in zip(flat.split([g.numel() for g in grads]), grads)])


# ---------------------------------------------------------------------------------------------------------- #
# Multi-GPU training: DistributedDataParallel, one process per GPU (train(..., gpus=N))
# ---------------------------------------------------------------------------------------------------------- #

def _bare_net(net):
    """The network inside DataParallel or DistributedDataParallel (a compiled network stays compiled)."""
    return net.module if isinstance(net, (nn.DataParallel, nn.parallel.DistributedDataParallel)) else net


def _resolve_gpus(self, gpus):
    """CUDA device indices to train on, rank 0 first; None for one process; 'external' inside a process group
    someone else initialized (torchrun)."""
    import torch.distributed as dist
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        return 'external'
    if gpus is None:
        return None
    if self.device.type != 'cuda' or not torch.cuda.is_available():
        if gpus != 1:
            models_logger.warning(f'>>>> gpus={gpus} ignored: the model is not on an NVIDIA GPU')
        return None
    home = self.device.index if self.device.index is not None else torch.cuda.current_device()
    n_avail = torch.cuda.device_count()
    if isinstance(gpus, (int, np.integer)):
        n = int(gpus)
        ids = [home] + [i for i in range(n_avail) if i != home][:max(0, n - 1)]
        if len(ids) < n:
            models_logger.warning(f'>>>> gpus={n} requested, only {len(ids)} available; using {ids}')
    else:
        ids = []
        for g in gpus:
            i = torch.device(g).index if isinstance(g, (str, torch.device)) else int(g)
            i = torch.cuda.current_device() if i is None else i
            if not 0 <= i < n_avail:
                raise ValueError(f'gpus: no CUDA device {g!r} ({n_avail} visible)')
            if i not in ids:
                ids.append(i)
        if home in ids:
            ids.remove(home)
            ids.insert(0, home)
    return ids if len(ids) > 1 else None


def _free_port():
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def _ddp_timeout():
    # long enough for a slow _epoch_callback on rank 0 (validation) while the other ranks wait
    return datetime.timedelta(minutes=float(os.environ.get('OMNIPOSE_DDP_TIMEOUT_MIN', 120)))


# training state that a helper rank rebuilds itself (and that may not pickle)
_HELPER_DROP = ('optimizer', 'scaler', 'MSELoss', 'BCELoss', 'SSNLoss', 'WeightedMSE', 'AffinityLoss',
                'DerivativeLoss', '_graphed_steps', '_graphed_flows', '_gpu_augment', '_epoch_callback',
                'loss_history', '_ddp', '_last_raw_losses', '_saved_buffers')


def _helper_copy(self):
    """A picklable copy of the model for a helper rank: the network on the CPU, without training state."""
    import copy
    helper = copy.copy(self)
    for k in _HELPER_DROP:
        helper.__dict__.pop(k, None)
    helper.net = copy.deepcopy(_bare_net(self.net)).to('cpu')
    helper.device = torch.device('cpu')
    return helper


def _ddp_helper(rank, world, device_index, port, backend, model, train_kwargs, seed):
    """Entry point of a spawned helper rank (rank > 0): train the model copy on its own GPU, silently."""
    import logging
    import threading
    import torch.distributed as dist
    logging.disable(logging.WARNING)          # rank 0 logs; helpers print errors only
    parent = os.getppid()

    def orphan_watch():       # rank 0 killed outright (no cleanup): exit instead of waiting in NCCL until the timeout
        while True:
            time.sleep(5)
            if os.getppid() != parent:
                os._exit(1)
    threading.Thread(target=orphan_watch, daemon=True).start()
    dev = torch.device('cuda', device_index)
    torch.cuda.set_device(dev)
    torch.manual_seed(seed + 7919 * rank)      # dataloader worker seeds differ from rank 0's
    dist.init_process_group(backend, init_method=f'tcp://127.0.0.1:{port}', rank=rank, world_size=world,
                            timeout=_ddp_timeout())
    try:
        model.device, model.gpu = dev, True
        model.net.to(dev)
        model._ddp = dict(rank=rank, world=world)
        model._train_net(**train_kwargs)
        print(f'[omnipose ddp] rank {rank} on cuda:{device_index} done, peak memory '
              f'{torch.cuda.max_memory_allocated(dev) / 2**20:.0f} MB', flush=True)
    finally:
        dist.destroy_process_group()


def _abort_group():
    """Best effort: abort the NCCL communicators so a rank blocked on a dead peer raises instead of hanging."""
    import torch.distributed as dist
    try:
        from torch.distributed.distributed_c10d import _abort_process_group
        _abort_process_group()
        return
    except Exception:  # noqa: BLE001
        pass
    try:
        dist.distributed_c10d._get_default_group()._get_backend(torch.device('cuda')).abort()
    except Exception:  # noqa: BLE001
        pass


def _train_distributed(self, train_kwargs, devices):
    """Run _train_net on len(devices) GPUs: this process is rank 0 on devices[0], helpers are spawned for the
    rest. Returns rank 0's model path; self.net holds the trained weights on the caller's device."""
    import threading
    import torch.distributed as dist
    import torch.multiprocessing as tmp
    world = len(devices)
    train_kwargs = dict(train_kwargs)
    backend = 'nccl' if dist.is_available() and dist.is_nccl_available() else 'gloo'
    if backend != 'nccl' and train_kwargs.get('cuda_graph'):
        models_logger.warning('>>>> cuda_graph ignored: multi-GPU graphs need NCCL (Linux)')
        train_kwargs['cuda_graph'] = False
    env_old = os.environ.get('TORCH_NCCL_ASYNC_ERROR_HANDLING')
    if train_kwargs.get('cuda_graph'):
        # torch.cuda graphs docs, whole-network capture with DDP: async error handling off before process group init
        os.environ['TORCH_NCCL_ASYNC_ERROR_HANDLING'] = '0'
    home_device, home_current = self.device, torch.cuda.current_device()
    dev0 = torch.device('cuda', devices[0])
    port = _free_port()
    models_logger.info(f'>>>> DistributedDataParallel on {world} GPUs {devices} ({backend}), batch_size '
                       f'{train_kwargs.get("batch_size")} per GPU, {world * train_kwargs.get("batch_size", 0)} total')
    helper = _helper_copy(self)
    ctx = tmp.get_context('spawn')
    procs, failed, done = [], [], threading.Event()
    seed = torch.initial_seed()
    try:
        for rank in range(1, world):
            # not daemonic: a helper's dataloader workers are its children
            p = ctx.Process(target=_ddp_helper, args=(rank, world, devices[rank], port, backend, helper,
                                                      train_kwargs, seed))
            p.start()
            procs.append(p)
        del helper

        def watch():                # a helper that dies would leave rank 0 waiting in a collective
            while not done.wait(2.0):
                for p in procs:
                    if p.exitcode not in (None, 0) and p not in failed:
                        failed.append(p)
                        models_logger.error(f'>>>> DDP helper process {p.pid} exited with code {p.exitcode}; '
                                            'aborting the process group')
                        _abort_group()
        threading.Thread(target=watch, daemon=True).start()

        if dev0 != home_device:
            self.net.to(dev0)
            self.device = dev0
        torch.cuda.set_device(dev0)
        dist.init_process_group(backend, init_method=f'tcp://127.0.0.1:{port}', rank=0, world_size=world,
                                timeout=_ddp_timeout())
        self._ddp = dict(rank=0, world=world)
        try:
            path = self._train_net(**train_kwargs)
        finally:
            self._ddp = None
            done.set()
            try:
                dist.destroy_process_group()
            except Exception:  # noqa: BLE001
                pass
        for p in procs:
            p.join(timeout=300)
        if failed or any(p.exitcode not in (None, 0) for p in procs):
            raise RuntimeError('a DistributedDataParallel helper process failed (see its traceback above)')
        return path
    finally:
        done.set()
        for p in procs:
            if p.is_alive():
                p.join(timeout=10)
            if p.is_alive():
                p.terminate()
                p.join(timeout=10)
        if self.device != home_device:
            self.net.to(home_device)
            self.device = home_device
        torch.cuda.set_device(home_current)
        if env_old is None:
            os.environ.pop('TORCH_NCCL_ASYNC_ERROR_HANDLING', None)
        else:
            os.environ['TORCH_NCCL_ASYNC_ERROR_HANDLING'] = env_old


def _train_external_group(self, train_kwargs):
    """Train as this process's rank of a process group initialized by the caller (for example torchrun, with
    the model already on this rank's device)."""
    import torch.distributed as dist
    self._ddp = dict(rank=dist.get_rank(), world=dist.get_world_size())
    try:
        return self._train_net(**train_kwargs)
    finally:
        self._ddp = None


def _wrap_ddp(self, stream=None):
    """DistributedDataParallel around self.net, without per-forward buffer broadcasts: BatchNorm running
    statistics are averaged across ranks once per epoch instead (_ddp_epoch_sync). With ``stream`` (CUDA
    graphs), DDP is built on that side stream, the one the warm-up steps and the capture run on (the
    torch.cuda graphs recipe for capturing a DDP step); otherwise on the current stream, where the eager
    steps run (DDP keeps references to autograd nodes made at construction, which must share their stream)."""
    import inspect
    from torch.nn.parallel import DistributedDataParallel as DDP
    # newer PyTorch renamed broadcast_buffers (still syncing buffers once at construction, which is wanted here)
    kw = ({'forward_sync_buffers': False} if 'forward_sync_buffers' in inspect.signature(DDP).parameters
          else {'broadcast_buffers': False})
    dev = self.device
    if dev.type != 'cuda':
        return DDP(self.net, **kw)
    if stream is None:
        return DDP(self.net, device_ids=[dev.index], output_device=dev.index, **kw)
    stream.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(stream):
        net = DDP(self.net, device_ids=[dev.index], output_device=dev.index, **kw)
    torch.cuda.current_stream(dev).wait_stream(stream)
    return net


def _ddp_epoch_sync(self, lsum, term_sums):
    """End of an epoch under DDP: average the epoch's loss sums and the BatchNorm running statistics across
    ranks (one all-reduce each), so every rank logs the global loss and holds the same buffers."""
    import torch.distributed as dist
    world = dist.get_world_size()
    keys = sorted(term_sums)
    vals = torch.stack([torch.as_tensor(lsum, dtype=torch.float32, device=self.device).reshape(())]
                       + [torch.as_tensor(term_sums[k], dtype=torch.float32, device=self.device).reshape(())
                          for k in keys])
    dist.all_reduce(vals)
    vals /= world
    bufs = [b for b in _bare_net(self.net).buffers() if b.is_floating_point()]
    if bufs:
        _allreduce_grads(bufs)       # the same flat-buffer average
    return vals[0], {k: vals[i + 1] for i, k in enumerate(keys)}


def _ddp_param_drift(self):
    """Largest absolute difference between any rank's parameters and rank 0's (0.0 when in sync)."""
    import torch.distributed as dist
    params = [p.detach() for p in _bare_net(self.net).parameters()]
    flat = torch.cat([p.reshape(-1).float() for p in params])
    ref = flat.clone()
    dist.broadcast(ref, src=0)
    drift = (flat - ref).abs().max().reshape(1)
    dist.all_reduce(drift, op=dist.ReduceOp.MAX)
    return float(drift)



def _param_groups(net):
    """The optimizer's parameters. A network whose lr_scale slows its tied weights keeps the others at the full rate."""
    net = _bare_net(net)
    scale = float(getattr(net, 'lr_scale', 1.0))
    untied = net.untied_parameters() if scale != 1.0 else []
    if not untied:
        return [dict(params=list(net.parameters()), lr_mult=1.0)]
    ids = {id(p) for p in untied}
    return [dict(params=[p for p in net.parameters() if id(p) not in ids], lr_mult=1.0),
            dict(params=untied, lr_mult=1.0 / scale)]


def _set_optimizer(self, learning_rate, momentum, weight_decay, SGD=False, fused=False):
    groups = _param_groups(self.net)
    for group in groups:
        group['lr'] = float(learning_rate) * group['lr_mult']
    if SGD and fused:
        # fused SGD with the learning rate as a GPU tensor: the update can then run inside a CUDA graph
        # (the schedule writes the tensor in place, see _set_learning_rate), and it can skip a step on the
        # GPU when a flag tensor says the gradients are not finite (_graph_update)
        for group in groups:
            group['lr'] = torch.tensor(group['lr'], device=self.device, dtype=torch.float32)
        self.optimizer = torch.optim.SGD(groups, lr=groups[0]['lr'], momentum=momentum,
                                         weight_decay=weight_decay, fused=True)
        if momentum:
            # zero momentum buffers up front: fused SGD's first step (no buffers yet) allocates them uninitialized
            # and fills them only if the step runs, so a first step skipped on the GPU (GradScaler overflow, or the
            # found_inf flag in _graph_update) left garbage momentum. With zeros the first-step branch is never
            # taken, and with dampening 0 the first real update is the same (buf = 0 * momentum + grad = grad).
            for group in self.optimizer.param_groups:
                for p in group['params']:
                    self.optimizer.state[p]['momentum_buffer'] = torch.zeros_like(
                        p, memory_format=torch.preserve_format)
    elif SGD:
        self.optimizer = torch.optim.SGD(groups, lr=learning_rate,
                                    momentum=momentum, weight_decay=weight_decay)
    else:
        import torch_optimizer as optim # for RADAM optimizer
        self.optimizer = optim.RAdam(groups, lr=learning_rate, betas=(0.99, 0.999), #changed to .95
                                    eps=1e-08, weight_decay=weight_decay)
        core_logger.info('>>> Using RAdam optimizer')
        self.optimizer.current_lr = learning_rate


def _learning_rates(peak, n_epochs, SGD=True):
    """Learning rate per epoch: a 10-epoch warmup, ``peak``, and halvings at the end. Over 250 epochs the rate halves every 10 epochs
    from 90 before the end. Shorter runs halve it 10 times over their last 40%: a run that stops at ``peak`` leaves a network whose
    mistakes depend on where the last few steps went (three seeds, same settings: 445 to 1828 false boundary pixels, and 589 to 703
    after 50 more epochs with a falling rate; 50 more at ``peak`` did not help)."""
    if not SGD:
        return peak * np.ones(n_epochs)
    LR = np.append(np.linspace(0, peak, 10), peak * np.ones(max(0, n_epochs - (100 if n_epochs > 250 else 10))))
    if n_epochs > 250:
        return np.append(LR, peak / 2. ** np.repeat(np.arange(1, 11), 10))
    tail = max(0, min(int(.4 * n_epochs), n_epochs - 10))
    if tail:
        LR[n_epochs - tail:] = peak / 2. ** (1 + np.arange(tail) * 10 // tail)
    return LR


def _set_learning_rate(self, lr):
    for param_group in self.optimizer.param_groups:
        value = lr * param_group.get('lr_mult', 1.0)
        if isinstance(param_group['lr'], torch.Tensor):
            param_group['lr'].fill_(float(value))  # in place: a captured update reads this tensor
        else:
            param_group['lr'] = value


def _symmetrize_kernels(self):
    if not getattr(self, "sym_kernels", False):
        return
    with torch.no_grad():
        for module in self.net.modules():
            if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                w = module.weight
                if w is None:
                    continue
                dims = tuple(range(2, w.ndim))
                if not dims:
                    continue
                w_sym = 0.5 * (w + w.flip(dims=dims))
                module.weight.copy_(w_sym)


def _set_criterion(self):
    self.MSELoss  = metrics.loss.BatchMeanMSE()
    self.BCELoss = metrics.loss.BatchMeanBSE()
    self.SSNLoss = metrics.loss.SSL_Norm()
    self.WeightedMSE = metrics.loss.WeightedMSELoss()
    self.AffinityLoss = metrics.loss.AffinityLoss(self.device,self.dim)
    self.DerivativeLoss = metrics.loss.DerivativeLoss()


def _init_loss_history(self):
    """Initialize loss tracking for visualization.

    Loss history is stored as a regular dict attribute on self (the model).
    PyTorch's state_dict() only serializes Parameters and Buffers, so this
    is automatically ignored during model save/load. The history is saved
    separately to a JSON file.
    """
    self.loss_history = {
        'epoch': [],
        'batch': [],
        'train_loss': [],
        'epoch_loss': [],
        'learning_rate': [],
        'timestamp': [],
        # Individual raw loss components (before scale_to_tenths)
        'raw_losses': [],
        # Loss on the test images, one value per evaluation, and the epochs they belong to
        'test_epoch': [],
        'test_loss': [],
    }
    self._loss_history_path = None  # Set when save_path is known
    self._last_raw_losses = None  # Populated by _train_step


def _log_loss(self, epoch, batch, train_loss, epoch_loss=None):
    """Log loss values to history."""
    if not hasattr(self, 'loss_history'):
        self._init_loss_history()

    self.loss_history['epoch'].append(epoch)
    self.loss_history['batch'].append(batch)
    self.loss_history['train_loss'].append(float(train_loss))
    self.loss_history['epoch_loss'].append(float(epoch_loss) if epoch_loss is not None else None)
    self.loss_history['learning_rate'].append(float(self.learning_rate[epoch]) if hasattr(self, 'learning_rate') else None)
    self.loss_history['timestamp'].append(time.time())

    # Log individual raw loss components
    raw_losses = getattr(self, '_last_raw_losses', None)
    if raw_losses is not None:
        # Convert tensors to floats for JSON serialization
        raw_losses_float = {k: float(v) for k, v in raw_losses.items()}
        self.loss_history['raw_losses'].append(raw_losses_float)
    else:
        self.loss_history['raw_losses'].append(None)


class _TestLoss:
    """Loss on the test images, computed like the training loss but without training on them.

    The crops and their augmentation come from the training pipeline with a fixed seed, so every call scores the same crops
    and the values of different epochs can be compared with each other and with the training loss. The network runs in
    evaluation mode (batch norm uses its running statistics and does not update them), and the random states are put back,
    so a run with test images trains exactly like one without."""

    MIN_CROPS = 16

    def __init__(self, model, images, labels, links, batch_size, kwargs):
        self.model, self.batch_size = model, batch_size
        self.set = data.train.train_set(images, labels, links, **dict(kwargs, allow_blank_masks=True))
        self.augment = None
        if kwargs.get('raw_fetch'):
            from ..transforms.augment_gpu import BatchedAugment
            self.augment = BatchedAugment(self.set, model.device)
        n = len(images)
        self.inds = list(range(n)) * max(1, -(-self.MIN_CROPS // n))

    def __call__(self):
        model, net = self.model, _bare_net(self.model.net)
        net = getattr(net, '_orig_mod', net)        # not the compiled network: evaluation mode would compile it again
        states = np.random.get_state(), torch.random.get_rng_state()
        training, total = net.training, 0.0
        np.random.seed(0)
        torch.random.default_generator.manual_seed(0)       # only the CPU generator, which draws the crops
        net.eval()
        try:
            with torch.no_grad():
                for k in range(0, len(self.inds), self.batch_size):
                    inds = self.inds[k:k + self.batch_size]
                    imgs, masks, links, _ = self.set[inds]
                    if self.augment is not None:
                        imgs, masks = self.augment(inds, imgs, masks)
                    x, lbl = self.set.compute_flows_gpu(imgs, masks, links, model.device)
                    if getattr(model, 'channels_last', False):
                        x = _to_channels_last(x)
                    total += float(core_loss(model, lbl, net(x)[0])[1]) * len(inds)
        finally:
            net.train(training)
            np.random.set_state(states[0])
            torch.random.set_rng_state(states[1])
        return total / len(self.inds)


class _TrainLog:
    """One small, human-readable log per training run, next to the saved model files.

    Contents: a header line with every training argument, the model settings, and the git commit;
    the trainer's log messages (warnings, saves, setup) as they happen; and one compact line per
    logged epoch with the learning rate, the mean loss, and the mean of every loss term. Epoch lines
    are written every epoch for the first ``dense`` epochs, then every ``every``-th epoch and the
    last, so a 4000-epoch run stays well under 100 KB. The terminal's per-epoch progress line is
    not copied (the epoch lines replace it).
    """

    def __init__(self, path, header, loggers, dense=100, every=10):
        import json
        import logging
        self.path, self.dense, self.every = path, dense, every
        self.f = open(path, 'a', buffering=1)
        self.f.write(f'# omnipose training log, started {datetime.datetime.now().isoformat(timespec="seconds")}\n')
        self.f.write('# settings ' + json.dumps(header, default=str, separators=(',', ':')) + '\n')
        self.handler = logging.StreamHandler(self.f)
        self.handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s', '%H:%M:%S'))
        self.handler.addFilter(lambda rec: not str(rec.getMessage()).startswith(
            ('Train epoch', '>>>> Loss history saved')))     # replaced by the epoch lines / redundant
        self.loggers = loggers
        for lg in loggers:
            lg.addHandler(self.handler)

    def epoch(self, epoch, n_epochs, lr, loss, terms, seconds):
        if epoch < self.dense or epoch % self.every == 0 or epoch == n_epochs - 1:
            parts = ' '.join(f'{k}={v:.4g}' for k, v in terms.items())
            self.f.write(f'epoch {epoch} lr={lr:.4g} loss={loss:.5g} {parts} sec={seconds:.1f}\n')

    def close(self, status):
        for lg in self.loggers:
            lg.removeHandler(self.handler)
        self.f.write(f'# {status} {datetime.datetime.now().isoformat(timespec="seconds")}\n')
        self.f.close()


def _save_loss_history(self, path):
    """Save loss history to JSON file."""
    import json
    if hasattr(self, 'loss_history'):
        with open(path, 'w') as f:
            json.dump(self.loss_history, f)
        core_logger.info(f'>>>> Loss history saved to {path}')


# Restored defaults. Need to make sure rescale is properly turned off and omni turned on when using CLI. 
# maybe replace individual 

def _train_net(self, train_data, train_labels, train_links, test_data=None, test_labels=None,
               test_links=None, save_path=None, save_every=100, save_each=False,
               learning_rate=0.2, n_epochs=500, momentum=0.9, weight_decay=0.00001,
               SGD=True, batch_size=8, num_workers=-1, nimg_per_epoch=None,
               do_rescale=False, affinity_field=False,
               netstr=None, do_autocast=None, tyx=None, timing=False,
               sym_kernels=False,
               symmetry_weight=0.0, compile=None,
               norm_params=None, channel_axis=None, graph_aug=None, graph_clean="complete", graph_interp="vote",
               cuda_graph=False, gpu_augment=None, gpus=None, channels_last=None, ndtorch=None, test_every=10,
               allow_blank_masks=False):
    """ train function uses loss function core_loss in models.py """

    # Resolve num_workers: -1 means "auto" (use workers when GPU is available)
    # Graph route (core/affinity_warp.py, 2D): augment the affinity graph instead of labels + links. Default in 2D.
    if graph_aug is None:
        graph_aug = self.dim == 2 and bool(self.omni)
    if num_workers < 0:
        if self.device.type != 'cpu':
            num_workers = min(4, max(1, (os.cpu_count() or 4) // 2))
        else:
            num_workers = 0
        core_logger.info(f'>>>> num_workers auto-detected: {num_workers}')

    # Snapshot all resolved _train_net arguments for run.json (written later,
    # once save_path + netstr are known).
    _train_net_locals = {k: v for k, v in locals().items()
                         if k not in {'self', 'train_data', 'train_labels',
                                      'train_links', 'test_data', 'test_labels',
                                      'test_links'}}
    self._run_json_path = None

    # multi-GPU (train(..., gpus=N)): self._ddp is set by the launcher; only rank 0 saves and logs
    _ddp = getattr(self, '_ddp', None)
    rank, world = (_ddp['rank'], _ddp['world']) if _ddp else (0, 1)
    is_main = rank == 0
    if not is_main:
        save_path = None

    d = datetime.datetime.now()
    self.autocast = _use_autocast(self, do_autocast)
    self.n_epochs = n_epochs
    if isinstance(learning_rate, (list, np.ndarray)):
        if isinstance(learning_rate, np.ndarray) and learning_rate.ndim > 1:
            raise ValueError('learning_rate.ndim must equal 1')
        elif len(learning_rate) != n_epochs:
            raise ValueError('if learning_rate given as list or np.ndarray it must have length n_epochs')
        self.learning_rate = learning_rate
        mode_val = mode(learning_rate, keepdims=True).mode
        self.learning_rate_const = float(np.ravel(mode_val)[0])
    else:
        self.learning_rate_const = learning_rate
        LR = _learning_rates(learning_rate, n_epochs, SGD)
        self.learning_rate = LR
    # networks with tied weights (EquivariantUnetND) take a smaller learning rate for the same schedule
    lr_scale = float(getattr(_bare_net(self.net), 'lr_scale', 1.0))
    if lr_scale != 1.0:
        self.learning_rate = np.asarray(self.learning_rate, dtype=float) * lr_scale
        self.learning_rate_const = float(self.learning_rate_const) * lr_scale   # what the LR log line reports
        models_logger.info(f'>>>> learning rate x {lr_scale:g} for this network (tied weights; peak '
                           f'{float(np.max(self.learning_rate)):.4g})')

    self.batch_size = batch_size
    self._init_loss_history()
    self.sym_kernels = bool(sym_kernels)
    self.symmetry_weight = float(symmetry_weight)

    # Loss history path will be set after netstr is determined (first save)
    # to include model name in the filename

    nimg = len(train_data)
    
    # Set crop size; should probably generalize to fix sizes that don't fit requirements
    n = 16
    base = 2
    L = max(round(224/(base**4)),1) * (base**4)

    # Validate provided tyx: ensure each element divisible by 8
    if tyx is not None:
        if not isinstance(tyx, tuple) or not all(isinstance(v, int) for v in tyx):
            raise ValueError(f'tyx must be a tuple of ints, got {tyx}')
        if any(v % 8 != 0 for v in tyx):
            old_tyx = tyx
            tyx = tuple(((v + 7) // 8) * 8 for v in tyx)
            core_logger.warning(f'Rounded up tyx from {old_tyx} to {tyx} to ensure divisibility by 8')
    else:
        # Default tyx assignment: divisible by 8
        if self.dim == 2:
            tyx = (L, L)
        else:
            tyx = (8 * n,) * self.dim
    
    # compute average cell diameter
    if do_rescale:
        if train_links is not None:
            core_logger.warning("""WARNING: rescaling not updated for multi-label objects. 
                                Check rescaling manually for the right diameter.""")
            
        _lazy_labels = len(train_labels) > 0 and isinstance(train_labels[0], (str, os.PathLike))
        if _lazy_labels:
            from ..io import imread as _imread
            _lbl_arrays = [_imread(p) for p in train_labels]
        else:
            _lbl_arrays = train_labels
        diam_train = np.array([core.diam.diameters(_lbl_arrays[k])
                               for k in range(len(_lbl_arrays))])
        diam_train[diam_train<5] = 5.
        if test_data is not None:
            diam_test = np.array([core.diam.diameters(test_labels[k])
                                  for k in range(len(test_labels))])
            diam_test[diam_test<5] = 5.
        scale_range = 1.5

        core_logger.info('>>>> median diameter set to = %d'%self.diam_mean)
    else:
        diam_train = np.ones(len(train_labels), np.float32)
        scale_range = 2.0

    _lazy_data = len(train_data) > 0 and isinstance(train_data[0], (str, os.PathLike))
    if _lazy_data:
        # Infer nchan from norm_params (one entry per channel per image)
        nchan = len(norm_params[0]) if norm_params else 1
    else:
        nchan = train_data[0].shape[0]
    core_logger.info('>>>> training network with %d channel input <<<<'%nchan)
    core_logger.info('>>>> LR: %0.5f, batch_size: %d, weight_decay: %0.5f'%(self.learning_rate_const, 
                                                                            self.batch_size, weight_decay))
    
    if test_data is not None:
        core_logger.info(f'>>>> ntrain = {nimg}, ntest = {len(test_data)}')
    else:
        core_logger.info(f'>>>> ntrain = {nimg}')
    
    # ------------------------------------------------------------------ #
    # ndtorch's kernels (a class swap of the layers: same modules, parameters, and state_dict), undone after training
    # ------------------------------------------------------------------ #
    self._ndtorch = _use_ndtorch(self, ndtorch)
    if self._ndtorch:
        _ndtorch_layers(self.net)
        models_logger.info('>>>> Training with ndtorch kernels (ndtorch=False for PyTorch\'s)')

    # ------------------------------------------------------------------ #
    # Optional: compile model with torch.compile (persists after training)
    # ------------------------------------------------------------------ #
    _per_epoch = nimg if nimg_per_epoch is None else min(nimg, nimg_per_epoch)
    steps = self.n_epochs * -(-_per_epoch // self.batch_size)
    cache_dir = _compile_cache_dir()
    # NVIDIA: memory order and compile as timed on this GPU (models/step_tuning.py), else by the fixed rules below
    if self.device.type == 'cuda' and self.dim in (2, 3):
        from . import step_tuning
        from ..core.fields import _inductor_compiles_for
        best = step_tuning.choose(self.net, (self.batch_size, nchan, *tyx), self.autocast, self.device, steps,
                                  channels_last=channels_last, compile=compile,
                                  can_compile=_inductor_compiles_for(self.device), measure=_ddp is None)
        if best is not None:
            compile, channels_last = best
    # before the optimizer exists, so its state (momentum buffers) takes the same order
    self.channels_last = _use_channels_last(self, channels_last)
    if self.channels_last:
        self.net.to(memory_format=_channels_last_format(self.dim))
        models_logger.info('>>>> channels-last training (NHWC / NDHWC activations and filters)')
    self._set_optimizer(self.learning_rate[0], momentum, weight_decay, SGD)
    self._set_criterion()

    compile = _use_compile(self, compile, steps)
    if compile:
        models_logger.info(
            '>>>> Compiling model with torch.compile. '
            'The first run with these settings takes up to a minute to start; the result is kept in %s. '
            'compile=False (--no-compile) switches it off.', cache_dir
        )
        # one fixed input size: a second size would make PyTorch rebuild the network for variable sizes, which runs slower
        self.net = torch.compile(self.net, dynamic=False)

    # ------------------------------------------------------------------ #
    # Auto-calibrate DataParallel: only engage if it helps at this config
    # ------------------------------------------------------------------ #
    # Skipped when the caller chose the GPUs (gpus=...), under DistributedDataParallel, and with cuda_graph
    # (DataParallel would disable the graphs; gpus=N is the multi-GPU path that keeps them).
    _unwrap_dp_after_training = False
    if getattr(self, 'n_gpu', 1) > 1 and _ddp is None and gpus is None and cuda_graph:
        models_logger.info('>>>> DataParallel auto-calibration skipped (cuda_graph); use gpus=N for multi-GPU training')
    elif getattr(self, 'n_gpu', 1) > 1 and _ddp is None and gpus is None and not isinstance(self.net, nn.DataParallel):
        models_logger.info(
            f'>>>> Calibrating DataParallel ({self.n_gpu} GPUs) at batch={batch_size}, tyx={tyx}...'
        )
        _calib_net = self.net._orig_mod if hasattr(self.net, '_orig_mod') else self.net
        use_dp, t1, tdp = _calibrate_data_parallel(
            _calib_net, batch_size, tyx, self.n_gpu, self.device
        )
        if use_dp:
            models_logger.info(
                f'>>>> DataParallel engaged: 1-GPU {t1:.1f}ms → {self.n_gpu}-GPU {tdp:.1f}ms per batch'
                f' ({t1/tdp:.2f}x speedup)'
            )
            self.net = nn.DataParallel(self.net, device_ids=_dp_device_ids(self.device, self.n_gpu))
            _unwrap_dp_after_training = True
        else:
            px = tyx[0] if tyx else 224
            be_batch = int(round(57 / (t1 / batch_size) * self.n_gpu / (self.n_gpu - 1)))
            models_logger.info(
                f'>>>> DataParallel skipped: 1-GPU {t1:.1f}ms < {self.n_gpu}-GPU {tdp:.1f}ms at '
                f'batch={batch_size}, tyx={tyx}. Break-even ≈ batch {be_batch}.'
            )

    # CUDA graphs for the step: a new cache per run, so each run may use its own input size
    self.cuda_graph = bool(cuda_graph)
    self._graphed_steps = None
    self._graphed_flows = None
    if self.cuda_graph:
        why_not = ('not on an NVIDIA GPU' if self.device.type != 'cuda' else
                   'DataParallel is engaged' if isinstance(self.net, nn.DataParallel) else
                   # anomaly detection (the CLI's --deterministic) synchronizes inside every backward,
                   # which a graph capture cannot do
                   'autograd anomaly detection is on' if torch.is_anomaly_enabled() else None)
        if why_not:
            models_logger.warning(f'>>>> cuda_graph ignored: {why_not}')
            self.cuda_graph = False
        else:
            if SGD:
                # fused SGD with a tensor learning rate, so the update is captured too (_GraphedStep)
                self._set_optimizer(self.learning_rate[0], momentum, weight_decay, SGD, fused=True)
            self._graphed_steps = _GraphedStep(self)

    # DistributedDataParallel: after compile and after the optimizer (DDP adds no parameters); its constructor
    # broadcasts rank 0's weights, so every rank starts from the same network
    if _ddp is not None:
        _stream = None
        if self._graphed_steps is not None:
            with torch.cuda.device(self.device):
                _stream = self._graphed_steps._side()
        self.net = _wrap_ddp(self, _stream)
        if self._graphed_steps is not None:
            self._graphed_steps.warmup = _GraphedStep.DDP_WARMUP
            self._graphed_steps.allreduce_in_graph = os.environ.get('OMNIPOSE_DDP_GRAPH', 'full') != 'eager_allreduce'
            models_logger.info('>>>> CUDA graph with DDP: ' + ('whole step captured (all-reduce and update included)'
                               if self._graphed_steps.allreduce_in_graph else
                               'forward and backward captured, all-reduce and update eager'))

    # Batched GPU augmentation in the main process (transforms.augment_gpu); workers only fetch arrays
    self._gpu_augment = None
    if gpu_augment is None:      # default: on for the graph route on a GPU
        gpu_augment = bool(graph_aug) and self.device.type in ('cuda', 'mps')
        if gpu_augment:
            from ..transforms.augment_gpu import _simplex_batched
            try:
                _simplex_batched()
            except ImportError as exc:
                models_logger.warning(f'>>>> batched GPU augmentation is off, crops are augmented one by one: {exc}')
                gpu_augment = False
    gpu_augment = bool(gpu_augment)
    if gpu_augment:
        if self.device.type not in ('cuda', 'mps'):
            models_logger.warning('>>>> gpu_augment ignored: not on a GPU')
            gpu_augment = False

    t0 = time.time()
    toc = t0
    lsum, nsum = 0, 0

    _train_log = None
    if save_path is not None:
        _, file_label = os.path.split(save_path)
        file_path = os.path.join(save_path, 'models/')
        check_dir(file_path)
        if netstr is None:
            netstr = '{}_{}_{}'.format(self.net_type, file_label, d.strftime("%Y_%m_%d_%H_%M_%S.%f"))
        try:
            if _ddp is not None:
                _train_net_locals['world_size'] = world
            _header = dict(arguments=_train_net_locals, netstr=netstr,
                           model=dict(nclasses=getattr(self, 'nclasses', None), nchan=getattr(self, 'nchan', None),
                                      dim=getattr(self, 'dim', None), net_type=getattr(self, 'net_type', None),
                                      symmetry_weight=getattr(self, 'symmetry_weight', None),
                                      device=str(self.device), n_train=nimg),
                           provenance=run_metadata.capture_provenance(__file__))
            _train_log = _TrainLog(os.path.join(file_path, f'{netstr}_train.log'), _header,
                                   [core_logger, models_logger])
        except Exception as _exc:  # noqa: BLE001 - a log must never stop training
            core_logger.warning(f'Could not open the training log: {_exc}')
    elif is_main:
        core_logger.warning('WARNING: no save_path given, model not saving')

    ksave = 0
    rsc = 1.0 # initialize, redefiled below

    # cannot train with mkldnn
    self.net.mkldnn = False

    # Log nimg_per_epoch (DataLoader handles shuffling via CyclingRandomBatchSampler)
    if nimg_per_epoch is None or nimg > nimg_per_epoch:
        nimg_per_epoch = nimg
    core_logger.info(f'>>>> nimg_per_epoch = {nimg_per_epoch}')
            
    if self.autocast:
        self.scaler = GradScaler(self.device.type)
        self._overflows = self._skipped_in_a_row = 0
    
    # DataLoader returns raw augmented arrays; flows are always computed on GPU in the training loop.
    kwargs = {'do_rescale': do_rescale,
              'diam_train': diam_train if do_rescale else None,
              'diam_mean': self.diam_mean,
              'tyx': tyx,
              'scale_range': scale_range,
              'omni': self.omni,
              'dim': self.dim,
              'nchan': self.nchan,
              'nclasses': self.nclasses,
              'device': self.device,
              'affinity_field': affinity_field,
              'graph_aug': bool(graph_aug),      # augment the affinity graph instead of labels (core/affinity_warp.py)
              'graph_clean': graph_clean,        # spurs of the warped graph: "complete" | "blocks" | "support" | "none" | "redecide" | "fg" | "graph"
              'graph_interp': graph_interp,      # graph resampling: "vote" | "nearest"
              'allow_blank_masks': allow_blank_masks,
              'timing': timing,
             }
    if gpu_augment:
        kwargs['raw_fetch'] = True     # __getitem__ returns raw arrays (or only indices); see augment_gpu

    if num_workers > 0:
        # spawn is CUDA-safe; fork can deadlock when CUDA is initialized
        torch.multiprocessing.set_start_method('spawn', force=True)

    # Lazy mode: train_data / train_labels are file path lists.
    # Workers load + normalize on demand — zero main-process RAM for image data.
    _lazy = norm_params is not None or (
        len(train_data) > 0 and isinstance(train_data[0], (str, os.PathLike))
    )

    _test_loss = None
    if test_data is not None and is_main:
        _test_loss = _TestLoss(self, test_data, test_labels, test_links, batch_size,
                               dict(kwargs, diam_train=diam_test if do_rescale else None))

    _shm_pools = []
    if _lazy:
        # Pass paths + precomputed norm params; workers do the rest.
        kwargs['image_paths'] = list(train_data)
        kwargs['label_paths'] = list(train_labels)
        kwargs['norm_params'] = norm_params
        kwargs['_channel_axis'] = channel_axis
        # train_set still needs a length; pass empty lists as data placeholders.
        _data_placeholder = [None] * len(train_data)
        _labels_placeholder = [None] * len(train_labels)
        training_set = data.train.train_set(_data_placeholder, _labels_placeholder, train_links, **kwargs)
        core_logger.info(f'>>>> Lazy loading: {len(train_data)} image files, zero main-process RAM.')
    elif num_workers > 0:
        # Eager arrays, multi-worker: pack into shared memory pools.
        # Uses only 2 file descriptors total; spawn workers attach by name.
        from ..data.train import _ShmPool
        data_pool = _ShmPool(train_data)
        label_pool = _ShmPool(train_labels)
        _shm_pools = [data_pool, label_pool]
        kwargs['data_pool'] = data_pool
        kwargs['label_pool'] = label_pool
        total_mb = (data_pool._shm.size + label_pool._shm.size) / 1024**2
        core_logger.info(f'>>>> Shared memory: {len(train_data)} images packed into 2 segments ({total_mb:.1f} MB, zero-copy).')
        training_set = data.train.train_set(train_data, train_labels, train_links, **kwargs)
    else:
        training_set = data.train.train_set(train_data, train_labels, train_links, **kwargs)

    core_logger.info(">>>> Using torch dataloader with {} worker(s). Flows computed on GPU in main process.".format(num_workers))

    # CyclingRandomBatchSampler pre-generates all indices using np.random.seed(0)
    # to match the omnipose manual batching path when num_workers=0
    batch_sampler = data.train.CyclingRandomBatchSampler(
        training_set,
        batch_size=batch_size,
        n_epochs=n_epochs,
        nimg_per_epoch=nimg_per_epoch,
        # cuda_graph: every batch full, so one graph serves the whole run (an epoch's smaller last batch would
        # add a second graph plus eager warm-up steps, which in 3D can need more memory than eager training)
        # Same with compile, where a smaller last batch would mean a second compile.
        full_batches=self.cuda_graph or bool(compile),
        rank=rank, world_size=world,      # multi-GPU: this rank's disjoint shard of every step (always full)
    )
    params = dict(
        batch_sampler=batch_sampler,
        collate_fn=training_set.collate_fn,
        num_workers=num_workers,
        pin_memory=num_workers > 0,
        persistent_workers=num_workers > 0,
        worker_init_fn=training_set.worker_init_fn,
    )
    if num_workers > 0:
        params["prefetch_factor"] = 8

    train_loader = torch.utils.data.DataLoader(training_set, **params)
    # with cuda_graph, the flow labels are computed by a CUDA graph too (data.train._GraphedFlows)
    self._graphed_flows = data.train._GraphedFlows(training_set) if self.cuda_graph else None
    if gpu_augment:
        from ..transforms.augment_gpu import BatchedAugment
        self._gpu_augment = BatchedAugment(training_set, self.device)

    steps_per_epoch = len(batch_sampler)
    loader_iter = iter(train_loader)

    # for debugging
    current_time = datetime.datetime.now()
    formatted_time = current_time.strftime('%H:%M:%S')
    core_logger.info('>>>> Start time: {}'.format(formatted_time))
    
    de = 1 # epoch print interval
    epoch0 = 0
    epochtime = np.zeros(self.n_epochs)

    try:
        for epoch in range(self.n_epochs):
            self.epoch = epoch
            if SGD:
                self._set_learning_rate(self.learning_rate[epoch])

            datatime = []
            steptime = []
            term_sums = {}    # per-epoch sums of each raw loss term, kept on the device (no per-step sync)
            t_epoch = time.time()

            # reproducible batches - match omnipose manual path (core.py line 1312)
            np.random.seed(epoch if rank == 0 else [epoch, rank])
            torch.manual_seed(epoch + 1000003 * rank)   # seeds torch augmentation path (distinct per GPU)

            inds = []
            for batch_idx in range(steps_per_epoch):
                # imgi: GPU tensor (num_workers=0) or numpy (num_workers>0 CPU aug path)
                # masks: always numpy (needed by concatenate_labels in masks_to_flows_batch)
                imgi, masks, links_batch, batch_inds = next(loader_iter)
                if self._gpu_augment is not None:     # gpu_augment: augment here, on the GPU, before the flows
                    imgi, masks = self._gpu_augment(batch_inds, imgi, masks)
                inds += batch_inds
                nbatch = len(imgi)
                tic = time.time()
                dt = tic - toc
                toc = tic
                datatime += [dt]
                if timing:
                    print('\t Dataloading time: {:.2f}'.format(dt))
                flows_fn = self._graphed_flows or training_set.compute_flows_gpu
                batch_data, batch_labels = flows_fn(
                    imgi, masks, links_batch, self.device)

                # update
                train_loss = self._train_step(batch_data, batch_labels, symmetry_weight=self.symmetry_weight)

                # log
                dt = time.time()-tic
                steptime += [dt]
                if timing:
                    print('\t Step time: {:.2f}, batch size {}'.format(dt,nbatch))
                    print('batch inds', batch_inds)

                if train_loss is not None:      # None: skipped, see _repeat_in_full_precision
                    lsum += train_loss
                    nsum += 1
                for _k, _v in (getattr(self, '_last_raw_losses', None) or {}).items():
                    term_sums[_k] = term_sums.get(_k, 0.0) + _v

            # print('inds',sorted(inds), np.unique(np.diff(np.array(sorted(inds)))))
            tic = time.time()
            epochtime[epoch] = tic
            if epoch % de == 0:
                core_logger.info(
                    ("Train epoch: {} | "
                    "Time: {:.2f}min | "
                    "last epoch: {:.2f}s | "
                     # "batch size: {} | "
                    "<sec/epoch>: {:.2f}s | "
                    "<sec/batch>: {:.2f}s | "
                    "<Last batch Loss>: {:.6f} | "
                    "<Epoch Loss>: {:.6f}").
                    strip().
                    format(epoch, # epoch index
                           (tic-t0) / 60, # absolute time spent in minutes
                           0 if epoch==epoch0 else (tic-toc) / (epoch-epoch0), # time spent in this epoch
                           # nbatch,
                           # (tic-t0) / (epoch+1), # average time per epoch
                           0 if epoch==epoch0 else (
                               np.mean(np.diff(epochtime[max(0,epoch-3):max(1,epoch)]))
                               if len(epochtime[max(0,epoch-3):max(1,epoch)]) > 1 else 0.0
                           ),
                           np.mean(datatime[-3:]) if datatime else 0.0, # average time spent loading fata for last 3 epochs
                           train_loss, #/batch_size, # average loss over this batch
                           lsum/nsum) # average loss over this epoch
                )
            epoch0 = epoch
            toc = time.time() # end of batch

            # Compute and log epoch-level loss: one history entry and one log line per epoch, with the
            # mean of every loss term (the history used to keep every batch, which grew without bound)
            if _ddp is not None:      # global epoch loss and terms; BatchNorm running statistics averaged
                lsum, term_sums = _ddp_epoch_sync(self, lsum, term_sums)
            epoch_avg_loss = float(lsum / nsum) if nsum > 0 else 0.0
            term_means = {k: float(v) / max(nsum, 1) for k, v in term_sums.items()}
            self._last_raw_losses = term_means
            self._log_loss(epoch, nsum, epoch_avg_loss, epoch_avg_loss)
            if _test_loss is not None and (epoch % max(1, test_every) == 0 or epoch == self.n_epochs - 1):
                test_loss = _test_loss()
                self.loss_history['test_epoch'].append(epoch)
                self.loss_history['test_loss'].append(test_loss)
                term_means = dict(term_means, test_loss=test_loss)      # one more value in the epoch's log line
                core_logger.info(f'Test epoch: {epoch} | <Test Loss>: {test_loss:.6f} | <Epoch Loss>: {epoch_avg_loss:.6f}')
                toc = time.time()
            if _train_log is not None:
                _train_log.epoch(epoch, self.n_epochs, float(self.learning_rate[epoch]), epoch_avg_loss,
                                 term_means, time.time() - t_epoch)

            lsum, nsum = 0, 0

            if save_path is not None:
                in_final = (self.n_epochs-epoch)<10
                if netstr is None:
                    netstr =  '{}_{}_{}'.format(self.net_type, file_label,
                                                   d.strftime("%Y_%m_%d_%H_%M_%S.%f"))
                # Set loss history path once netstr is known (user-provided or generated)
                if self._loss_history_path is None:
                    self._loss_history_path = os.path.join(save_path, f'{netstr}_loss_history.json')
                    self._run_json_path = run_metadata.run_json_path_for(self._loss_history_path)
                    # Write initial run.json (status=running) now that all params are resolved
                    run_payload = run_metadata.capture_run_metadata(
                        self, _bare_net(self.net), _train_net_locals,
                        train_data, train_labels,
                        test_data, test_labels,
                        save_path=save_path, netstr=netstr,
                        name=getattr(self, '_run_name', None),
                        sweep=getattr(self, '_run_sweep', None),
                        tags=getattr(self, '_run_tags', None),
                        notes=getattr(self, '_run_notes', None),
                    )
                    run_metadata.write_run_json(self._run_json_path, run_payload)

                base = netstr+'{}'
                if epoch==self.n_epochs-1 or epoch%save_every==0 or in_final:

                    suffixes = ['']
                    if save_each or in_final:
                        # I will want to add a toggle for this
                        suffixes+=['_epoch_'+str(epoch)]

                    for s in suffixes:
                        file_name = base.format(s)

                        file_name = os.path.join(file_path, file_name)
                        ksave += 1
                        core_logger.info(f'saving network parameters to file://{file_name}')

                        _bare_net(self.net).save_model(file_name)

                    # Save loss history alongside model checkpoint (survives crashes)
                    if self._loss_history_path is not None:
                        self._save_loss_history(self._loss_history_path)

            else:
                file_name = save_path

            # Optional per-epoch hook (validation during training, external
            # checkpointing). Set model._epoch_callback = fn(model, epoch).
            _epoch_cb = getattr(self, '_epoch_callback', None)
            if _epoch_cb is not None and is_main:
                _ddp_net, self.net = self.net, _bare_net(self.net) if _ddp is not None else self.net
                try:          # the callback sees the plain network (DDP lacks its attributes, e.g. save_model)
                    _epoch_cb(self, epoch)
                finally:
                    self.net = _ddp_net

        if _ddp is not None:
            self.ddp_param_drift = _ddp_param_drift(self)
            if self.ddp_param_drift > 0:
                models_logger.warning(f'>>>> ranks out of sync after training: max parameter difference '
                                      f'{self.ddp_param_drift:.3g}')
            elif is_main:
                models_logger.info('>>>> DDP ranks in sync after training (identical parameters)')

    finally:
        # Runs on both normal exit and exception — ensures workers and shm are always released.
        self.net.mkldnn = False

        if _train_log is not None:
            _train_log.close('failed' if sys.exc_info()[0] is not None else 'completed')

        if self._loss_history_path is not None:
            self._save_loss_history(self._loss_history_path)

        # Finalize run.json: stamp status + duration + summary
        if getattr(self, '_run_json_path', None) is not None:
            exc_info = sys.exc_info()
            status = 'failed' if exc_info[0] is not None else 'completed'
            try:
                run_metadata.mark_run_finished(
                    self._run_json_path,
                    self.loss_history if hasattr(self, 'loss_history') else {},
                    status=status,
                )
            except Exception as _exc:  # noqa: BLE001 — don't mask training error
                core_logger.warning(f'Failed to finalize run.json: {_exc}')

        # Delete DataLoader and iterator first so workers stop touching shm before we unlink.
        try:
            del train_loader
        except Exception:
            pass
        try:
            del loader_iter
        except Exception:
            pass
        import gc
        gc.collect()

        for pool in _shm_pools:
            pool.close()
        for pool in _shm_pools:
            pool.unlink()

        # Release the CUDA graphs on every exit, including a failed run. The parameters' .grad tensors still
        # point into the graph pool, so drop them first, or the pool's memory stays allocated.
        if self._graphed_steps is not None and getattr(self, 'optimizer', None) is not None:
            self.optimizer.zero_grad(set_to_none=True)
        self._graphed_steps = None     # frees the graphs' memory pools
        self._graphed_flows = None
        self.cuda_graph = False
        self._gpu_augment = None       # frees the GPU source cache
        if self._ndtorch:
            _ndtorch_layers(self.net, undo=True)
            self._ndtorch = False
        if isinstance(self.net, nn.parallel.DistributedDataParallel):
            self.net = self.net.module     # eval and save use the plain network
        if getattr(self, 'channels_last', False):
            self.net.to(memory_format=torch.contiguous_format)    # eval and saved weights: channels-first
            self.channels_last = False

    # Unwrap DataParallel so eval/save use the plain net

    if _unwrap_dp_after_training:
        self.net = self.net.module
        models_logger.info('>>>> DataParallel unwrapped after training.')

    # Unwrap torch.compile after training. Eval sees variable image sizes
    # which would trigger ~60s recompilations per unique shape — not worth it
    # for typical usage. Users who want compiled eval can re-wrap manually:
    #   model.net = torch.compile(model.net)
    if compile and hasattr(self.net, '_orig_mod'):
        self.net = self.net._orig_mod
        models_logger.info('>>>> torch.compile unwrapped after training (eval uses eager).')

    return file_name
