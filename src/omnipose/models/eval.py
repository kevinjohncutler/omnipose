"""OmniModel.eval: run the network on images and reconstruct masks."""
from .imports import *

import inspect

_IMAGE_EXTS = {'.tif', '.tiff', '.png', '.jpg', '.jpeg', '.bmp', '.npy', '.npz', '.czi'}


def eval(self, x, batch_size=8, channels=None, channel_axis=None,
         z_axis=None, normalize=True, invert=False,
         rescale_factor=None, diameter=None, do_3D=False, anisotropy=None, net_avg=True,
         augment=False, tile=False, tile_overlap=0.1, bsize=224, num_workers=8,
         loader_batch_size=1, # for torch dataloader (also used as max_batch_size for iter_batches)
         batch_mode='auto',  # for iter_batches: 'auto', 'group', 'pad', 'single'
         resample=True, show_progress=True,
         compute_masks=True, stitch_threshold=0.0,
         omni=True, calc_trace=False, verbose=False, transparency=False,
         loop_run=False, model_loaded=False, cuda_graph=False, autocast=False, cudnn_benchmark=False,
         net_output=None, return_net_output=False, **kwargs):
    """Segment images: run the network and reconstruct masks.

        Method of OmniModel: call it as ``model.eval(...)``. Segments a list of images x, or a 4D array - Z x nchan x Y x X.

        Keyword arguments that are not listed under Parameters go to ``core.compute_masks``; the most used are
        listed under Other Parameters. eval warns about and ignores any keyword that no downstream function accepts.

        Parameters
        ----------
        x : list or array of images, or a path
            can be list of 2D/3D/4D images, or array of 2D/3D/4D images; also a path to one image file, a path to a
            folder (every image file in it is used, sorted by name), or a torch Dataset

        batch_size : int, default 8
            number of tiles to run simultaneously on the GPU, used with tile=True or do_3D=True
            (can make smaller or bigger depending on GPU memory usage)

        channels : list, optional
            list of channels, either of length 2 or of length number of images by 2.
            First element of list is the channel to segment (0=grayscale, 1=red, 2=green, 3=blue).
            Second element of list is the optional nuclear channel (0=none, 1=red, 2=green, 3=blue).
            For instance, to segment grayscale images, input [0,0]. To segment images with cells
            in green and nuclei in blue, input [2,3]. To segment one grayscale image and one
            image with cells in green and nuclei in blue, input [[0,0], [2,3]].

        channel_axis : int, optional
            if None, channels dimension is attempted to be automatically determined

        z_axis : int, optional
            if None, z dimension is attempted to be automatically determined

        normalize : bool, default True
            normalize data so 0.0=0.01st percentile and 1.0=99.99th percentile of image intensities in each channel

        invert : bool, default False
            invert image pixel intensity before running network

        rescale_factor : float, optional
            resize factor for each image, if None, set to 1.0
            NOTE: the legacy kwarg `rescale` is no longer accepted (it is ignored with a warning); use `rescale_factor`.

        diameter : float, optional
            diameter for each image (only used if rescale_factor is None),
            if diameter is None, set to diam_mean

        do_3D : bool, default False
            set to True to run 3D segmentation on 4D image input

        anisotropy : float, optional
            for 3D segmentation, optional rescaling factor (e.g. set to 2.0 if Z is sampled half as dense as X or Y)

        net_avg : bool, default True
            runs the 4 built-in networks and averages them if True, runs one network if False

        augment : bool, default False
            tiles image with overlapping tiles and flips overlapped regions to augment. Without do_3D it has
            no effect unless tile=True, and augment=True with tile=True currently raises an error

        tile : bool, default False
            tiles image to ensure GPU/CPU memory usage limited (recommended)

        tile_overlap : float, default 0.1
            fraction of overlap of tiles when computing flows

        bsize : int, default 224
            tile size in pixels, used when tile=True

        num_workers : int, default 8
            not used

        loader_batch_size : int, default 1
            number of images to run through the network at once

        batch_mode : str, default 'auto'
            how images of different shapes are batched: ``'auto'``, ``'group'`` (images of the same shape together),
            ``'pad'`` (pad all images to one shape), or ``'single'`` (one image at a time)

        resample : bool, default True
            run dynamics at original image size (will be slower but create more accurate boundaries); if False, the
            dynamics run at the rescaled size, and the masks are returned at that size

        compute_masks : bool, default True
            Whether or not to compute dynamics and return masks.

        show_progress : bool, default True
            show a progress bar

        stitch_threshold : float, default 0.0
            if stitch_threshold>0.0 and not do_3D, masks are stitched in 3D to return volume segmentation

        omni : bool, default True
            use omnipose mask reconstruction features

        calc_trace : bool, default False
            calculate pixel traces and return as part of the flow

        verbose : bool, default False
            turn on additional output to logs for debugging

        transparency : bool, default False
            modulate flow opacity by magnitude instead of brightness (can use flows on any color background)

        loop_run : bool, default False
            internal variable for determining if model has been loaded, stops model loading in loop over images

        model_loaded : bool, default False
            internal variable for determining if model has been loaded, used by the command-line runner (``cli/runner.py``)

        cuda_graph : bool, default False
            replay the network forward from a CUDA graph, one per input shape (NVIDIA GPUs, untiled
            evaluation): a shape runs eagerly the first time and is captured the second time it is seen.
            Same kernels in the same order, so outputs are bit-identical to eager. Pays off only where the
            forward is launch-bound (small images, fast GPUs); each captured shape keeps its own activation
            memory.

        cudnn_benchmark : bool, default False
            let cuDNN time its deterministic algorithms for each new input shape and keep the fastest
            (torch.backends.cudnn.benchmark during the forward; cudnn.deterministic stays on). Identical masks
            on every test image, 5 to 30% faster forward, but the first call at each shape pays the timing,
            and the chosen algorithm (and so the last bits of the network output) can differ between runs.

        autocast : bool, str, or torch.dtype, default False
            run the network forward under mixed precision (True or ``'bf16'`` = bfloat16; ``'fp16'`` = float16).
            On an RTX 5060 Ti bfloat16 cut eval time by 26% (2D) and 48% (3D), but the masks change (3D
            agreement with fp32: Jaccard index 0.82 at IoU 0.8), and float16 overflowed to NaN in
            bact_phase_omni and gave no masks with plant_omni.

        return_net_output : bool, default False
            also return the network output of every image as ``result.net_output``: a list of
            ``(nclasses, *spatial)`` tensors on the model device, unpadded and resampled, i.e. exactly what
            mask reconstruction reads. An attribute only, so ``masks, flows = result`` still unpacks.

        net_output : list of tensors or arrays, optional
            a previous call's ``result.net_output``: skip image preprocessing and the network and
            reconstruct masks from these outputs (x then only has to have the same number of images).
            Masks are bit-identical to a full call with the same image and model, so a sweep over
            mask_threshold (or other reconstruction settings) runs the network once. Not with do_3D.

        Other Parameters
        ----------------
        interp : bool, default True
            interpolate the flow between pixels during the dynamics; in 2D this applies only with suppress=False

        flow_threshold : float, default 0.4
            flow error threshold (all cells with errors below threshold are kept) (not used for 3D)

        mask_threshold : float, default 0.0
            all pixels with value above threshold kept for masks, decrease to find more and larger masks

        min_size : int, default 15
            minimum number of pixels per mask, can turn off with -1

        Returns
        -------
        result : Result
            Unpacks as ``masks, flows`` and has these attributes:

            - ``masks``: ndarray, or single 3D array (if do_3D=True): labeled image, where 0=no masks; 1,2,...=mask labels
            - ``flows``: list of Result objects, one per image, with the attributes listed below
            - ``net_output``: only with return_net_output=True

            Attributes of each entry of ``flows``:

            - ``rgb``: 8-bit RGB phase plot of flow field
            - ``dP``: flows at each pixel
            - ``dist``: distance field
            - ``p``: final pixel locations after Euler integration
            - ``bd``: boundary output
            - ``traces``: pixel traces (nonempty when calc_trace=True)
            - ``affinity``: affinity values (with do_3D=True, the boundary map)
            - ``bounds``: boundary map (not set with do_3D=True)
    """
    # --- Route kwargs to downstream functions ---
    base_args = base_kwargs(locals(), exclude={"self", "x", "kwargs"})
    _route_targets = [core.compute_masks, core.steps_batch, core._get_affinity_torch]
    mask_kwargs, *_ = split_kwargs(_route_targets, base_args, strict=False)
    mask_threshold   = mask_kwargs.get("mask_threshold", 0.0)

    # A kwarg no route target names is silently dropped by split_kwargs, so a
    # misspelled or renamed parameter becomes a control that does nothing
    # (e.g. cellpose's cellprob_threshold is mask_threshold here). Warn.
    if kwargs:
        _accepted = {name for fn in _route_targets
                     for name in inspect.signature(fn).parameters}
        _unknown = sorted(set(kwargs) - _accepted)
        if _unknown:
            models_logger.warning(
                f'eval() ignoring unrecognized keyword argument(s): {_unknown} '
                '(no downstream function accepts them; note cellprob_threshold '
                'is called mask_threshold in omnipose)')

    # --- Normalise x: string → list of paths ---
    if isinstance(x, str):
        p = Path(x)
        x = sorted(str(f) for f in p.iterdir() if f.suffix.lower() in _IMAGE_EXTS) if p.is_dir() else [x]

    # --- Color image: channels last. As an array of 2D images it would be read as one image per row. ---
    if (isinstance(x, np.ndarray) and channel_axis is None and z_axis is None and self.dim == 2 and not do_3D
            and x.ndim == 3 and x.shape[-1] in (3, 4) and min(x.shape[:2]) > 4):
        x, channel_axis = x[..., :3], -1                          # without the alpha channel
        channels = [0, 0] if channels is None else channels       # [0, 0]: average to gray

    # --- Detect input form ---
    is_dataset = isinstance(x, torch.utils.data.Dataset)
    is_image = is_stack = False
    correct_shape = True  # safe default; tightened below for numpy inputs

    if isinstance(x, np.ndarray) or (isinstance(x, list) and x and not isinstance(x[0], str)):
        is_grey   = channels is None or np.sum(channels) == 0
        slice_ndim = self.dim + do_3D + ((self.nchan > 1 and not is_grey) or channel_axis is not None)
        if isinstance(x, np.ndarray):
            dim_diff = x.ndim - slice_ndim
            is_image, is_stack = dim_diff == 0, dim_diff == 1
            correct_shape = dim_diff in (0, 1)
        else:
            correct_shape = all(x[i].squeeze().ndim == slice_ndim for i in range(len(x)))

    if not (is_image or is_stack or is_dataset or isinstance(x, list) or loop_run):
        models_logger.warning('input images must be a list of images, array of images, or dataloader')
    elif not correct_shape:
        models_logger.warning('input images do not match the expected number of dimensions ({}) '
                              'and channels ({}) of model.'.format(self.dim, self.nchan))

    if verbose:
        models_logger.info('Evaluating with flow_threshold %0.2f, mask_threshold %0.2f'
                           % (mask_kwargs.get("flow_threshold", 0.4), mask_threshold))
        if omni:
            models_logger.info(f'using omni model, cluster {mask_kwargs.get("cluster", False)}')

    # --- Model loading and rescale_factor ---
    if not model_loaded and isinstance(self.pretrained_model, list) and not net_avg and not loop_run:
        net = self.net.module if isinstance(self.net, nn.DataParallel) else self.net
        if verbose:
            models_logger.info('network initialized.')
        net.load_model(self.pretrained_model[0], cpu=(not self.gpu))

    self.batch_size = batch_size
    if rescale_factor is None:
        rescale_factor = self.diam_mean / diameter if (diameter is not None and diameter > 0) else 1.0

    # --- Precompute invariant compute_masks kwargs; bd and dim vary per call ---
    _mask_kw = dict(mask_kwargs)
    for _k in ("bd", "p", "coords", "iscell", "affinity_graph"):
        _mask_kw.pop(_k, None)
    if _mask_kw.get("rescale_factor") is None: _mask_kw["rescale_factor"] = 1.0
    if _mask_kw.get("min_size")       is None: _mask_kw["min_size"]       = 15
    if _mask_kw.get("flow_factor")    is None: _mask_kw["flow_factor"]    = 1.0   # >1 amplifies 3D flows; see core.compute_masks
    if _mask_kw.get("min_depth")      is None: _mask_kw["min_depth"]      = 1.5  # 0 = off; see core.compute_masks
    _mask_kw.setdefault("max_size", None)
    _mask_kw.setdefault("interp", True)
    _mask_kw.setdefault("cluster", False)
    _mask_kw.setdefault("suppress", None)
    _mask_kw.setdefault("affinity_seg", False)
    _mask_kw.setdefault("despur", False)
    _mask_kw.update(use_gpu=self.gpu, device=self.device, nclasses=self.nclasses)

    def _mask_base(dim, bd):
        return {**_mask_kw, "dim": dim, "bd": bd}

    # --- Flatten all non-dataset inputs to a plain list ---
    if not is_dataset:
        if is_image:
            x_list = [x]
        elif is_stack:
            x_list = [x[i] for i in range(x.shape[0])]
        else:
            x_list = list(x)

        if not x_list:
            return Result(masks=np.array([]), flows=[])

    # ------------------------------------------------------------------ #
    # do_3D: run 2D model on three orthogonal planes and combine results.
    # ------------------------------------------------------------------ #
    if do_3D and (net_output is not None or return_net_output):
        raise NotImplementedError('net_output / return_net_output are not supported with do_3D')
    if do_3D:
        dist3d, dP3d, bd3d, masks3d, p3d, tr3d, aff3d, rgb3d = [], [], [], [], [], [], [], []

        for raw in x_list:
            img = imread(raw) if isinstance(raw, str) else raw
            img = transforms.convert_image(img, channels,
                                           channel_axis=channel_axis, z_axis=z_axis,
                                           do_3D=True, normalize=False, invert=False,
                                           nchan=self.nchan, dim=self.dim, omni=omni)
            if normalize or invert:
                img = transforms.normalize_img(img, invert=invert, omni=omni)

            yf, _ = self._run_3D(img, rsz=rescale_factor, anisotropy=anisotropy,
                                  net_avg=net_avg, augment=augment, tile=tile,
                                  tile_overlap=tile_overlap, normalize=False)  # normalized above

            cellprob_i = np.sum([yf[k][self.dim] for k in range(3)], axis=0) / 3
            bd_i = (np.sum([yf[k][self.dim + 1] for k in range(3)], axis=0) / 3
                    if self.nclasses == self.dim + 2 else np.zeros_like(cellprob_i))
            dP_i = np.stack((yf[1][0] + yf[2][0],   # dZ
                             yf[0][0] + yf[2][1],    # dY
                             yf[0][1] + yf[1][1]),   # dX
                            axis=0)
            if omni:
                dP_i = np.stack([gaussian_filter(dP_i[a], sigma=1.5) for a in range(3)]) / 2
                bd_i      = gaussian_filter(bd_i,      sigma=1.5)
                cellprob_i = gaussian_filter(cellprob_i, sigma=1.5)

            rgb3d.append(plot.rgb_flow(dP_i[:2], transparency=transparency))
            dP3d.append(dP_i); dist3d.append(cellprob_i); bd3d.append(bd_i)

            if compute_masks:
                out = core.compute_masks(dP_i, cellprob_i, **_mask_base(dim=3, bd=bd_i))
                masks3d.append(out[0]); p3d.append(out[1]); tr3d.append(out[2])
                aff3d.append(out[3])
            else:
                masks3d.append(np.zeros(img.shape[:3], int))
                p3d.append([]); tr3d.append([]); aff3d.append([])

        flows = [Result(rgb=t[0], dP=t[1], dist=t[2], p=t[3], bd=t[4], traces=t[5], affinity=t[6]) for t in zip(rgb3d, dP3d, dist3d, p3d, bd3d, tr3d, aff3d)]
        return Result(masks=np.array(masks3d), flows=flows)

    # --- Wrap raw inputs into EvalSet (not needed when the network outputs are given) ---
    if net_output is not None:
        if len(net_output) != (len(x) if is_dataset else len(x_list)):
            raise ValueError(f'net_output has {len(net_output)} entries for '
                             f'{len(x) if is_dataset else len(x_list)} images')
    elif not is_dataset:
        def _channels_for(i):
            if channels is None:
                return None
            if (not isinstance(channels[0], (int, np.integer))
                    and len(channels) == len(x_list)
                    and isinstance(channels[i], (list, np.ndarray))
                    and len(channels[i]) == 2):
                return channels[i]
            return channels

        converted = []
        for i, raw in enumerate(x_list):
            img = imread(raw) if isinstance(raw, str) else raw
            picture = img.ndim == 3 and channel_axis is None and img.shape[-1] in (3, 4) and min(img.shape[:2]) > 4
            if self.dim == 3 and (sum(n > 1 for n in img.shape) < 3 or picture):
                raise ValueError(f'This is a 3D model and needs a volume, but the image has the shape {tuple(img.shape)}. '
                                 'For 2D images, use a 2D model such as bact_phase_omni or cyto2_omni.')
            img = transforms.convert_image(img, _channels_for(i),
                                           channel_axis=channel_axis, z_axis=z_axis,
                                           do_3D=False, normalize=False, invert=False,
                                           nchan=self.nchan, dim=self.dim, omni=omni)
            # Normalize before EvalSet pads the image: percentiles taken over the
            # reflect padding differ (3D example: the input came out scaled by 0.966).
            if normalize or invert:
                img = transforms.normalize_img(img if img.ndim > self.dim else img[..., None],
                                               axis=-1, invert=invert, omni=omni)
            # Ensure (C, *spatial) for EvalSet
            img = img[np.newaxis] if img.ndim == self.dim else np.moveaxis(img, -1, 0)
            converted.append(img)

        x = EvalSet(converted, dim=self.dim, normalize=False, invert=False,
                    rescale_factor=rescale_factor, channel_axis=1,
                    batch_mode=batch_mode, max_batch_size=loader_batch_size,
                    tile=tile)
    elif is_dataset:
        # User-passed dataset — update config and rebuild plan
        x.tile           = tile
        x.normalize      = False
        x.invert         = False
        x.rescale_factor = rescale_factor
        x.batch_mode     = x._resolve_batch_mode(batch_mode)
        x.max_batch_size = loader_batch_size
        x._build_batch_plan()

    # --- Unified inference loop ---
    def _safe_array(lst):
        try:
            return np.array(lst)
        except ValueError:            # inhomogeneous shapes — return object array
            arr = np.empty(len(lst), dtype=object)
            arr[:] = lst
            return arr

    dist, dP, bd, masks, bounds, p, tr, affinity, flow_RGB = [], [], [], [], [], [], [], [], []

    def _network_outputs():
        """Yield (yf_list, inds): per-image network outputs (nclasses, *spatial) on the device,
        unpadded and resampled to the native shape, and their image indices."""
        if net_output is not None:
            # replay the original batches: the 2D batched path takes niter from the whole batch
            for inds in getattr(net_output, 'batches', None) or [[i] for i in range(len(net_output))]:
                yield [torch.as_tensor(net_output[i], device=self.device) for i in inds], list(inds)
            return
        for batch, inds, subs in x.iter_batches():
            yield _forward_batch(batch, inds, subs), inds

    def _forward_batch(batch, inds, subs):
        batch = batch.float()
        if (normalize or invert) and is_dataset:
            # User-passed datasets are normalized here, per batch (arrays were normalized above).
            # Move channel axis to last for normalize_img(axis=-1); then move it back.
            # ``moveaxis`` is rank-agnostic (works for 2D batches (B,C,H,W) and
            # 3D batches (B,C,D,H,W) alike).
            b = np.moveaxis(batch.numpy(), 1, -1)
            for i in range(b.shape[0]):
                b[i] = transforms.normalize_img(b[i], axis=-1, invert=invert, omni=omni)
            batch = torch.from_numpy(np.moveaxis(b, -1, 1))

        batch = batch.to(self.device)

        # Pad channels if model expects more (e.g. grayscale into 2-channel model)
        if self.nchan > batch.shape[1]:
            pad = torch.zeros((batch.shape[0], self.nchan - batch.shape[1]) + tuple(batch.shape[2:]),
                              device=self.device, dtype=batch.dtype)
            batch = torch.cat([batch, pad], dim=1)

        with torch.no_grad():
            if tile:
                # normalize=False here because batch is already normalized above
                yf_batch = x._run_tiled(batch, self, batch_size=batch_size,
                                        bsize=bsize, augment=augment, tile_overlap=tile_overlap,
                                        normalize=False)
            elif cuda_graph or autocast or cudnn_benchmark:
                _bench0 = torch.backends.cudnn.benchmark
                torch.backends.cudnn.benchmark = bool(cudnn_benchmark) or _bench0
                try:
                    yf_batch = _eval_forward(self, batch, cuda_graph, autocast)
                finally:
                    torch.backends.cudnn.benchmark = _bench0
            else:
                yf_batch = self.run_network(batch, to_numpy=False)[0]
        del batch

        # Unpad each image to its original spatial extent, then optionally resample
        nimg = yf_batch.shape[0]
        yf_list = [yf_batch[i][(slice(None, self.nclasses), *subs[i])] for i in range(nimg)]
        del yf_batch

        if resample and rescale_factor not in (None, 1.0, 0):
            # Resize back to each image's *native* shape rather than scaling by
            # 1/rescale_factor: the forward rescale truncates with int(), so the
            # inverse scale lands a pixel or two short (384*0.15 -> 57 -> 380)
            # and the returned mask would no longer match the input image.
            _native = getattr(x, "_native_shapes", None)
            yf_list = [
                torch_zoom(t.unsqueeze(0), 1 / rescale_factor, dim=self.dim,
                           size=(list(_native[inds[i]]) if _native is not None else None)
                           ).squeeze(0)
                for i, t in enumerate(yf_list)
            ]
        return yf_list

    nimg_total = len(net_output) if net_output is not None else len(x)
    yf_keep = _NetOutput() if return_net_output else None
    progress_bar = tqdm(total=nimg_total, disable=not show_progress)
    for yf_list, inds in _network_outputs():
        nimg = len(yf_list)
        if yf_keep is not None:
            yf_keep.batches.append(list(range(len(yf_keep), len(yf_keep) + nimg)))
            yf_keep.extend(yf_list)

        # --- Batched GPU pre-processing: hysteresis threshold + Euler integration ---
        # Enabled when all images in the batch share the same spatial shape (pad/group mode)
        # and compute_masks is requested. Passes pre-computed iscell + p into compute_masks,
        # skipping the per-image CPU follow_flows call inside it.
        _shapes = [yf_i.shape[1:] for yf_i in yf_list]
        # Only in 2D with the default niter: this path does not apply the user's niter,
        # flow_factor, or div_rescale, which compute_masks does (3D example: 37 masks vs 113).
        _gpu_batch = (compute_masks and len(set(_shapes)) == 1
                      and self.dim == 2 and _mask_kw.get("niter") is None
                      and not _mask_kw["affinity_seg"])    # the affinity path follows the flow its own way
        _pre = {}  # i → (iscell_np, p_np)

        # Resolve suppress: match compute_masks default (True for omni)
        _suppress = _mask_kw.get("suppress")
        if _suppress is None:
            _suppress = omni and not _mask_kw.get("affinity_seg", False)

        if _gpu_batch:
            _yf    = torch.stack(yf_list)                            # (B, nclasses, *spatial)
            _dP    = _yf[:, :self.dim]                               # (B, D, *spatial)
            _dt    = _yf[:, self.dim]                                # (B, *spatial)

            # Hysteresis threshold on full batch — GPU, no scikit-image
            _iscell = hysteresis_threshold(
                _dt[:, None], mask_threshold - 1, mask_threshold
            ).squeeze(1)  # (B, *spatial) bool, on device

            # niter estimate: 2*(dim+1)*mean(dist[foreground]) across whole batch
            _dt_fg  = _dt[_iscell]

            if _dt_fg.numel() > 0:
                _niter  = int(2 * (self.dim + 1) * _dt_fg.mean().item())

                # Dense batched Euler integration — GPU in, GPU out
                _p_batch = follow_flows_batch(
                    _dP / 5., _niter, omni=omni, suppress=_suppress,
                    dist=_dt, min_depth=_mask_kw["min_depth"], mask=_iscell
                )  # (B, D, *spatial)

                # one download each for the whole batch, not two per image
                _iscell_np = _iscell.cpu().numpy()
                _p_np = _p_batch.cpu().numpy()
                for _i in range(nimg):
                    _pre[_i] = (_iscell_np[_i], _p_np[_i])
                del _p_batch

            else:
                # No foreground pixels — pass iscell so compute_masks can
                # skip follow_flows entirely (avoids expensive no-op).
                for _i in range(nimg):
                    _pre[_i] = (_iscell[_i].cpu().numpy(), None)

            del _yf, _iscell

        for i, yf_i in enumerate(yf_list):
            # GPU tensors — do GPU work first, convert to numpy only when needed
            dP_gpu   = yf_i[:self.dim]
            dist_gpu = yf_i[self.dim]
            bd_gpu   = yf_i[self.dim + 1] if self.nclasses >= self.dim + 2 else None

            flow_RGB.append(plot.rgb_flow(dP_gpu.unsqueeze(0), transparency=transparency).detach().cpu().numpy()[0])

            yf_np  = yf_i.detach().cpu().numpy()      # one download for flows, distance, and boundary
            dP_i   = yf_np[:self.dim]
            dist_i = yf_np[self.dim]
            bd_i   = yf_np[self.dim + 1] if bd_gpu is not None else None

            dP.append(dP_i)
            dist.append(dist_i)
            bd.append(bd_i)

            if compute_masks:
                extra = {}
                if i in _pre:
                    extra = dict(iscell=_pre[i][0], p=_pre[i][1])
                out = core.compute_masks(
                    dP_i,
                    dist_i,
                    **_mask_base(dim=self.dim, bd=bd_i),
                    **extra,
                )
                masks.append(out[0]); p.append(out[1]); tr.append(out[2])
                bounds.append(out[3]); affinity.append(out[4])
            else:
                masks.append(np.zeros_like(dist[-1], dtype=int))
                p.append([]); tr.append([]); bounds.append([]); affinity.append([])

            progress_bar.update()

    progress_bar.close()

    # Stitch 2D masks into 3D volume when requested
    if stitch_threshold > 0 and len(masks) > 1:
        models_logger.info(f'stitching {len(masks)} planes using stitch_threshold={stitch_threshold:0.3f}')
        masks = utils.stitch3D(np.array(masks), stitch_threshold=stitch_threshold)
    else:
        masks = _safe_array(masks)

    flows = [Result(rgb=t[0], dP=t[1], dist=t[2], p=t[3], bd=t[4],
                    traces=t[5], affinity=t[6], bounds=t[7])
             for t in zip(flow_RGB, dP, dist, _safe_array(p), bd,
                          _safe_array(tr), affinity, _safe_array(bounds))]
    result = Result(masks=masks, flows=flows)
    if return_net_output:
        result.net_output = yf_keep      # attribute only: `masks, flows = result` still unpacks
    return result



class _NetOutput(list):
    """eval(return_net_output=True): per-image network outputs in input order, plus the batches they were
    computed in (``batches``: lists of positions), so a call with net_output= groups images the same way."""

    def __init__(self, *args):
        super().__init__(*args)
        self.batches = []


# ---------------------------------------------------------------------------------------------------------- #
# Network forward for eval(): CUDA graphs per input shape, optional autocast
# ---------------------------------------------------------------------------------------------------------- #

class _GraphedForward:
    """The eval network forward replayed from CUDA graphs, one per input shape (the training-side
    _GraphedStep pattern without the backward). A shape runs eagerly on a side stream the first time it is
    seen (warm-up: cuDNN handles, allocator) and is captured the second time; replays run the same kernels
    in the same order as the eager forward, so outputs are bit-identical. Past MAX_GRAPHS shapes, new shapes
    run eagerly. Every graph shares one memory pool; outputs are cloned out of it before returning."""

    MAX_GRAPHS = 8

    def __init__(self, net):
        self.net, self.graphs, self.seen = net, {}, set()
        self.pool = torch.cuda.graph_pool_handle()
        self.side = None

    def __call__(self, x, amp):
        with torch.cuda.device(x.device):
            key = (tuple(x.shape), x.dtype, amp)
            g = self.graphs.get(key)
            if g is None:
                if key not in self.seen or len(self.graphs) >= self.MAX_GRAPHS:
                    self.seen.add(key)
                    if self.side is None:
                        self.side = torch.cuda.Stream()
                    self.side.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(self.side):
                        y = _forward_eager(self.net, x, amp)
                    torch.cuda.current_stream().wait_stream(self.side)
                    y.record_stream(torch.cuda.current_stream())
                    return y
                g = self.graphs[key] = self._capture(x, amp)
            graph, sx, sy = g
            sx.copy_(x)
            graph.replay()
            return sy.clone()

    def _capture(self, x, amp):
        models_logger.info(f'>>>> capturing a CUDA graph for the eval forward at input {tuple(x.shape)}')
        sx = x.clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.pool, stream=self.side, capture_error_mode='thread_local'):
            sy = _forward_eager(self.net, sx, amp, cache_enabled=False)
        return graph, sx, sy


def _forward_eager(net, x, amp, cache_enabled=True):
    with torch.no_grad():
        if amp is None:
            return net(x)[0]
        with torch.autocast(x.device.type, dtype=amp, cache_enabled=cache_enabled):
            return net(x)[0].float()


def _eval_forward(self, batch, cuda_graph, autocast):
    """self.run_network(batch, to_numpy=False)[0] with the eval() cuda_graph / autocast options."""
    amp = None
    if autocast:
        amp = (autocast if isinstance(autocast, torch.dtype)
               else {'fp16': torch.float16, 'float16': torch.float16}.get(str(autocast).lower(), torch.bfloat16))
    self.net.eval()
    if cuda_graph and batch.is_cuda:
        gf = getattr(self, '_eval_graphs', None)
        if gf is None or gf.net is not self.net:
            gf = self._eval_graphs = _GraphedForward(self.net)
        return gf(batch, amp)
    return _forward_eager(self.net, batch, amp)
