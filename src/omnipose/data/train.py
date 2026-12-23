from __future__ import annotations
"""Training dataset with random crop/warp augmentation."""

import os
import time
import multiprocessing as mp

import numpy as np
import torch

from .imports import *
from .sampler import CyclingRandomBatchSampler
from .shm import ShmPool

# Backward compat: scripts import _ShmPool from here
_ShmPool = ShmPool


class train_set(torch.utils.data.Dataset):
    """Training dataset that returns augmented images + raw masks.

    Flow labels are NOT computed here — that happens in the training loop
    on GPU via :meth:`compute_flows_gpu`, which is ~10x faster on CUDA
    than CPU.

    Parameters
    ----------
    data : list of ndarray
        Training images, each ``(C, *spatial)``.
    labels : list of ndarray
        Mask labels for each image.
    links : list
        Per-image label pair links for multi-label objects.
    timing : bool
        Print per-step timing info.
    **kwargs
        All remaining keyword arguments are set as attributes directly.
        Expected keys include ``dim``, ``nchan``, ``nclasses``, ``tyx``,
        ``scale_range``, ``omni``, ``affinity_field``, ``device``,
        ``allow_blank_masks``, ``do_rescale``, ``diam_train``, ``diam_mean``.
        ``graph_aug`` (default False; ``OmniModel.train`` turns it on for 2D Omnipose models): augment
        the affinity graph instead of the labels (2D; see ``core/affinity_warp.py``). The label route is used when it is off.
        ``graph_interp`` ("vote" default | "nearest"): how the graph is resampled
        (``affinity_warp.vote_sources``).
        ``graph_clean`` ("complete" default | "blocks" | "support" | "none" | "redecide" | "fg" | "graph"): what happens to the spurs
        that are left (``affinity_warp.graph_to_flows_batch``).
    """

    def __init__(self, data, labels, links, timing=False, **kwargs):
        self.__dict__.update(kwargs)

        self.data = data
        self.labels = labels
        self.links = links
        self.timing = timing
        self.nimg = len(data)

        # Defaults for optional attributes
        if not hasattr(self, 'augment'):
            self.augment = True

        # Compute tyx from dim if not provided
        if self.tyx is None:
            base = 2  # kernel_size
            L = max(round(224 / (base ** 4)), 1) * (base ** 4)
            self.tyx = (L,) * self.dim if self.dim == 2 else (8 * 16,) + (8 * 16,) * (self.dim - 1)

        self.scale_range = max(0, min(2, float(self.scale_range)))
        self.do_flip = True
        self.gamma_range = [0.75, 2.5]

        # Rescale factors
        do_rescale = getattr(self, 'do_rescale', getattr(self, 'rescale', False))
        self.do_rescale = bool(do_rescale)
        self.rescale_factor = (
            self.diam_train / self.diam_mean if self.do_rescale
            else np.ones(self.nimg, np.float32)
        )

        # Graph route: reach window from the smallest scale the augmentation can draw
        self.graph_aug = bool(getattr(self, 'graph_aug', False))
        if self.graph_aug:
            from ..core import affinity_warp as _aw
            if self.dim != 2:
                raise ValueError('graph_aug is 2D only for now; use the label route (graph_aug=False) in 3D')
            self.graph_interp = getattr(self, 'graph_interp', 'vote')
            need = _aw.required_window(self.scale_range, float(np.max(self.rescale_factor)))
            need += self.graph_interp == 'vote'      # the vote's source pixel can sit one pixel farther out
            self._reach_K = min(need, _aw.K_MAX)
            if need > _aw.K_MAX:
                import logging
                logging.getLogger(__name__).warning(
                    'graph_aug: the strongest downscale (rescale factor %.2f) needs reach window %d; using %d. '
                    'Crops below scale %.2f can lose diagonal connections.',
                    float(np.max(self.rescale_factor)), need, _aw.K_MAX, np.sqrt(2) / _aw.K_MAX)

        # Shared-memory pools (set externally when using num_workers > 0)
        if not hasattr(self, 'data_pool'):
            self.data_pool = None
        if not hasattr(self, 'label_pool'):
            self.label_pool = None

        # Lazy file-loading paths (set externally for disk-backed datasets)
        if not hasattr(self, 'image_paths'):
            self.image_paths = None
        if not hasattr(self, 'label_paths'):
            self.label_paths = None
        if not hasattr(self, 'norm_params'):
            self.norm_params = None

    # ------------------------------------------------------------------
    # Pickle: spawn workers only get paths/shm, never full arrays
    # ------------------------------------------------------------------

    def __getstate__(self):
        state = self.__dict__.copy()
        if self.image_paths is not None or self.data_pool is not None:
            state['data'] = None
            state['labels'] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)

    # ------------------------------------------------------------------
    # Data access
    # ------------------------------------------------------------------

    def _get_batch_arrays(self, inds):
        """Return ``(images, labels)`` for the given indices.

        Priority: image_paths (lazy) > ShmPool (zero-copy) > in-memory.
        """
        if self.image_paths is not None:
            from .norm import apply_norm_params
            images, labels = [], []
            for i in inds:
                img = imread(self.image_paths[i]).astype(np.float32)
                _ch_ax = getattr(self, '_channel_axis', None)
                if _ch_ax is not None:
                    img = np.moveaxis(img, _ch_ax, 0)
                elif img.ndim > self.dim:
                    img = move_min_dim(img)
                    img = np.moveaxis(img, -1, 0)
                if img.ndim == self.dim:
                    img = img[np.newaxis]
                if self.norm_params is not None:
                    img = apply_norm_params(img, self.norm_params[i])
                images.append(img)
                lbl = imread(self.label_paths[i])
                if self.links[i] is None:
                    import ncolor
                    lbl = ncolor.format_labels(lbl)
                labels.append(lbl)
            return images, labels
        elif self.data_pool is not None:
            return ([self.data_pool.get(i) for i in inds],
                    [self.label_pool.get(i) for i in inds])
        else:
            return ([self.data[i] for i in inds],
                    [self.labels[i] for i in inds])

    # ------------------------------------------------------------------
    # DataLoader interface
    # ------------------------------------------------------------------

    def __iter__(self):
        worker_info = mp.get_worker_info()
        if worker_info is None:
            start, end = 0, len(self)
        else:
            total = len(self)
            per_worker = total // worker_info.num_workers
            leftover = total % worker_info.num_workers
            start = worker_info.id * per_worker
            end = start + per_worker
            if worker_info.id == worker_info.num_workers - 1:
                end += leftover
        for index in range(start, end):
            yield self[index]

    def collate_fn(self, worker_data):
        """Pass through the single batch produced by ``__getitems__``."""
        return worker_data[0]

    def worker_init_fn(self, worker_id):
        """Set thread counts and RNG seed for worker reproducibility."""
        np.random.seed(torch.initial_seed() % 2 ** 32)
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                    'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
            os.environ[var] = '1'

    def __len__(self):
        return self.nimg

    def __getitems__(self, inds):
        """Batched getter — ensures all indices are processed together
        through a single augmentation call."""
        return [self.__getitem__(inds)]

    def __getitem__(self, inds):
        """Return augmented images + raw masks (no flow computation).

        Flow labels are computed later in the training loop on GPU via
        ``masks_to_flows_batch``, which is ~10x faster on CUDA than CPU.

        Returns
        -------
        imgi : Tensor or ndarray
            Augmented images ``(B, C, *tyx)``. Tensor on GPU if main
            process, numpy if in a DataLoader worker.
        labels : ndarray
            Augmented raw masks ``(B, *tyx)``. Always numpy.
        links : list
            Per-image label links.
        inds : list
            Original sample indices.
        """
        if isinstance(inds, int):
            inds = [inds]

        if getattr(self, 'raw_fetch', False):
            # gpu_augment: the training loop augments on the GPU (augment_gpu.BatchedAugment), which keeps the
            # sources resident there. Only lazy (file-backed) datasets read arrays here, where a worker helps;
            # otherwise the main process fetches the few images not cached yet itself.
            links = [self.links[idx] for idx in inds]
            if self.image_paths is not None:
                images, labels = self._get_batch_arrays(inds)
                return images, labels, links, inds
            return None, None, links, inds

        if self.timing:
            tic = time.time()

        links = [self.links[idx] for idx in inds]
        rsc = np.array([self.rescale_factor[idx] for idx in inds]) if self.do_rescale else None

        batch_images, batch_labels_raw = self._get_batch_arrays(inds)

        # Whole-image constants (min/max, foreground, intensity-level count) are
        # the same for every crop of an image: compute them once per index and
        # reuse them (per process, so each DataLoader worker keeps its own).
        cache = self.__dict__.setdefault('_aug_stats', {})
        stats = []
        for idx, img_i, lbl_i in zip(inds, batch_images, batch_labels_raw):
            st = cache.get(idx)
            if st is None:
                st = cache[idx] = augment_stats(img_i, lbl_i)
            stats.append(st)

        # Graph route: the reach words of each image, built once per process and kept within a byte budget.
        reach = None
        if self.graph_aug:
            reach = [self._get_reach(idx, lbl_i, lnk) for idx, lbl_i, lnk in zip(inds, batch_labels_raw, links)]

        # Workers must not init CUDA/MPS — use CPU augmentation in workers,
        # GPU grid_sample in the main process only.
        in_worker = torch.utils.data.get_worker_info() is not None
        aug_device = None if in_worker else self.device

        imgi, labels, scale, _ = random_rotate_and_resize(
            X=batch_images,
            Y=batch_labels_raw,
            scale_range=self.scale_range,
            gamma_range=self.gamma_range,
            tyx=self.tyx,
            do_flip=self.do_flip,
            rescale_factor=rsc,
            inds=inds,
            nchan=self.nchan,
            allow_blank_masks=self.allow_blank_masks,
            device=aug_device,
            stats=stats,
            reach=reach,
            reach_K=getattr(self, '_reach_K', 3),
            reach_interp=getattr(self, 'graph_interp', 'vote'),
        )
        if self.timing:
            print(f'augmentation: {time.time() - tic:.2f}s')

        if isinstance(labels, torch.Tensor):      # LABEL-ROUTE (graph route: labels is a GraphSources and stays where it is)
            labels = labels.cpu().numpy()

        return imgi, labels, links, inds

    def _get_reach(self, idx, labels, links, budget=2 ** 30):
        """Reach words of image ``idx`` (``affinity_warp.build_reach``), cached per process. The cache is emptied when it
        passes ``budget`` bytes; rebuilding one image costs a few milliseconds."""
        from ..core import affinity_warp as _aw
        cache = self.__dict__.setdefault('_reach_cache', {})
        r = cache.get(idx)
        if r is None:
            if sum(v.nbytes for v in cache.values()) > budget:
                cache.clear()
            r = cache[idx] = _aw.build_reach(np.asarray(labels), links, K=self._reach_K)
        return r

    # ------------------------------------------------------------------
    # Flow computation (called from training loop, not from workers)
    # ------------------------------------------------------------------

    def graph_flow_labels(self, src, device):
        """Training labels of a graph-route batch (``GraphSources``)."""
        from ..core.affinity_warp import graph_to_flows_batch
        with torch.no_grad():
            out = graph_to_flows_batch(src, device, clean=getattr(self, 'graph_clean', 'complete'))
            return _stack_flow_labels(self, out, device)

    def compute_flows_gpu(self, imgi, masks_np, links, device):
        """Compute flow labels on GPU from raw augmented masks.

        Called from the training loop (main process only), NOT from
        DataLoader workers.

        Returns ``(imgi_gpu, lbl)`` — both on *device*.
        """
        with torch.no_grad():
            if getattr(self, 'graph_aug', False):
                lbl = self.graph_flow_labels(masks_np, device)
            else:      # LABEL-ROUTE
                out = masks_to_flows_batch(
                    masks_np, links,
                    device=device,
                    omni=self.omni,
                    dim=self.dim,
                    affinity_field=self.affinity_field,
                )
                lbl = _stack_flow_labels(self, out, device)

            if isinstance(imgi, torch.Tensor):
                imgi = imgi.to(device, non_blocking=True)
            else:
                imgi = torch.tensor(imgi, device=device, dtype=torch.float32)
        return imgi, lbl


def _stack_flow_labels(ds, out, device):
    """The training labels (batch_labels) from a flow Result whose crops are stacked along the first axis."""
    masks, bd, T, mu = [torch.stack([x[(Ellipsis,) + slc] for slc in out[-4]]) for x in out[:-4]]
    return batch_labels(masks, bd, T, mu, ds.tyx, dim=ds.dim, nclasses=ds.nclasses, device=device)


class _GraphedFlows:
    """train_set.compute_flows_gpu with its GPU part (affinity, boundaries, eikonal distance, flows, and the
    stacked training labels) replayed from a CUDA graph, one per batch shape. The crops are uploaded and
    concatenated (relabeled) on the GPU by core.flows.concatenate_labels_to_device, about 0.2 ms of CPU; the
    GPU part otherwise costs the CPU about 10 to 20 ms of kernel launches for under 2 ms of GPU work. The
    masks may be numpy or already on the GPU (gpu_augment).

    Graph route: the source graphs and sampling points (SourceBatch) take the place of the masks, and the whole
    graph augmentation (affinity_warp.resample_graph) and the flows are one replayed graph, linked cells included.

    Falls back to compute_flows_gpu (eager) for anything with data-dependent work: linked labels on the label
    route, graph_clean other than "complete", affinity_field, non-omni flows. Held by the model during one training run
    (not by the dataset, which is copied into dataloader workers). Same results as eager, bit for bit."""

    WARMUP = 2
    MAX_GRAPHS = 4

    def __init__(self, dataset):
        self.ds, self.graphs, self.warm = dataset, {}, {}
        self.pool = torch.cuda.graph_pool_handle()
        self.side = None                    # one side stream for every warm-up call, made on the batch's device

    def _side(self):
        if self.side is None:      # called inside torch.cuda.device(<batch device>)
            self.side = torch.cuda.Stream()
        return self.side

    def __call__(self, imgi, masks_np, links, device):
        ds = self.ds
        graph_aug = getattr(ds, 'graph_aug', False)
        if (device.type != 'cuda' or not ds.omni or getattr(ds, 'affinity_field', False)
                or (graph_aug and getattr(ds, 'graph_clean', 'complete') != 'complete')):
            return ds.compute_flows_gpu(imgi, masks_np, links, device)
        # capture and replay on the batch's device, not the current one (model on cuda:1 while cuda:0 is current)
        with torch.cuda.device(device):
            if graph_aug:
                return self._image(imgi, device), self._graph_labels(masks_np, device)
            return self._call(imgi, masks_np, links, device)

    def _call(self, imgi, masks_np, links, device):
        from ..core.flows import concatenate_labels_to_device
        ds = self.ds
        lnks = list(links) if links is not None else None
        # same labels as concatenate_labels + astype(np.int32), relabeled on the GPU (numpy or tensor masks)
        clabels, clinks, nsample, dL = concatenate_labels_to_device(masks_np, lnks, device)
        if clinks:                     # linked labels change the affinity per batch: eager
            return ds.compute_flows_gpu(imgi, masks_np, links, device)
        lbl = self._run((tuple(clabels.shape), nsample, dL), (clabels,), lambda c: self._labels(c, nsample, dL, device))
        return self._image(imgi, device), lbl

    def _run(self, key, inputs, fn):
        """``fn(*inputs)`` replayed from the graph of ``key``; eager for the first calls and past MAX_GRAPHS."""
        g = self.graphs.get(key)
        if g is None:
            n = self.warm.get(key, 0)
            if len(self.graphs) >= self.MAX_GRAPHS or n < self.WARMUP:
                self.warm[key] = n + 1
                side = self._side()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    lbl = fn(*inputs)
                torch.cuda.current_stream().wait_stream(side)
                return lbl
            g = self.graphs[key] = self._capture(inputs, fn)
        graph, static, lbl = g
        for dst, src in zip(static, inputs):
            dst.copy_(src)
        graph.replay()
        return lbl.clone()

    def _graph_labels(self, s, device):
        from ..core.affinity_warp import GraphSources, SourceBatch
        f = self.ds.graph_flow_labels
        if isinstance(s, SourceBatch):
            # the captured graph reads the source cache in place; when the cache moves (it grows by doubling while
            # images are still being added) the graphs that read the old one are dropped
            at = ('cache', s.words.data_ptr(), s.local.data_ptr(), s.words.shape)
            key = ('graph', s.K, tuple(s.points[3].shape), at)
            for k in [k for k in self.graphs if k[0] == 'graph' and k[3][0] == 'cache' and k[3] != at]:
                del self.graphs[k]
            return self._run(key, s.points, lambda *p: f(SourceBatch(s.words, s.local, *p, s.K), device))
        s = s.to(device)
        x = tuple(t for t in (s.Rp, s.yp, s.xp, s.uy, s.ux) if t is not None)
        return self._run(('graph', s.K, tuple(s.Rp.shape), ('sources', len(x))), x, lambda *a: f(GraphSources(*a[:3], s.K, *a[3:]), device))

    def _labels(self, clabels, nsample, dL, device):
        from ..core.flows import flows_from_concatenated_gpu
        ds = self.ds
        with torch.no_grad():
            bd, T, mu = flows_from_concatenated_gpu(clabels, nsample, dL, ds.dim, links=set())
            slices = [tuple([slice(i * dL, (i + 1) * dL)] + [slice(None, None)] * (ds.dim - 1)) for i in range(nsample)]
            masks, bd, T, mu = [torch.stack([x[(Ellipsis,) + slc] for slc in slices]) for x in (clabels, bd, T, mu)]
            return batch_labels(masks, bd, T, mu, ds.tyx, dim=ds.dim, nclasses=ds.nclasses, device=device)

    def _capture(self, inputs, fn):
        static = tuple(t.clone() for t in inputs)
        torch.cuda.empty_cache()
        graph = torch.cuda.CUDAGraph()
        # thread_local: the DataLoader's pin-memory thread keeps running during capture (num_workers > 0)
        # stream=: torch.cuda.graph's default capture stream is one per process, made on whichever device was current
        # at the first capture, so a later capture on another device would record nothing
        with torch.cuda.graph(graph, pool=self.pool, stream=self._side(), capture_error_mode='thread_local'):
            lbl = fn(*static)
        return graph, static, lbl

    @staticmethod
    def _image(imgi, device):
        if isinstance(imgi, torch.Tensor):
            return imgi.to(device, non_blocking=True)
        return torch.tensor(imgi, device=device, dtype=torch.float32)
