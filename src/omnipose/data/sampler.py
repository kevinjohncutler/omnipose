"""Batch samplers for training."""

from .imports import *
from torch.utils.data import BatchSampler


class CyclingRandomBatchSampler(BatchSampler):
    """Infinite stream of shuffled, non-overlapping batch indices.

    Pre-generates all indices upfront using ``np.random.seed(0)`` to match
    the omnipose manual batching path. This ensures identical index
    sequences for reproducibility.

    The batching follows omnipose's structure:
    - Generate indices for ``n_epochs * nimg_per_epoch``
    - For each epoch, slice ``nimg_per_epoch`` indices
    - Within each epoch, yield batches of ``batch_size``

    With ``full_batches`` (used for CUDA-graph training, one batch shape per run), an epoch's incomplete last
    batch is filled up to ``batch_size`` with indices from fresh shuffles (images not already in that batch
    first), so every image is still seen each epoch and no second shape is ever captured. The extra indices
    come from their own seeded generator: the regular index sequence is unchanged.

    With ``world_size`` > 1 (multi-GPU training, one process per GPU), each epoch is cut into steps of
    ``batch_size * world_size`` images and rank ``r`` takes the ``r``-th block of ``batch_size`` in each step,
    so the ranks' batches are disjoint and together cover every image of the epoch once, exactly the images
    a single process with ``batch_size * world_size`` would see in that step. Every rank runs the same number
    of steps (the collectives require it), so a rank whose share of the last step is short or empty is
    filled up to ``batch_size`` as with ``full_batches`` (fills are repeats, from a generator seeded by epoch
    and rank). With ``world_size`` 1 the batches are exactly as before.
    """

    def __init__(self, data_source, batch_size, n_epochs=None, nimg_per_epoch=None, generator=None,
                 full_batches=False, rank=0, world_size=1):
        self.data_source = data_source
        self.rank, self.world_size = int(rank), max(1, int(world_size))
        if not 0 <= self.rank < self.world_size:
            raise ValueError(f'rank {rank} out of range for world_size {world_size}')
        self.batch_size = batch_size
        self.full_batches = bool(full_batches)
        self.N = len(data_source)
        self.n_epochs = n_epochs or 500
        self.nimg_per_epoch = nimg_per_epoch if nimg_per_epoch is not None else self.N

        np.random.seed(0)
        inds_all = np.zeros((0,), 'int32')
        while len(inds_all) < self.n_epochs * self.nimg_per_epoch:
            rperm = np.random.permutation(self.N)
            inds_all = np.hstack((inds_all, rperm))
        self._inds_all = inds_all
        self.epoch = 0

    def __iter__(self):
        for epoch in range(self.n_epochs):
            self.epoch = epoch
            start = epoch * self.nimg_per_epoch
            end = (epoch + 1) * self.nimg_per_epoch
            rperm = self._inds_all[start:end]
            step = self.batch_size * self.world_size
            fill = self.full_batches or self.world_size > 1
            for ibatch in range(0, self.nimg_per_epoch, step):
                b0 = min(ibatch + self.rank * self.batch_size, self.nimg_per_epoch)
                batch = rperm[b0:min(b0 + self.batch_size, self.nimg_per_epoch)].tolist()
                if fill and len(batch) < self.batch_size:
                    batch = self._fill(batch, epoch)
                yield batch

    def _fill(self, batch, epoch):
        """Pad ``batch`` to ``batch_size`` from fresh permutations, skipping indices already in it until every
        image is used (a dataset smaller than a batch then repeats images)."""
        rng = np.random.default_rng([epoch, 0x5eed] + ([self.rank] if self.rank else []))
        batch, have = list(batch), set(batch)
        while len(batch) < self.batch_size:
            if len(have) >= self.N:
                have = set()
            for i in rng.permutation(self.N).tolist():
                if i not in have:
                    batch.append(i)
                    have.add(i)
                    if len(batch) == self.batch_size:
                        break
        return batch

    def __len__(self):
        """Number of batches per epoch (per rank)."""
        step = self.batch_size * self.world_size
        return (self.nimg_per_epoch + step - 1) // step
