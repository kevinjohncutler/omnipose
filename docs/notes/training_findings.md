# Training and evaluation: what we measured, and why the defaults are what they are

December 2026. This page is for people who change the trainer, the losses, or the network. It is not in the Sphinx toctree.

Scores are the Jaccard index (JI), TP / (TP + FP + FN) per image at a given intersection over union (IoU), averaged over
images with equal weight. "Tolerant" scores ignore errors of one pixel at the boundary (`scripts/arch_suite/tolerant.py`).
Unless noted, 2D means phase-contrast bacteria (148 test images), and 3D means simulated 3D images of rods (8 test volumes).

## Defaults and the evidence for them

| Setting | Default | Evidence |
|---|---|---|
| Flip-consistency penalty (`symmetry_weight`) | off | Without it, JI at 0.8 rises from 0.751 to about 0.80 (300 epochs, 2 seeds), and an epoch takes 30% less time |
| Mixed precision (AMP), 3D | on | JI at 0.8 of 0.430 against 0.402 in exact fp32, 2.6x faster per epoch (1 seed) |
| Mixed precision, 2D | off | Matched exact fp32 in our runs and is much faster with `cuda_graph`; use `--amp` |
| `channels_last` | on with AMP, off in fp32 | See the speed section |
| Rescaling by cell diameter | off | Deprecated; augmentation already varies the scale |
| Crop padding | mirror only | Constant and nearest padding put artificial edges and smears in the training images |
| Network, 3D (`arch`) | `'eq-unet'` | JI at 0.8 of 0.907 against 0.761 for the U-Net on simulated cells (2400 epochs, 2 seeds; next section) |
| Network, 2D | `'unet'` | The equivariant network ties on phase contrast and wins on fluorescence |
| Epochs | up to you | 300 epochs give JI at 0.8 of about 0.80, 4000 give about 0.86. Use short runs to compare, long runs to ship |

## Speed

One full training step, against the same step with stock PyTorch layers in exact fp32. "Now" is AMP, channels-last, a CUDA
graph, a fused optimizer, and ndtorch's layers.

| GPU | 2D | 3D |
|---|---|---|
| RTX 4090 | 3.09x | 5.71x |
| RTX 5060 Ti | 3.03x | 8.22x |

- **Channels-last helps only with AMP.** cuDNN's fp16 kernels read channels-last, so any other order adds a transpose
  around every convolution. On the RTX 5060 Ti it is 1.30x faster in 2D AMP and 1.47x in 3D AMP, but 0.82x and 0.54x in
  exact fp32.
- **CUDA graphs help when the CPU is the bottleneck:** 1.54x for 2D AMP on an RTX 4090 with a slow CPU, 1.01x for 3D fp32.
- **Augmentation is often the real limit in 2D.** `gpu_augment` took an epoch from 7.19 to 2.35 s on one RTX 4090.
- **Two GPUs** (`gpus=2`) gave 1.91x in 3D and 1.79x in 2D with `gpu_augment`. `batch_size` is per GPU and the learning
  rate is not rescaled, so compare runs by steps, not epochs.
- **Keep upsampling in fp16.** Autocast ran it in fp32. Fixing that made the network's AMP step 1.15x faster and cut peak
  memory by 13%.
- **Evaluation** is 1.6x to 1.7x faster on an RTX 4090 with identical masks. The network is often not the slowest part:
  `np.unique` and `find_boundaries` were. To try several mask thresholds, run the network once (`return_net_output=True`, then
  `net_output=`).
- **Do not evaluate the current models in fp16.** One 2D model gave NaN flows and one 3D model found no cells. bfloat16
  ran, but changed the masks.

## The equivariant network (`arch='eq-unet'`)

Its predictions rotate and flip exactly with the image. It has far fewer parameters than the standard U-Net:
0.78M against 6.6M in 2D, and 1.15M against 18.7M in 3D.

| Data, 4000 epochs | Network | JI at 0.8 | JI at 0.9 |
|---|---|---|---|
| Phase contrast, 3 seeds | U-Net | 0.864 | 0.746 |
| Phase contrast, 3 seeds | Equivariant | 0.862 | 0.740 |
| Fluorescence, 36 images, 3 seeds | U-Net | 0.748 | 0.270 |
| Fluorescence, 36 images, 3 seeds | Equivariant | 0.785 | 0.310 |

- On phase contrast the difference is not significant, but the equivariant network is 0.5 to 0.8 points lower on the
  tolerant scores. On fluorescence it is better (p = 0.009 at 0.8, paired by image). Its tolerant scores tie there, so the
  gain is in where the boundary falls, and it varies by seed (0.803, 0.799, and 0.754).
- **Tied weights need a smaller learning rate.** Each weight collects gradient from every group element, so at the standard
  rate the loss spiked 57 to 75 times per run, and JI at 0.8 averaged 3.7 points below the U-Net's over 3 seeds. The trainer
  now multiplies its schedule by the network's `lr_scale`, 1 / (group size), and the spikes are gone. Scaling the gradients instead does not work, because the norm is clipped afterward.
- **Weights that are not tied keep the full rate.** The output bias sets the background distance and belongs to no
  orientation. At the reduced rate it trained 16 times too slowly in 3D, and 2 of 9 small runs never left the starting
  plateau. With `untied_parameters` at the full rate, all 8 seeds we retried learned, though two started slowly.
- **In 3D use `d4z2`** (16 elements) unless the voxels are isotropic. The full cube group swaps depth with the lateral axes,
  which a microscope does not. For 2D + time, pass `fixed_axes=(0,)` if the direction of time matters.
- Why bother: a standard 2D model disagrees with itself by 2.1 degrees of flow angle (median) between orientations, and
  averaging its output over all 8 raised JI at 0.8 from 0.796 to 0.809.

### In 3D it merges fewer touching cells

Simulated 3D images of rods, 8 volumes with 1990 cells. "Matched" counts cells at IoU 0.5.

Trained on the first, flawed labels (see below):

| Epochs | Network | Matched | JI at 0.8 | Tolerant JI at 0.8 |
|---|---|---|---|---|
| 600, 3 seeds | U-Net | 1042, 1120, 1107 | 0.511 | 0.679 |
| 600, 3 seeds | Equivariant | 1740, 1651, 1643 | 0.717 | 0.867 |
| 600, 2 seeds, output bias at the full rate | Equivariant | 1725, 1791 | 0.742 | 0.891 |
| 2400, 1 seed | U-Net | 1770 | 0.689 | 0.900 |
| 2400, 2 seeds | Equivariant | 1902, 1950 | 0.862 | 0.957 |

Trained on the redrawn labels:

| Epochs | Network | Matched | JI at 0.8 | JI at 0.9 | Tolerant JI at 0.8 |
|---|---|---|---|---|---|
| 2400, 2 seeds | U-Net | 1863, 1818 | 0.761 | 0.241 | 0.924 |
| 2400, 2 seeds | Equivariant | 1954, 1939 | 0.907 | 0.385 | 0.968 |

- **The equivariant network keeps its lead on clean labels and long training.** Averaged over seeds and paired by volume, it is ahead
  by 0.146 at 0.8 (95% interval 0.04 to 0.26), by 0.144 at 0.9 (0.05 to 0.24), and by 0.043 on the tolerant score (0.01 to 0.08).
  Most of the strict gap is therefore boundaries that are off by about one voxel.
- **The labels behind the first table were flawed.** Their masks had been enlarged about 1.75 times by copying voxels, so every
  cell had stair-stepped edges. Both tables score the models on test volumes redrawn at full resolution. On the old test labels the
  strict JI at 0.8 was 0.429 against 0.474 after 600 epochs, a gap that was not significant. On the redrawn ones it is (0.206 per
  volume, 95% interval 0.08 to 0.33).
- **Check simulated labels for copied planes.** In the old masks 43% of neighboring planes were identical. Smooth cells have
  almost none.
- **The full rate for the output bias is not a proven score gain.** On the redrawn labels one seed improved (0.715 to 0.761) and
  the other did not (0.732 to 0.723). The reason for it is the runs that never started learning.
- **Much of the early gain is faster learning.** After 2400 epochs the U-Net has closed most of the gap in matched cells, but it
  still misses 220 against 40 and 88.
- **Nearly every miss is a merge** of touching cells, in the four dense volumes (300 to 500 cells). Both networks find
  almost every cell in the sparse ones.
- **The flow limits it, not the mask reconstruction.** With the true flow and distance, all 1600 cells in the dense volumes
  come out right. At 600 epochs, giving the U-Net the true flow raised matches from 586 to 1510, and the true distance only
  to 788 (measured on the old labels).
- An epoch took 3.4 s against 4.5 s for the U-Net on an RTX 4090.
- We have not tested this on real 3D images.

**Thin cells are the weak point of both networks.** The training cells above all have about the same width. On held-out cells of three
widths (1050 each), these shares are found at IoU 0.5 (mean of 2 seeds, trained on the redrawn labels):

| Cell width | U-Net | Equivariant | U-Net, realistic images | Equivariant, realistic images |
|---|---|---|---|---|
| 6 voxels | 34% | 44% | 10% | 22% |
| 8 voxels | 77% | 88% | 67% | 83% |
| 10 voxels | 95% | 98% | 90% | 97% |

- The true fields give every cell at every width, so the network causes these misses, not the reconstruction.
- "Realistic" images show the same cells with the brightness inside the cell, the blur, and the noise fitted to real single cells. The
  first simulated images have about 8 times too much grain, and models trained on them do worse on the realistic ones. Fit the look of
  simulated images to real ones before training on them.

Trained on realistic images of cells with varied widths (2400 epochs, 1 seed each), and tested on held-out realistic cells (1050 per width):

| Cell width | Found, U-Net | Found, equivariant | Tolerant JI at 0.8, U-Net | Tolerant JI at 0.8, equivariant |
|---|---|---|---|---|
| 6 voxels | 34% | 65% | 0.179 | 0.391 |
| 8 voxels | 83% | 94% | 0.627 | 0.876 |
| 10 voxels | 97% | 99% | 0.938 | 0.985 |

- **The equivariant network keeps its lead when both train on realistic images.** It is ahead in all 12 test volumes, and the lead
  is largest for the thinnest cells. It cuts fewer cells apart (7% against 14%) and merges fewer (9% against 16%).
- **Matching the training images to the test images helps both networks.** The U-Net rose from 10%, 67%, and 90% to 34%, 83%, and 97%,
  and the equivariant network from 22%, 83%, and 97% to 65%, 94%, and 99%. The new set changed both the look and the widths, so
  this does not separate the two causes.

**Blur is why thin cells are missed.** We drew the same held-out cells, with the same noise and background, under different blur
and ran the equivariant network of the last table on them (1 seed, 1050 cells per width):

| Blur | 6 voxels | 8 voxels | 10 voxels |
|---|---|---|---|
| As measured: 10 to 11 voxels in depth, 3 to 5 sideways (full width at half maximum) | 65% | 94% | 99% |
| Depth only (10.8 voxels) | 48% | 93% | 100% |
| Sideways only (3.9 voxels) | 63% | 95% | 99% |
| Almost none (1.4 voxels) | 97% | 99% | 100% |

- The network never saw sharp images in training. After 2400 more steps on sharp thin cells it found every cell at every width.
- 2400 more steps on the 32 thinnest training volumes, with the measured blur, did not help: 62% at 6 voxels.
- Noise is not the reason. The contrast to noise is about the same at all three widths.
- So sharper images, above all in depth, help thin cells more than longer or more targeted training.

## Losses

- **Check a term's gradient, not its logged value.** The hard affinity and boundary-affinity terms had exactly zero
  gradient in every run. They have been removed from training.
- **Background dominates in 3D:** 97% of the voxels, and 15 times the loss weight of the cells (1.8 times in 2D).
  Rebalancing steadied training but did not clearly improve the score.
- **`scale_to_tenths` pins the step size.** It rescales every term to a similar size, so the gradient is clipped on nearly
  every step. Fixed weights converge faster (JI at 0.8 of 0.708 against 0.579 after 300 epochs, 2 seeds each), but after 4000 epochs
  we found no reliable gain on held-out images.
- **Guard square roots and divisions that can reach exactly zero.** Reduced precision rounds small flows to zero, and the
  gradient of a square root there is infinite.
- **Test numerics against a known answer.** The 3D distance field was about 0.8 of its true value because the stencil
  constants were only right in 2D. The old test compared the code with itself and passed. Models trained in 3D before that
  fix may need a different mask threshold.

## Sudden loss jumps

Rarely, the loss jumped to 5 to 20 times its level within one step and took about 80 steps to recover. The first batch norm of a
one-channel network has a single scale, which multiplies the image contrast. The next batch norm cancels its size, so it drifted
freely, and when it crossed zero the contrast inverted. On weights saved at a jump, the loss was 0.298 for every positive value
tried and 5.25 for every negative one. Of 33 saved runs, the two that ended with a negative value were the two that had jumped.
That scale is no longer trained (`fix_input_scale` in `networks/network.py`). Saved models are unaffected. We measured no
clear cost: on phase contrast (3 seeds, 4000 epochs) JI at 0.8 was 0.852 with the fix and 0.859 without (p = 0.82), and the
median image did not change.

## Half precision can overflow late in a long run

A 2D run with `--amp` stopped at epoch 359 of 960 with a non-finite loss, and a repeat of it stopped at epoch 322. The weights,
the batch, and the targets were all finite, and the same step worked in full precision. The cause was the last decoder block.
Batch norm follows it and removes its scale, so nothing holds its size back: on one batch, its largest value grew from 7 at the
start to about 30,000 after 300 epochs. In the failed step it reached 62,823, and the next sum passed 65,504, the largest number
in fp16. Batch norm then turned that infinity into NaN for the whole batch. `GradScaler` cannot help, because it only scales
gradients.

The trainer now restores the batch norm statistics and repeats such a step in full precision (`_HalfOverflow` in
`models/train.py`). On the saved step, the result is bit-identical to a step in full precision. Steps that do not overflow give
the same weights as before, and copying the statistics costs about 0.5 ms per step. If the log says that this happens often, turn
AMP off. A loss that is not finite in full precision still stops the run.

## Traps in comparing models

1. **Test images that are also training images.** In one fluorescence split, 58 of 75 test images were byte-identical to training images.
   That made fixed loss weights look 0.09 better. On deduplicated data the gain was gone. Hash the files first.
2. **A fixed mask threshold.** Undertrained models, and models with other loss weights, need a different one. Sweep it.
3. **One checkpoint or one seed.** Checkpoints swing by several points. The equivariant network first looked equal to the
   U-Net because of one lucky seed.
4. **The ceiling.** Reconstruct masks from ground-truth fields before you tune a loss. On one 3D set that scored only 0.512
   on dense volumes, so no training change could have helped.
5. **Stale weights in evaluation.** Replaying a CUDA graph does not update PyTorch's tensor version counters. A cache keyed on
   them must be cleared when training resumes, or validation scores old weights.
6. **Speed measured once, on an idle machine.** Watch seconds per batch and GPU use in the first minutes of every run.
7. **Do not compare models that stopped at the full learning rate.** Runs of 250 epochs or fewer used to end there. With the
   same settings, false boundary pixels then ranged from 445 to 1828 over 3 seeds, wider than any difference we were testing.
   Fifty more epochs with a falling rate gave 589 to 703. Fifty more at the full rate gave 574 to 1842. Short runs now halve
   the rate 10 times over their last 40%. Longer runs are unchanged.

## Boundaries down the middle of a wide cell

Some models draw a false boundary along the centerline of a wide cell. The network causes it, not the reconstruction: the
predicted flow there is weak or reversed, so the two halves look like two thin cells. Repairing the affinity graph afterwards
would only hide that. Training that ends with a falling learning rate removes most of it: false centerline pixels fell from 2005
to 540 (sum of 3 seeds, 240 epochs from scratch, simulated filaments and colonies). Not everything improved. False boundary
pixels between touching cells rose from 715 to 955.

## Not settled

- Whether augmenting the affinity graph (`graph_aug`) helps where cells touch themselves, which is what it was built for. On
  ordinary phase contrast it ties with augmenting labels: JI at 0.8 of 0.859 for both (3 seeds, p = 0.86).
- Whether the equivariant network's 3D gain holds on real images. On realistic simulated images it does (1 seed).
