.. include:: sinebow.rst

:sinebow14:`Settings`
=====================

The most important settings are described on this page. 
See :class:`omnipose.models.OmniModel` and its ``eval`` method for all options. 

This is a typical example of using an Omnipose model to segment a list of images in a notebook. 

::

    from omnipose import models
    import skimage.io
    model = models.OmniModel(gpu=False, 
                            model_type='bact_phase_omni', 
                            nclasses=3, 
                            nchan=2, 
                            dim=2)

    files = ['img0.tif', 'img1.tif']
    imgs = [skimage.io.imread(f) for f in files]
    masks, flows = model.eval(imgs, 
                              diameter=None, 
                              channels=[0,0], 
                              flow_threshold=0.4, 
                              omni=True)

This example shows the same settings used for each image, but you can also pass in a list for ``channels`` that specifies unique values to apply to each image. ``diameter`` must be a single value. 
See our :doc:`example notebooks <notebook>`
for a solid introduction. 

.. tip::
    Use :py:`pretrained_model=<path to model>` in place of :py:`model_type=<model name>` when you want to use a model that is not built-in. 
    Always pass :py:`nclasses` with it (there is no default), and pass :py:`nchan` and :py:`dim` if they differ from 1 and 2 (see :ref:`pretrained-models`). 

.. _channels:

:header-2:`Channels`
--------------------

This setting is for models with two channels (``nchan=2``), which is every model in :ref:`this table <pretrained-models>` except ``plant_omni`` and ``bact_phase_affinity``. 
For one-channel models (those two, and any model you train with the default ``nchan=1``), leave it at ``channels=None``. Passing ``[0,0]`` makes a two-channel input, which a one-channel model cannot run. 

Use ``channels = [0,0]`` for mono-channel images or multi-channel images that you would like converted to grayscale prior to segmentation. 
``[0,0]`` is what we used to train and evaluate our ``bact_phase_omni``, ``bact_fluor_omni``, ``worm_omni``, and ``worm_high_res_omni`` models. 
If you do want to run segmentation on a specific channel of multi-channel images, use `1-based-indexing` ``[i,0]`` with ``i = 1,2,3,...`` for red, green, blue, ..., respectively. 
For example, you might have blue nuclei that look a lot like fluorescent bacteria, so could use the ``bact_fluor_omni`` model with ``channels = [2,0]``. 

You can also use two channels for segmentation: a cytoplasm channel and a nuclear channel. 
The ``cyto2_omni`` model was trained with image channels re-ordered to have red cytoplasm and green nucleus 
(where applicable in the dataset) using ``--chan 1 --chan2 2`` and therefore was evaluated using ``channels = [1,2]``.

See :doc:`mono_channel_bact.ipynb <examples/mono_channel_bact>` for a monochannel segmentation on bacterial phase contrast images 
and :doc:`multi_channel_cyto.ipynb <examples/multi_channel_cyto>` for multichannel segmentation of mouse neuron cells. 


:header-2:`Flow threshold`
--------------------------

The neural network may hallucinate outputs that do not correspond well to the masks found by 
the mask reconstruction dynamics. As a consistency check, we can compute the 'true' flow field from the predicted labels and
compare this to the network predictions pixel-by-pixel. The ``flow_threshold`` parameter is the maximum allowed error of the flows 
averaged over all pixels in a given mask. The default is ``flow_threshold=0.4``. Increase this threshold 
if Omnipose is not returning as many masks as you expect. Decrease this threshold if Omnipose is returning too many 
spurious masks.

.. note::
    Well-trained models really don't need this and we set ``flow_threshold=0.0`` for most of our model evaluation. This disables the flow error calculation and will make Omnipose run a lot faster on large datasets. 

:header-2:`Mask threshold`
---------------------------

This threshold is applied to the distance transform output of Omnipose (or the cellprob output of Cellpose) 
to seed cell masks pixels for running dynamics. The default 
is ``mask_threshold=0.0``. Decrease this threshold if you are getting too few masks or if masks do not cover the entire cell. 

.. tip::
    The GUI provides sliders that update the Omnipose output for ``flow_threshold`` and ``mask_threshold`` in real time, which is very fast even on CPU for small images (~500 x 500 px). 


:header-2:`Diameter` 
--------------------

In most Omnipose models, we set ``diameter=0`` to disable image rescaling. We found that rescaling to a common cell diameter is only necessary when the images for training and evaluation 
have extreme differences in cell size, such as in the cyto2 dataset. Therefore, ``cyto2_omni`` was trained with ``--diameter 36`` (the full command is in :doc:`multi_channel_cyto.ipynb <examples/multi_channel_cyto>`),
so training images were rescaled to a mean cell diameter of 36px. At evaluation, images are rescaled by a factor of ``diam_mean/D``, where D is the mean diameter of all cells in the image.
Omnipose loads ``cyto2_omni`` with the default ``diam_mean`` of 30 (see the tip below), so pass ``diam_mean=36.0`` to match how it was trained. See the page on :doc:`mean cell diameter <diameter>` to see how Omnipose handles this better than Cellpose.


The ``worm_high_res_omni`` is another example where rescaling was necessary. We suspect that it is the network architecture kernel size and number of down-sampling stages that prevents 
accurate prediction of boundary-derived output like flow and distance at the centers of objects. For these high-resolution *C. elegans* images, we found 60px to work well, but we did not 
do more tests to push this higher. To use this model, images should be rescaled by a factor of ``60.0/D``. 

.. tip::
    At this time, the diameter used for training is not saved with the model parameters and therefore must be specified using ``mymodel.diam_mean=60.0`` after initializing ``mymodel=models.OmniModel(model_type='worm_high_res_omni')`` (or by passing ``diam_mean=60.0`` to ``models.OmniModel()``). 
    30 is the default for every model except ``nuclei``-named models, which default to 17, and it can be overwritten as shown. The model's mean diameter only matters when you pass a nonzero ``diameter`` to ``eval``: leave ``diameter`` at 0 or None to disable rescaling. 

:header-2:`Automatic diameter`
------------------------------

Omnipose 2 does not ship a SizeModel-based automatic diameter estimator. Set ``diameter`` explicitly
when you need rescaling, or leave it at ``0`` to disable rescaling.

Changing the diameter will change the results that the algorithm 
outputs. When the diameter is set smaller than the true size 
then Omnipose may over-segment cells. Similarly, if the diameter 
is set too big then Omnipose may under-segment cells.

:header-2:`Resample`
--------------------

The network is run on your rescaled image, where the rescaling factor is determined 
by the diameter you input. For instance, if you have 
an image with 60 pixel diameter cells, the rescaling factor is 30./60. = 0.5. After network predictions are made,
the model runs the dynamics. The dynamics can be run at the rescaled 
size (``resample=False``), or the dynamics can be run on the resampled, interpolated flows 
at the true image size (``resample=True``, the default). ``resample=True`` will create smoother masks when the 
cells are large but will be slower. With ``resample=False``, the masks are returned at the rescaled size 
(half the height and width in this example), so they do not match the original image until you resize them. 


.. _3d-settings:

:header-2:`3D settings`
-----------------------

Volumetric stacks do not always have the same sampling in XY as they do in Z. 
Therefore, with ``do_3D=True``, you can set an ``anisotropy`` parameter to allow for differences in 
sampling, e.g. set to 2.0 if Z is sampled half as dense as X or Y. Native 3D models (``dim=3``) ignore ``anisotropy``. 

There may be additional differences in YZ and XZ slices 
that make them unable to be used for 3D segmentation. 
I'd recommend viewing the volume in those dimensions if 
the segmentation is failing. In those instances, you may want to turn off 
3D segmentation (``do_3D=False``) and run instead with ``stitch_threshold>0``. 
Omnipose will create masks in 2D on each XY slice and then stitch them across 
slices if the IoU between the mask on the current slice and the next slice is 
greater than or equal to the ``stitch_threshold``. Stitching is done in ``eval`` 
when you pass a list or stack of 2D planes; the CLI parses ``--stitch_threshold`` 
but does not pass it to ``eval``, so it has no effect there. 

Segmentation with ``do_3D=True`` ignores the ``flow_threshold`` (native 3D models, 
``dim=3``, still apply it when ``flow_threshold>0``) because we did not find that
it helped to filter out false positives in our test 3D cell volume. Instead, 
we found that setting ``min_size`` is a good way to remove false positives.

