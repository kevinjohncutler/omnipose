.. include:: sinebow.rst

:sinebow15:`Outputs`
====================
Omnipose uses a generalized version of the Cellpose U-net to predict several output "images" based on an input image. 
You can use a Cellpose model with Omnipose (:py:`omni=True`), which just turns on the Omnipose mask reconstruction algorithm to fix the over-segmentation errors that may result from your Cellpose network outputs. 

Cellpose models predict 2 outputs: flows and cell probability (``cellprob``). 
The predictions the network makes of cellprob are the inputs to a sigmoid 
centered at zero (:math:`\sigma(x) = \frac{1}{1 + e^{-x}}`), so they vary from around :math:`-6` to :math:`+6`. 
The flow field is a vector field and is therefore comprised of :math:`N` distinct outputs in :math:`N` dimensions. 

The original Omnipose models predict 3 outputs: distance field, flow field, and boundary. 
The distance field  is modified during training to have a background of :math:`-5` instead of :math:`0`. This helps balance the asymmetry in output range, as the flow components range from :math:`-5` to :math:`+5` and the boundary field 
ranges from roughly :math:`-6` to :math:`+6` (the same sigmoid input described above). 

New Omnipose models no longer require the boundary field to achieve the same accuracy, and thus by default train with just distance and flow (:py:`nclasses=2`). 

.. warning::
    If you trained a custom model with Omnipose <= version 0.4.0, your defaults were :py:`nclasses=3` and :py:`nchan=2`. Use these settings when initializing your model. Moving forward, Omnipose will use :py:`nclasses=2` and :py:`nchan=1` by default. See :ref:`pretrained-models` for a table of models and the number of outputs. 



:header-2:`_seg.npy output`
---------------------------

``*_seg.npy`` files have the following fields:

- *filename* : filename of image
- *img* : the image as it was passed in (on the command line, the file as read from disk)
- *masks* : masks (0 = NO masks; 1,2,... = mask labels)
- *outlines* : outlines of masks (0 = NO outline; 1,2,... = outline labels)
- *chan_choose* : the ``channels`` setting (0=gray/none, 1=red, 2=green, 3=blue), or ``[0,0]`` if none was given
- *ismanual* : element *k* = whether or not mask *k* was manually drawn or computed by Omnipose/Cellpose
- *flows* : flows[0] is the flow field in RGB, flows[1] is the distance field (the cell probability for Cellpose models) in range 0-255 instead of 0.0 to 1.0, flows[2] is Z flow in range 0-255 (if it exists, otherwise zeros), 
            flows[3] is pixel destinations (for internal use), flows[4] is [dY, dX, distance] (or [dZ, dY, dX, distance] for 3D)
- *est_diam* : the diameter passed to ``masks_flows_to_seg`` (the diameter used for segmentation)

Here is an example of loading in a ``*_seg.npy`` file and plotting masks and outlines

::

    import numpy as np
    import matplotlib.pyplot as plt
    from omnipose import plot
    dat = np.load('_seg.npy', allow_pickle=True).item()

    # plot masks in N-color
    plt.imshow(plot.apply_ncolor(dat['masks']))

    # plot image with outlines overlaid in red
    plt.figure()
    plt.imshow(plot.outline_view(dat['img'], dat['masks'], color=(1, 0, 0)))


If you run in a notebook and want to save to a ``*_seg.npy`` file, run 

::

    from omnipose import io
    io.masks_flows_to_seg(images, list(masks), flows, diams, file_names, channels)

where ``images``, ``flows``, and ``file_names`` are lists with one entry per image. ``model.eval`` returns the masks as an array, 
so wrap them in ``list()`` as shown. ``model.eval`` no longer returns diameters, 
so pass the diameter you used for ``diams`` (a number, or one value per image).

:header-2:`PNG output`
----------------------

The GUI does not export masks to PNG yet, so use the command line or a notebook. (If you open a 3D volume together with its mask file, 
your edits to the masks are saved next to that file with ``_edited`` added to its name, as standard 1,...,N labels.) 

To save masks (and other plots in PNG) using the command line, add the flag :bash:`--save_png`. If you want the N-color versions saved (see :doc:`ncolor` and the `ncolor`_ package), use :bash:`--save_ncolor`. 

In a notebook, use:

::

    from omnipose import io
    io.save_masks(images, masks, flows, image_names, png=True)

:header-2:`ROI manager compatible output for ImageJ`
----------------------------------------------------

Omnipose 2 does not currently export outlines for the ImageJ ROI Manager. The Cellpose text export 
(the ``--save_txt`` flag, ``outlines_list``, and ``outlines_to_text``) is not available. 
To get an outline image from a label image in a notebook, use ``io.masks_to_outlines(masks)``.


:header-2:`Plotting functions`
------------------------------

In :mod:`omnipose.plot` there are functions, like :func:`omnipose.plot.show_segmentation`:

::

    from omnipose import plot

    for idx in range(len(imgs)):
        plot.show_segmentation(None, imgs[idx], masks[idx], flows[idx].rgb)

``show_segmentation`` makes and shows its own four-panel figure. Its first argument is ignored, so pass ``None``. 

Each entry of ``flows`` is a ``Result`` with the attributes ``.rgb``, ``.dP``, ``.dist``, ``.p``, ``.bd``, 
``.traces``, ``.affinity``, and ``.bounds``, so ``flows[idx][0]`` is the same as ``flows[idx].rgb``.

.. image:: _static/ex_seg.png
    :width: 600px
    :align: center
    :alt: example segmentation
