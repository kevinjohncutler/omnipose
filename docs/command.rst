.. include:: sinebow.rst

:sinebow19:`Command line`
=========================

Running just ``omnipose`` in the command line interface will launch the GUI when its dependencies are installed. I have left :doc:`training <training>` new models - done exclusively via CLI - to its own page. The rest of this page refers to evaluation on the command line. 

The command line allows batch processing and easy integration into
downstream analysis pipelines like SuperSegger, Morphometrics, MicrobeJ,
CellTool, and many others (any program that takes images and labels in
directories). See :doc:`settings` for an introduction to the
settings. The command line interface accepts a subset of the parameters from
:mod:`omnipose.models` for evaluation and from
:mod:`omnipose.io` for finding files and saving output.

:header-2:`How to segment images using CLI`
-------------------------------------------

Run ``omnipose [arguments]`` and specify the arguments as follows. For
instance, to run on a folder with images where cytoplasm is green and
nucleus is blue and save the output as a png (the default ``--diameter 0``
does not rescale the images; set ``--diameter`` to your cell diameter in
pixels to rescale them to the model's 30 px):

.. code-block:: bash

    omnipose --dir <img_dir> --pretrained_model cyto --chan 2 --chan2 3 --save_png

``--chan`` and ``--chan2`` are ignored with ``--all_channels``.

Images or volumes that do not fit in the GPU memory can be run in overlapping
tiles with ``--tile``. ``--bsize`` sets the tile size: the default of 224 pixels
is meant for 2D, so use a smaller one, such as ``--bsize 96``, in 3D. The network
runs 8 tiles at once by default. If memory still runs out, lower that with ``--batch_size``:
with ``--tile --bsize 96 --batch_size 1``, a volume of 162 x 207 x 443 voxels needs about 6 GB.


To do the same segmentation as in
:doc:`mono_channel_bact.ipynb <examples/mono_channel_bact>`, and
save TIF masks (without ``--save_png``, no cp_output PNGs are made) to folders along with
flows, run:

.. code-block:: bash

    omnipose --dir <img_dir> --use_gpu --pretrained_model bact_phase_affinity \
             --mask_threshold -2 --flow_threshold 0 --cluster --affinity_seg --transparency \
             --save_flows --save_tif --in_folders


Rescaling for the ``*bact*`` models is disabled by default, but setting
a diameter with the ``--diameter`` flag will rescale relative to 30px
(*e.g.* ``--diameter 15`` would double the image in x and y before
running the network).

:header-2:`Recommendations`
---------------------------

There are some optional settings you should consider:

.. code-block:: bash

    --dir_above --in_folders --save_tif --save_flows --save_ncolor --no_npy 


The ``--no_npy`` command just gets rid of the ``.npy`` output that many
users do not need. ``--save_tif``, as an alternative to
``--save_png``, does not save the four-panel plot output (that can take
up a lot of space).
I use ``--save_png`` when I want a whole folder of easy-to-visualize segmentation
results (the four-panel plots) and ``--save_flows`` when I want to debug them. These are also nice to have
for making GIFs of cell growth, for example. ``--save_ncolor`` is handy
for exporting :doc:`ncolor` masks (made with the `ncolor`_ package) that are easier to edit by hand -
but it is the 1-channel version, no RGB colormap applied (which is what
you want for editing in Photoshop).

Most of all, ``--in_folders`` is something I always use so that these
various outputs do not clutter up the image directory (``/image01.png``,
``/image01_cp_masks.tif``, ``/image01_flows.tif``, ``/image01_dP.tif``\ …) and instead dumps all
the masks into a ``/masks`` folder, flows into ``/flows``, N-color masks
into ``/ncolor_masks``, and the four-panel plots into ``/cp_output``. Without the
``--dir_above`` command, these are inside the image directory.
``--dir_above`` will put those folders one directory above, parallel to
the image directory, which is what I like and what
`OmniSegger <https://github.com/tlo-bot/omnisegger>`__ (formerly SuperSegger-Omnipose)
expects.

``--flow_threshold 0`` is a very good idea if you have a lot of large
images and do not need that cleanup step. Settings like
``--mask_threshold 0.3`` (0 is the default) can also be relevant. The
GUI has sliders for the same settings (niter, depth, mask, flow, min area, and
rescale), so values you settle on there carry over to ``--niter``, ``--min_depth``,
``--mask_threshold``, ``--flow_threshold``, ``--min_size``, and ``--rescale``. Note that
the GUI starts from different values than the command line: a mask threshold of -2, a flow
threshold of 0, and affinity segmentation (``--affinity_seg``).

Other evaluation flags worth knowing: ``--affinity_seg`` (affinity segmentation),
``--cluster`` (DBSCAN clustering, reduces oversegmentation of thin features),
``--no_suppress`` (turns off the Euler integration suppression), ``--min_depth`` (how deep
into a cell pixels are pushed before they follow the speed of the flow; raise it if cells
merge, lower it if thin cells split), ``--min_size`` and
``--max_size`` (mask size limits), ``--exclude_on_edges`` (drops masks that touch the
image edges), ``--savedir`` (output folder), ``--transparency`` (flows with a
transparent background), ``--seed`` (random seed), ``--z_axis`` (Z axis of the image),
and ``--dim`` (number of spatial dimensions of the model).

The GUI has its own flags (``--server``, ``--host``, ``--port``, and others), which are
not part of the options listed in :doc:`CLI <cli>`. For example, run the GUI server
headless for remote use with ``omnipose --server --host 0.0.0.0 --port 8765``.

:header-2:`All options`
-----------------------

You can print out the full list of options with ``omnipose --train -h`` (plain
``omnipose -h`` prints the options of the GUI launcher instead). There are a lot
of them, but with Omnipose we organized them into categories. See
:doc:`CLI <cli>` to browse a bit easier. As demonstrated above,
``input image arguments`` and ``output arguments`` are the most
relevant. See
`OmniSegger <https://github.com/tlo-bot/omnisegger>`__
for an example of how to use these options to integrate Omnipose as a
segmentation backend.
