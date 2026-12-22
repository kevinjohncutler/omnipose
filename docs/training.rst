.. include:: sinebow.rst

:sinebow16:`Training`
=====================

Begin a training round in a terminal using the following command template:

.. code-block:: 

    omnipose --train --use_gpu --dir <training image directory> \
             --img_filter <img_filter> --mask_filter <mask_filter> \
             --nchan <nchan> --all_channels --channel_axis <channel_axis> \
             --pretrained_model None --diameter 0 --nclasses 2 \
             --learning_rate 0.1 --RAdam --batch_size 16 --n_epochs <n_epochs>
 

.. note:: 
    Training should be done only via CLI. If image preprocessing is required, I highly suggest doing that in a script and saving to a new folder (as opposed to attempting preprocessing + training in one script/notebook). 


The main commands here are:

:bash:`omnipose` 
    calls ``__main__.py`` in ``omnipose``, which first loads the images in :bash:`--dir` and formats them. Then :bash:`--train` toggles on the training branch (versus evaluation). 
:bash:`--dir` 
    points to a folder of image and label pairs. With :bash:`--look_one_level_down`, you can let :bash:`--dir` point to a folder with subfolders. This can be very useful when training on several distinct subsets of ground truth data. 

:bash:`--diameter` 
    should be set to :py:`0` (and is now :py:`0` by default) to disable rescaling. Any nonzero value turns rescaling on, but during training the value itself is not used: each training image is rescaled by its own measured mean cell diameter relative to the model's mean diameter of 30 (see :doc:`diameter`), which the CLI cannot change. See `Diameter and the Size Model`_. 

:bash:`--nchan`, :bash:`--nclasses` 
    define the number of image channels and the number of prediction classes. These should always be specified for **custom** models, as the defaults are `--nchan 1` (mono-channel images) and ``--nclasses 2`` (flow and distance field predictions). If you train a model with ``--nclasses 3`` (add the boundary field) or have multichannel images these will be in the model file name. Use these when running the model, too, both in CLI and in :class:`omnipose.models.OmniModel`. 

:bash:`--all_channels` 
    tells Omnipose to use all ``nchan`` channels for segmentation. The relatively complicated :bash:`--chan` and :bash:`--chan2` settings from Cellpose are still available for evaluation (only with :bash:`--nchan 2` and without :bash:`--all_channels`), but training ignores them, and I never use them. I highly recommend preprocessing your training set to have the channels you want to use (and for evaluation, do the same preprocessing in a script/notebook). 

:bash:`--channel_axis` 
    lets you specify where your channels are in your arrays. Conventional ordering is CYX for multichannel 2D images (:bash:`--channel_axis 0`). 
    :bash:`--channel_axis` defaults to :py:`None`, which lets Omnipose detect the channel axis automatically. RGB images will have :bash:`--channel_axis 2`. 

.. warning:: 
    Paths given to :bash:`--dir` or :bash:`--test_dir` must be absolute paths.


:header-2:`Hyperparameters`
---------------------------

It is best for reproducibility to explicitly choose hyperparameters at runtime rather than relying on defaults. 

:bash:`--RAdam` 
    selects the RAdam optimizer (versus the default SGD). I found RAdam to be a bit faster and more stable compared to SGD and other optimizers. 

:bash:`--learning_rate` 
    controls the optimizer step size. 

:bash:`--batch_size` 
    controls the number of images the network sees for each step (with the last batch being smaller if the number of images is not evenly divisible by :py:`batch_size`). A random crop is selected from each image (see :bash:`--tyx`). This means that only a portion of each image is seen during a given epoch. Smaller batches can sometimes lead to better generalization. Larger batches can lead to better stability. I have found that it does not make a very large difference in model performance, but larger batches can train faster. With :bash:`--gpus`, this is the batch size on each GPU. 

:bash:`--tyx` 
    controls the crop size for selecting a sample from each training image (see :ref:`image-dimensions`). 

:bash:`--n_epochs` 
    controls how many times the network is shown the full dataset. I usually do 4000. 

:bash:`--num_workers` 
    sets the number of dataloader worker processes (the CLI default, :py:`0`, prepares batches in the main process). Preprocessing batches for training is a CPU bottleneck, and parallel workers help a lot with that. This is only a benefit when you have more images in your training set than cores on your machine. 

:header-2:`Faster training`
---------------------------
These options need a GPU. For 2D training on an NVIDIA GPU, a good starting point is ``--amp --cuda_graph --gpu_augment``. On a Mac, ``--gpu_augment`` works too. 

:bash:`--ndtorch`, :bash:`--no-ndtorch` 
    trains with the faster layers of the `ndtorch <https://github.com/kevinjohncutler/ndtorch>`_ package. On by default when it is installed (``pip install "omnipose[fast]"``). The saved model is the same kind of PyTorch model either way. 

:bash:`--amp`, :bash:`--no-amp` 
    turn mixed precision on or off. It is on by default in 3D and off in 2D. In our tests it matched the quality of full precision in both. 

:bash:`--cuda_graph` 
    (NVIDIA) records each training step once and replays it, which removes most of the CPU's work. It helps most in 2D with :bash:`--amp`. 

:bash:`--gpu_augment` 
    augments whole batches on the GPU and keeps the training images there. This is often the largest saving in 2D. 

:bash:`--graph_aug`, :bash:`--no-graph_aug` 
    transforms the affinity graph of each image instead of its labels and links, which keeps cells that touch themselves intact. On by default in 2D. It is not available in 3D. 

:bash:`--compile`, :bash:`--no-compile` 
    runs the network through ``torch.compile``. On by default for long runs: at least 5000 training steps in 2D on an NVIDIA GPU, or 1000 on a Mac. It is off in 3D on NVIDIA GPUs. For runs of more than about an hour on an NVIDIA GPU, Omnipose instead times a few steps with and without it, once for each GPU and network, and remembers which was faster. Set ``OMNIPOSE_STEP_TUNING=0`` to skip this. The first run with new settings takes up to two minutes longer to start. 

:bash:`--gpus` 
    (NVIDIA) trains on several GPUs: a count (``--gpus 2``) or device numbers (``--gpus 0,1``). :bash:`--batch_size` applies to each GPU and the learning rate is not rescaled, so two GPUs take half as many steps per epoch. Without this option, a machine with several GPUs uses DataParallel if a quick test shows it is faster than one GPU. 

:header-2:`Model saving`
---------------------------
You can choose how often to save your models with ``--save_every <n>``. This overwrites the model every time. To save a new model each ``n`` epochs, you can use ``--save_each`` (useful for debugging / comparing across epochs). 

    
:header-2:`Other training flags`
---------------------------------

:bash:`--test_dir` 
    folder of test image and label pairs (optional). 
:bash:`--min_train_masks` 
    minimum number of masks a training image must have to be used (default :py:`1`). The CLI only applies it with :bash:`--logits`; otherwise it passes :py:`0`. 
:bash:`--no_save` 
    trains without saving model checkpoints. 
:bash:`--links` 
    searches for and uses ``<base>_links.txt`` files for multi-label objects. 
:bash:`--affinity_field` 
    uses the summed affinity instead of the distance field. 
:bash:`--sym_kernels`, :bash:`--symmetry_weight` 
    enforce symmetric convolution kernels after each optimizer step, and turn on the flip-consistency penalty (any value above :py:`0`). The penalty is off by default: in our tests it made segmentation worse and took about 40% of the step time. 
:bash:`--seed`, :bash:`--deterministic` 
    set a random seed for reproducible runs, and force deterministic GPU behavior (slower). 
:bash:`--dim` 
    the number of spatiotemporal dimensions of the images (default :py:`2`; see :ref:`training-3d`). 

.. note:: 
    These flags are parsed but have no effect: :bash:`--residual_on`, :bash:`--style_on`, :bash:`--concatenation`, :bash:`--kernel_size`, :bash:`--scale_factor`, :bash:`--dilation`, :bash:`--checkpoint`, :bash:`--dropout`, and :bash:`--allow_blank_masks`. Training also ignores :bash:`--chan`, :bash:`--chan2`, and :bash:`--stitch_threshold`. 

:header-2:`Training data`
-------------------------
Your training set should consist of at least two tuples of images, labels, and (optionally) label link files. 

:header-3:`File naming conventions`
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Each tuple of images and labels should be formatted as :py:`<base><img_filter>.<img_ext>`, :py:`<base><mask_filter>.<mask_ext>`, and (optionally) :py:`<base>_links.txt`. :py:`base` can be any string. The :py:`img_filter` defaults to an empty string :py:`''` and the  :py:`mask_filter` defaults to :py:`_masks`. These can be arranged in a single training folder: 

.. code-block:: text
    :class: h3

    folder/
    ├── A.tif
    ├── A_masks.tif
    ├── B.tif
    ├── B_masks.tif
    └── ...

Or in subfolders (when using :bash:`--look_one_level_down`):

.. code-block:: text
    :class: h3

    folder/
    ├── subfolder_1/
    │   ├── A.tif
    │   └── A_masks.tif
    ├── subfolder_2/
        ├── B.tif
        ├── B_masks.tif
        └── ...
    └── ...

If you use the :bash:`--img_filter` option (:bash:`--img_filter img` in this case), the suffix only goes on image files:

.. code-block:: text
    :class: h3

    folder/
    ├── A_img.tif
    ├── A_masks.tif
    ├── B_img.tif
    ├── B_masks.tif
    └── ...

:header-3:`File extensions`
^^^^^^^^^^^^^^^^^^^^^^^^^^^
Microscopy images should generally be saved in a lossless format like PNG or TIF. Instance label matrices may likewise be stored as images in either PNG or TIF. Note that TIF supports up to 32 bits per channel whereas PNG only supports 16. That said, if you have more than :math:`2^{16}-1 = 65535` labels in one image, you should definitely be cropping your images into several smaller images. 

.. _image-dimensions:

:header-3:`Image dimensions`
^^^^^^^^^^^^^^^^^^^^^^^^^^^^
You should aim to make training images of roughly size :py:`(512,512)`. During training, the :py:`tyx` parameter (set to :py:`224,224` by default in 2D and :py:`128,128,128` in 3D) controls the size of warped image crops in each batch shown to the network. Although the true rectangular patch selected from each image in a batch has randomly expanded or contracted dimensions (each axis is scaled by a random factor that averages 1 and lies between :py:`0.5` and :py:`2` without rescaling, or between :py:`1/1.5` and :py:`1.5` with rescaling), you should aim to have the `tyx` dimensions roughly half that of the images in the training set. If much smaller, then each image will not be sufficiently covered during an epoch (requiring more epochs to converge). Larger ``tyx`` will just slow down training and possibly hurt generalizability. 

If an image dimension is substantially larger than 512 px, subdivide it along that axis. For example, :py:`(2048,2048)` images should be split into 16 :py:`(512,512)` images (4 along each axis). Smaller images are far easier to annotate correctly. 

If your image dimensions are substantially smaller than 512 px, you can instead decrease the :py:`tyx` parameter. For example, if your training images are around size :bash:`(256,256)`, then I would recommend the CLI flag :bash:`--tyx 128,128`. 

.. note:: 
    The `tyx` tuple elements must be evenly divisible by 8 (for U-net downsampling).  

:header-3:`Object density`
^^^^^^^^^^^^^^^^^^^^^^^^^^^
As a general rule, you want to train on images with densely packed objects. This is to balance the foreground class to the background class. In other words, we want Omnipose to focus on predicting good output in foreground regions rather than zero output in background regions. If your images have a lot of useless background, *crop out* just the denser regions. This can be done automatically if you can segment clusters/microcolonies of cells: crop them out of the image and join the crops into an ensemble image using a rectangle packing algorithm. Training on these images allows Omnipose to see the same number of cells but a lot faster, as it does not waste time looking at too much background. 


:header-3:`Ground truth quality`
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
*Garbage in, garbage out.* It is better to have fewer images with meticulously crafted, consistent labels than many images with sloppy labels. Your labels should...

#. be based on supplemental channels wherever the primary channel is ambiguous
#. be label matrices, not semantic (binary) masks
#. not miss a single cell
#. extend to cell boundaries
#. meet each other at cell interfaces

You will probably spend 10x more time annotating ground truth images than acquiring them, so it is worth putting in the effort to find a membrane dye that does not conflict with main channel(s) on which your model will be trained. This is purely for the purposes of having a physiological reference for the ground truth of cell extent and cell septation, not for training the segmentation model. 

.. tip:: 
    If using a transmissive modality like phase contrast or brightfield or DIC, use the same filter cube as your fluorescence channel. This usually removes any offset between the channels. Otherwise, be sure to do multimodal registration between the channels. 

.. _transfer-learning:

:header-2:`Transfer learning`
-----------------------------

You can use :bash:`--pretrained_model None` to train from scratch or :bash:`--pretrained_model <model path>` to start from an existing model. Once a model is initialized and trained, you **cannot** change its structure. This is defined by :py:`nchan` (the number of channels used for segmentation), :py:`nclasses` (the number of prediction classes), and :py:`dim` (the dimension of the images). **You must use precisely the same** :py:`nchan`\ **,** :py:`nclasses`\ **, and** :py:`dim` **that were used to train the existing model.** See :doc:`models` for a table of the pretrained model parameters. 


.. _Diameter and the Size Model:

:header-2:`Diameter and rescaling`
----------------------------------

The Cellpose pretrained models are trained using resized images so that the cells have the same median diameter across all images.
If you choose to use a pretrained model, then this fixed median diameter is used. **Omnipose models are generally not trained with rescaling.** ``cyto2_omni`` is the exception, as its images are extremely diverse in size. 

If you choose to train from scratch, any nonzero :bash:`--diameter` turns on rescaling so that each image's mean cell diameter matches the model's mean diameter of 30 pixels (the value you pass is not used), and :py:`0` disables rescaling. The ``cyto``, ``cyto2``, and ``cyto2_omni`` models were trained with a diameter of 30 pixels and the `nuclei` model was trained with a diameter of 17 pixels.

Omnipose 2 has no ``SizeModel`` and no :bash:`--train_size` flag, so it cannot learn to predict the diameter. If your target images vary a lot in cell size, set ``diameter`` per run when you evaluate (see :doc:`settings`).


:header-2:`Examples`
--------------------

To train on cytoplasmic images (cyto and nuclei channels) starting with a pretrained model from omnipose (cyto or nuclei), first preprocess your images to two channels (cytoplasm first, nucleus second), because training ignores :bash:`--chan` and :bash:`--chan2`:

::
    
    omnipose --train --dir <train_path> --pretrained_model cyto --nchan 2 --all_channels

You can train from scratch as well:

::

    omnipose --train --dir <train_path> --pretrained_model None


You can also specify the full path to a pretrained model to use:

::

    omnipose --train --dir <train_path> --pretrained_model <model_path>


To train the ``bact_phase_omni`` model from scratch using the same parameters from the Omnipose paper, download the dataset and run

::

    omnipose --train --use_gpu --dir <bacterial_dataset_directory> --mask_filter _masks \
             --n_epochs 4000 --pretrained_model None --learning_rate 0.1 --diameter 0 \
             --batch_size 16  --RAdam --nclasses 3

.. _training-3d:

:header-2:`Training 3D models`
------------------------------

.. include:: ../README.rst
   :start-after: .. 3d_omnipose_body
   :end-before: .. _3d_omnipose_stop:
