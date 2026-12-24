.. include:: sinebow.rst

:sinebow16:`Training`
=====================

Begin a training round in a terminal using the following command template:

.. code-block:: bash

    omnipose --train --use_gpu --dir <training image directory> \
             --img_filter <img_filter> --mask_filter <mask_filter> \
             --nchan <nchan> --all_channels --channel_axis <channel_axis> \
             --pretrained_model None --diameter 0 --nclasses 2 \
             --learning_rate 0.1 --batch_size 16 --n_epochs <n_epochs>
 

.. note:: 
    Training should be done only via CLI. If image preprocessing is required, I highly suggest doing that in a script and saving to a new folder (as opposed to attempting preprocessing + training in one script/notebook). 


The main commands here are:

:bash:`omnipose` 
    calls ``__main__.py`` in ``omnipose``, which runs the command line tool when you pass :bash:`--dir` or :bash:`--train` (with neither, it opens the GUI). :bash:`--train` toggles on the training branch (versus evaluation), which loads the images and labels in :bash:`--dir` and formats them. To list every flag, run ``omnipose --train --help``. 
:bash:`--dir` 
    points to a folder of image and label pairs. With :bash:`--look_one_level_down`, you can let :bash:`--dir` point to a folder with subfolders. This can be very useful when training on several distinct subsets of ground truth data. 

:bash:`--diameter` 
    should be set to :py:`0` (and is now :py:`0` by default) to disable rescaling. Any nonzero value turns on a deprecated rescaling of each training image by its own measured mean cell diameter (see :doc:`diameter`); the value itself is not used. See :ref:`diameter-and-rescaling`. 

:bash:`--nchan`, :bash:`--nclasses` 
    define the number of image channels and the number of prediction classes. The defaults for a new model are ``--nchan 1`` (mono-channel images) and ``--nclasses 2`` (flow and distance field predictions). ``--nclasses 3`` adds the boundary field. You only need them to train from scratch: a saved model knows its own values, both in CLI and in :class:`omnipose.models.OmniModel`. 

:bash:`--all_channels` 
    tells Omnipose to use all ``nchan`` channels for evaluation. Training always uses every channel, with or without this flag. The relatively complicated :bash:`--chan` and :bash:`--chan2` settings from Cellpose are still available for evaluation (without :bash:`--all_channels`), but training ignores them, and I never use them. I highly recommend preprocessing your training set to have the channels you want to use (and for evaluation, do the same preprocessing in a script/notebook). 

:bash:`--channel_axis` 
    lets you specify where your channels are in your arrays. Conventional ordering is CYX for multichannel 2D images (:bash:`--channel_axis 0`). 
    :bash:`--channel_axis` defaults to :py:`None`, which in training means grayscale (YX) or CYX images. If the channels come last, as in RGB images (YXC), you must pass :bash:`--channel_axis 2`; otherwise training stops with the error ``training data and labels are not the same shape``. 


:header-2:`Hyperparameters`
---------------------------

It is best for reproducibility to explicitly choose hyperparameters at runtime rather than relying on defaults. 

:bash:`--RAdam` 
    selects the RAdam optimizer (versus the default SGD). It was used to train ``bact_phase_omni``, but it is no longer recommended: with the new loss in 2.0, SGD converges faster on bacterial phase data. With :bash:`--RAdam`, the learning rate also stays constant for the whole run, and in our tests runs that ended at the full rate gave less reliable models. 

:bash:`--learning_rate` 
    controls the optimizer step size (default :py:`0.2`). With SGD, this is the peak rate: it rises from 0 over the first 10 epochs and is halved every 10 epochs over the last 90. Runs of 250 epochs or fewer halve it 10 times over their last 40%. 

:bash:`--batch_size` 
    controls the number of images the network sees for each step (default :py:`8`, minimum :py:`2`). If the number of images is not evenly divisible by :py:`batch_size`, the last batch is smaller, except with :bash:`--cuda_graph`, ``torch.compile``, or :bash:`--gpus`, which fill it up with repeated images. A random crop is selected from each image (see :bash:`--tyx`). This means that only a portion of each image is seen during a given epoch. Smaller batches can sometimes lead to better generalization. Larger batches can lead to better stability. I have found that it does not make a very large difference in model performance, but larger batches can train faster. With :bash:`--gpus`, this is the batch size on each GPU. 

:bash:`--tyx` 
    controls the crop size for selecting a sample from each training image (see :ref:`image-dimensions`). 

:bash:`--n_epochs` 
    controls how many times the network is shown the full dataset. I usually do 4000. 

:bash:`--num_workers` 
    sets the number of dataloader worker processes (the CLI default, :py:`0`, prepares batches in the main process). Parallel workers help when the CPU augments the images: in 3D, or with :bash:`--no-gpu_augment`. In 2D on a GPU, the GPU does this by default, so workers add little. 

:header-2:`Faster training`
---------------------------
These options need a GPU. For 2D training on an NVIDIA GPU, a good starting point is ``--amp --cuda_graph``. Batched GPU augmentation is already on by default in 2D, on NVIDIA GPUs and on Macs. 

:bash:`--ndtorch`, :bash:`--no-ndtorch` 
    trains with the faster layers of the `ndtorch <https://github.com/kevinjohncutler/ndtorch>`_ package. On by default on NVIDIA and Apple GPUs when it is installed. To install it, run ``pip install -e ".[fast]"`` in the cloned Omnipose folder (see :doc:`installation`). The saved model is the same kind of PyTorch model either way. 

:bash:`--amp`, :bash:`--no-amp` 
    turn mixed precision on or off. It is on by default for 3D training on NVIDIA GPUs and off everywhere else. In our tests it matched the quality of full precision in both 2D and 3D. Late in a long run, a step can overflow in half precision. Omnipose then repeats that step in full precision and says so in the log. If this happens often, use :bash:`--no-amp`. 

:bash:`--cuda_graph` 
    (NVIDIA) records each training step once and replays it, which removes most of the CPU's work. It helps most in 2D with :bash:`--amp`. 

:bash:`--gpu_augment`, :bash:`--no-gpu_augment`
    augments whole batches on the GPU and keeps the training images there. This is often the largest saving in 2D. On by default on NVIDIA and Apple GPUs whenever :bash:`--graph_aug` is on, which is the default in 2D. It needs ocdkit 0.0.10 or later: if the log says ``batched GPU augmentation is off``, update ocdkit.

:bash:`--compile`, :bash:`--no-compile` 
    runs the network through ``torch.compile``. With neither flag, Omnipose decides. On a Mac, it compiles runs of at least 1000 training steps. On an NVIDIA GPU, it times a few steps first (for runs of at least 500 steps). If the whole run would take more than about 20 minutes, it also times the compiled network and uses it if it is at least 3% faster. The timings are kept for each GPU, network, crop size, batch size, and precision, so this happens once, and that first run takes a few minutes longer to start. Set ``OMNIPOSE_STEP_TUNING=0`` to skip the timing: 2D runs of at least 5000 steps are then compiled and 3D runs are not. On NVIDIA GPUs, ``torch.compile`` needs the ``triton`` package, which PyTorch installs on Linux but not on Windows. 

:bash:`--gpus` 
    (NVIDIA) trains on several GPUs: a count (``--gpus 2``) or device numbers (``--gpus 0,1``). :bash:`--batch_size` applies to each GPU and the learning rate is not rescaled, so two GPUs take half as many steps per epoch. Without this option, a machine with several GPUs uses DataParallel if a quick test shows it is faster than one GPU. 

:header-2:`Model saving`
---------------------------
Models are saved in a ``models`` folder inside :bash:`--dir`. You can choose how often to save your models with ``--save_every <n>`` (default :py:`100`). This overwrites the model every time. To save a new model each ``n`` epochs, you can use ``--save_each`` (useful for debugging / comparing across epochs). The last 9 epochs are always saved, and each is also kept in its own file ending in ``_epoch_<number>``.

Each run also writes a log with the settings and every loss term, ``<model name>_train.log``, next to the model. The loss history (``<model name>_loss_history.json``) and a summary of the run (``<model name>_run.json``) go in :bash:`--dir`. Two helper commands read them:

:bash:`omnipose-loss-server`
    plots the loss history of each run in your browser: ``omnipose-loss-server <training image directory>``.

:bash:`omnipose-sweep-report`
    lists the runs in a folder, sorted by final loss, to compare settings: ``omnipose-sweep-report <training image directory>``.

    
:header-2:`Other training flags`
---------------------------------

:bash:`--arch`
    chooses the network for a new model: ``unet``, or ``eq-unet``, whose predictions rotate and flip exactly with the image. The default is ``eq-unet`` in 3D and ``unet`` in 2D. Omnipose lowers the learning rate for ``eq-unet`` by itself (to 1/16 for the 3D default), so you do not need to change :bash:`--learning_rate`. A saved model always loads with its own network.
:bash:`--graph_aug`, :bash:`--no-graph_aug`
    transforms the affinity graph of each image instead of its labels and links, which keeps cells that touch themselves intact. On by default in 2D. It is not available in 3D.
:bash:`--test_dir`
    folder of test image and label pairs (optional). Their loss is computed every :bash:`--test_every` epochs (default :py:`10`) and at the end, on the same crops each time and without training on them. It is printed, and saved as ``test_loss`` in the training log and in ``<model>_loss_history.json``, next to the training loss of every epoch. The test loss can be very large during the first epochs, because it uses the running averages of the batch normalization layers, as evaluation does, and these need some steps to settle. A lower loss does not always mean better masks, so also segment the held-out images and compare the masks.
:bash:`--model_name_out`
    file name for the trained model, which is saved in ``<dir>/models``. Without it, the name is made from the settings, the folder, and the time. To load the model by name later, add it with :bash:`omnipose --add_model <path>` (see :doc:`models`).
:bash:`--allow_blank_masks`
    also trains on images without any cells, and on empty crops of other images. Use it to teach the network what is not a cell. Without it, images without cells are left out with a warning, and a crop without cells is drawn again.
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
    set a random seed for reproducible runs, and force deterministic GPU behavior. :bash:`--deterministic` is much slower: it turns off cuDNN and turns on PyTorch's anomaly checks, and :bash:`--cuda_graph` is ignored with it. 
:bash:`--dim` 
    the number of spatiotemporal dimensions of the images (default :py:`2`; see :ref:`training-3d`). 

.. note:: 
    These flags are parsed but have no effect: :bash:`--residual_on`, :bash:`--style_on`, :bash:`--concatenation`, :bash:`--kernel_size`, :bash:`--scale_factor`, :bash:`--dilation`, :bash:`--checkpoint`, and :bash:`--dropout`. Training also ignores :bash:`--chan`, :bash:`--chan2`, :bash:`--all_channels`, :bash:`--invert`, :bash:`--verbose`, and :bash:`--stitch_threshold`. 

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
    │   ├── B.tif
    │   ├── B_masks.tif
    │   └── ...
    └── ...

If you use the :bash:`--img_filter` option (:bash:`--img_filter _img` in this case), the suffix only goes on image files:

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
You should aim to make training images of roughly size :py:`(512,512)`. During training, the :py:`tyx` parameter (set to :py:`224,224` by default in 2D and :py:`128,128,128` in 3D) controls the size of warped image crops in each batch shown to the network. Although the true rectangular patch selected from each image in a batch has randomly expanded or contracted dimensions (each axis is scaled by a random factor that averages 1 and lies between :py:`0.5` and :py:`2` without rescaling, or between :py:`1/1.5` and :py:`1.5` with rescaling), you should aim to have the :py:`tyx` dimensions roughly half that of the images in the training set. If much smaller, then each image will not be sufficiently covered during an epoch (requiring more epochs to converge). Larger ``tyx`` will just slow down training and possibly hurt generalizability. 

If an image dimension is substantially larger than 512 px, subdivide it along that axis. For example, :py:`(2048,2048)` images should be split into 16 :py:`(512,512)` images (4 along each axis). Smaller images are far easier to annotate correctly. 

If your image dimensions are substantially smaller than 512 px, you can instead decrease the :py:`tyx` parameter. For example, if your training images are around size :bash:`(256,256)`, then I would recommend the CLI flag :bash:`--tyx 128,128`. 

.. note:: 
    The :py:`tyx` tuple elements should be evenly divisible by 8 (for U-Net downsampling). Other values are rounded up to the next multiple of 8, with a warning. 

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

You will probably spend 10x more time annotating ground truth images than acquiring them, so it is worth putting in the effort to find a membrane dye that does not conflict with the main channel(s) on which your model will be trained. This is purely for the purposes of having a physiological reference for the ground truth of cell extent and cell septation, not for training the segmentation model. 

.. tip:: 
    If using a transmissive modality like phase contrast or brightfield or DIC, use the same filter cube as your fluorescence channel. This usually removes any offset between the channels. Otherwise, be sure to do multimodal registration between the channels. 

.. _transfer-learning:

:header-2:`Transfer learning`
-----------------------------

You can use :bash:`--pretrained_model None` to train from scratch or :bash:`--pretrained_model <model path>` to start from an existing model. Once a model is initialized and trained, you **cannot** change its structure. This is defined by :py:`nchan` (the number of channels used for segmentation), :py:`nclasses` (the number of prediction classes), and :py:`dim` (the dimension of the images). They are read from the file, so you do not need to pass them, and different values are ignored with a warning. Images with fewer channels than the model takes get blank ones, so you can fine-tune a two-channel model such as ``bact_phase_omni`` on grayscale images. See :doc:`models` for a table of the pretrained model parameters. 


.. _diameter-and-rescaling:

:header-2:`Diameter and rescaling`
----------------------------------

The Cellpose pretrained models are trained using resized images so that the cells have the same median diameter across all images.
**Omnipose models are generally not trained with rescaling.** ``cyto2_omni`` is the exception, as its images are extremely diverse in size. 

Leave :bash:`--diameter` at :py:`0` when you train, from scratch or from a pretrained model. Any nonzero value turns on rescaling so that each image's mean cell diameter matches the model's mean diameter of 30 pixels, or 17 pixels if you start from ``nuclei`` (the value you pass is not used). This rescaling is deprecated and logs a warning, because the augmentation already varies the scale of every crop. The ``cyto``, ``cyto2``, and ``cyto2_omni`` models were trained with a diameter of 30 pixels and the ``nuclei`` model was trained with a diameter of 17 pixels.

Omnipose 2 has no ``SizeModel`` and no :bash:`--train_size` flag, so it cannot learn to predict the diameter. If your target images vary a lot in cell size, set ``diameter`` per run when you evaluate (see :doc:`settings`).


:header-2:`Examples`
--------------------

To train on cytoplasmic images (cytoplasm and nucleus channels) starting with a pretrained Cellpose model (``cyto`` or ``nuclei``), first preprocess your images to two channels (cytoplasm first, nucleus second), because training ignores :bash:`--chan` and :bash:`--chan2`:

.. code-block:: bash

    omnipose --train --use_gpu --dir <train_path> --pretrained_model cyto

You can train from scratch as well:

.. code-block:: bash

    omnipose --train --use_gpu --dir <train_path> --pretrained_model None


You can also specify the full path to a pretrained model to use:

.. code-block:: bash

    omnipose --train --use_gpu --dir <train_path> --pretrained_model <model_path>


To train the ``bact_phase_omni`` model from scratch using the same parameters as in the Omnipose paper, download the dataset and run:

.. code-block:: bash

    omnipose --train --use_gpu --dir <bacterial_dataset_directory> --mask_filter _masks \
             --n_epochs 4000 --pretrained_model None --learning_rate 0.1 --diameter 0 \
             --batch_size 16  --RAdam --nclasses 3

.. _training-3d:

:header-2:`Training 3D models`
------------------------------

.. include:: ../README.rst
   :start-after: .. 3d_omnipose_body
   :end-before: .. _3d_omnipose_stop:
