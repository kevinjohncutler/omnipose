.. include:: sinebow.rst

:sinebow17:`Models`
==============================

All 2D models originally published in the Cellpose and Omnipose papers use :py:`nchan=2`. This is because Cellpose defaults are set to train models that use two channels for segmentation (usually cytoplasm and nucleus). Images without a second channel are just padded with :py:`0`\s. I think most users will train Omnipose on mono-channel images, so now :py:`nchan=1` by default.

.. tip:: 
    ``nchan``, ``nclasses``, and ``dim`` are choices you make when you train a **new** model. A saved model knows its own: Omnipose reads them from the file, for built-in models and for yours. 


Omnipose used to have a boundary prediction, so :py:`nclasses=3` (flow field, distance field, and boundary field in 2D). The current version of Omnipose no longer needs a boundary prediction, so new models use :py:`nclasses=2`. This is the default, on the command line and in Python. 

See the table below for named models and their corresponding ``nchan``, ``nclasses``. 

.. _pretrained-models:

:header-2:`Pretrained models`
-----------------------------
.. list-table:: 
    :header-rows: 1

    *   - model
        - ``nchan``
        - ``nclasses``
        - ``dim``
    *   - ``bact_phase_omni``
        - 2
        - 3
        - 2
    *   - ``bact_fluor_omni``
        - 2
        - 3
        - 2
    *   - ``cyto2_omni``
        - 2
        - 3
        - 2
    *   - ``worm_omni``
        - 2
        - 3
        - 2
    *   - ``worm_bact_omni``
        - 2
        - 3
        - 2
    *   - ``worm_high_res_omni``
        - 2
        - 3
        - 2
    *   - ``plant_omni``
        - 1
        - 3
        - 3
    *   - ``bact_phase_affinity``
        - 1
        - 2
        - 2
    *   - ``bact_phase_cp``
        - 2
        - 2
        - 2
    *   - ``bact_fluor_cp``
        - 2
        - 2
        - 2
    *   - ``plant_cp``
        - 2
        - 2
        - 2
    *   - ``worm_cp``
        - 2
        - 2
        - 2


.. note:: 
    You do not have to pass these values to load a model. If you pass one that does not match the file, it is ignored with a warning. 

:header-2:`Your own models`
---------------------------

Load a model you trained by its path: :py:`OmniModel(pretrained_model=<path to model>)`, or :bash:`--pretrained_model <path to model>`. To use it by name instead, like a built-in model, add it once: 

.. code-block:: bash

    omnipose --add_model <path to model>

This copies the file to the model folder (``~/.cellpose/models``) and adds its file name to the model list of the GUI. After that, :py:`OmniModel(model_type=<name>)` and :bash:`--pretrained_model <name>` find it. In Python, use :py:`omnipose.models.add_model(<path to model>, name=<name>)`. 

The Cellpose models (``cyto``, ``nuclei``, and ``cyto2``) all have :py:`nchan=2`, :py:`nclasses=2`, and :py:`dim=2` (3D Cellpose uses 2D models to approximate 3D output). This means that if you wanted to, you could train an Omnipose model based on a Cellpose model using these hyperparameters (see :ref:`transfer-learning`). 




