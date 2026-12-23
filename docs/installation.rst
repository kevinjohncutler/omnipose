.. include:: sinebow.rst
.. include:: links.rst

:sinebow11:`Installation`
=========================

.. include:: ../README.rst
   :start-after: .. _install_start:
   :end-before: .. _install_stop:

.. warning::
   If you previously installed Omnipose, please run

   .. code-block::
   
      pip uninstall omnipose && pip cache remove omnipose

   to prevent version conflicts.

:header-2:`Python compatibility`
--------------------------------

.. include:: ../README.rst
   :start-after: .. _python_start:
   :end-before: .. _python_stop:
   
:header-2:`Pyenv versus Conda`
--------------------------------

.. include:: ../README.rst
   :start-after: .. _pyenv_start:
   :end-before: .. _pyenv_stop:

:header-2:`GPU support`
-----------------------

.. include:: ../README.rst
   :start-after: .. _gpu_start:
   :end-before: .. _gpu_stop:



:header-2:`Where are models stored?`
------------------------------------

To maintain compatibility with Cellpose, the pretrained Omnipose models are also downloaded to ``$HOME/.cellpose/models/``.
This path on linux is ``/home/USERNAME/.cellpose/models/``, on macOS ``/Users/USERNAME/.cellpose/models/``, and on Windows
``C:\Users\USERNAME\.cellpose\models\``. These models are downloaded the first time you 
try to use them, either on the command line, in the GUI, or in a notebook.

If you would like to download the models to a different directory
and are using the command line or the GUI, 
you will need to always set the environment variable ``CELLPOSE_LOCAL_MODELS_PATH`` before you run ``omnipose ...``
(thanks Chris Roat for implementing this!).

To set the environment variable in the command line/Anaconda prompt on windows run the following command modified for your path:
``set CELLPOSE_LOCAL_MODELS_PATH=C:/PATH_FOR_MODELS/``. To set the environment variable in the command line on 
linux, run ``export CELLPOSE_LOCAL_MODELS_PATH=/PATH_FOR_MODELS/``.

To set this environment variable when running Omnipose in a jupyter notebook, run 
this code at the beginning of your notebook before you import Omnipose:

::

   import os 
   os.environ["CELLPOSE_LOCAL_MODELS_PATH"] = "/PATH_FOR_MODELS/"

:header-2:`Common issues`
-------------------------

If you use conda and have errors related to OpenMP and libiomp5, then try 

::

   conda install nomkl

If you receive an error associated with **matplotlib**, try upgrading
it:

::

   pip install matplotlib --upgrade

If you receive the error: ``ImportError: _arpack DLL load failed``, then try uninstalling and reinstalling scipy:

::

   pip uninstall scipy
   pip install scipy

If you are having issues with the graphical interface, make sure you installed the ``[gui]`` extras (see above). 
Omnipose 2 requires Python 3.11 or later.

Continuous integration tests Omnipose on the latest Ubuntu, macOS, and Windows runners with Python 3.11 and 3.12.
Please post an issue if you have installation problems.
