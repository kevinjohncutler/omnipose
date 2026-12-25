from .imports import *
from .types import none_or_str


def get_arg_parser():
    """Parse command line arguments for omnipose main function.

    Note: this function has to be in a separate file to allow autodoc to work for CLI.
    The autodoc_mock_imports in conf.py does not work for sphinx-argparse sometimes,
    see https://github.com/ashb/sphinx-argparse/issues/9#issue-1097057823
    """
    parser = argparse.ArgumentParser(usage="%(prog)s [image args] [model args] [...]")

    # settings for locating and formatting images
    input_img_args = parser.add_argument_group("input image arguments")
    input_img_args.add_argument("--dir",
                                default=[],
                                type=str, help="folder containing data on which to run or train")
    input_img_args.add_argument("--look_one_level_down", action="store_true",
                                help="run processing on all subdirectories of current folder")
    input_img_args.add_argument("--img_filter", default="", type=str, help="filter images by this suffix")
    input_img_args.add_argument("--channel_axis", default=None, type=int,
                                help="axis of image which corresponds to image channels")
    input_img_args.add_argument("--z_axis", default=None, type=int,
                                help="axis of image which corresponds to Z dimension")
    input_img_args.add_argument("--chan", default=0, type=int,
                                help="channel to segment; 0: GRAY, 1: RED, 2: GREEN, 3: BLUE. Default: %(default)s")
    input_img_args.add_argument("--chan2", default=0, type=int,
                                help=("nuclear channel (if cyto, optional); 0: NONE, 1: RED, "
                                      "2: GREEN, 3: BLUE. Default: %(default)s"))
    input_img_args.add_argument("--invert", action="store_true", help="invert grayscale channel")
    input_img_args.add_argument("--all_channels", action="store_true",
                                help="use all channels in image if using own model and images with special channels")
    input_img_args.add_argument("--dim", default=None, type=int,
                                help="number of spatiotemporal dimensions of images (not counting channels), for a new model. "
                                     "Default: 2. A saved model knows its own.")

    # model settings
    model_args = parser.add_argument_group("model arguments")
    model_args.add_argument("--pretrained_model", required=False, default=None,
                            type=none_or_str, help="model to use: a built-in name, the path to your own, or the name of one "
                                                    "added with --add_model. Needed to segment images. With --train, None starts a "
                                                    "new model")
    model_args.add_argument("--arch", default=None, choices=["unet", "eq-unet"],
                            help="network for a new model. Default: eq-unet (rotation- and flip-equivariant) in 3D, unet in 2D. "
                                 "Saved models load with their own network.")
    model_args.add_argument("--add_model", default=None, type=str, metavar="FILE",
                            help="copy your own model to the model folder, so that --pretrained_model and the viewer know it by name")
    model_args.add_argument("--nclasses", default=None, type=int,
                            help="number of abstract prediction classes of a new model (2 = distance + flow, 3 = + boundary). "
                                 "Default: 2. A saved model knows its own.")
    model_args.add_argument("--nchan", default=None, type=int,
                            help="number of image channels of a new model. Default: 1. A saved model knows its own.")
    model_args.add_argument("--kernel_size", default=2, type=int,
                            help="kernel size for maskpool. Starts at 2, higher means more aggressive downsampling (currently has no effect).")
    model_args.add_argument("--scale_factor", default=2, type=int,
                            help="scale factor for upscaling / downscaling (currently has no effect)")
    model_args.add_argument("--dilation", default=1, type=int,
                            help="dilation for convolutions in model (currently has no effect)")
    model_args.add_argument("--nsample", default=None, type=int,
                            help="number of up or down sampling layers in a new model. Default: 4")
    model_args.add_argument("--logits", action="store_true",
                            help="use logits for all prediction classes")
    model_args.add_argument("--omni", dest="omni", action="store_true",
                            help="use Omnipose mask reconstruction features")
    model_args.add_argument("--no_omni", dest="omni", action="store_false",
                            help="disable Omnipose mask reconstruction features")

    # algorithm settings
    algorithm_args = parser.add_argument_group("algorithm arguments")
    algorithm_args.add_argument("--affinity_seg", action="store_true",
                                help="use new affinity segmentation algorithm (disabled by default)")
    algorithm_args.add_argument("--cluster", action="store_true",
                                help="DBSCAN clustering. Reduces oversegmentation of thin features (disabled by default)")
    algorithm_args.add_argument("--no_suppress", action="store_true",
                                help=("Euler integration 1/t suppression reduces oversegmentation but can give "
                                      "undersegmentation in 3D; this flag disables it."))
    algorithm_args.add_argument("--fast_mode", action="store_true",
                                help="same as --no_resample (Omnipose models do not use network averaging)")
    algorithm_args.add_argument("--no_resample", action="store_true",
                                help="run dynamics at the rescaled size (faster for images with large diameters); masks are returned at that size")
    algorithm_args.add_argument("--tile", action="store_true",
                                help="run the network on overlapping tiles, for images or volumes too large for the GPU memory")
    algorithm_args.add_argument("--bsize", default=None, type=int,
                                help="tile size in pixels with --tile. In 3D, 96 to 128 needs far less memory than the default. Default: 224")
    algorithm_args.add_argument("--no_net_avg", action="store_true",
                                help="run 1 network instead of averaging 4 (only for the Cellpose models cyto, nuclei, and cyto2 with --no_omni)")
    algorithm_args.add_argument("--no_interp", action="store_true",
                                help="do not interpolate when running dynamics (was default)")
    algorithm_args.add_argument("--do_3D", action="store_true",
                                help="process images as 3D stacks of images (nplanes x nchan x Ly x Lx)")
    algorithm_args.add_argument("--diameter", required=False, default=0.0, type=float,
                                help="cell diameter, 0 disables rescaling. Default: %(default)s")
    algorithm_args.add_argument("--rescale", required=False, default=None, type=float,
                                help="image rescaling factor (r = model diameter / diameter; r > 1 upsamples)")
    algorithm_args.add_argument("--stitch_threshold", required=False, default=0.0, type=float,
                                help="compute masks in 2D then stitch together masks with IoU >= stitch_threshold across planes. Default: %(default)s")
    algorithm_args.add_argument("--flow_threshold", default=0.4, type=float,
                                help="flow error threshold, 0 turns off this optional QC step. Default: %(default)s")
    algorithm_args.add_argument("--mask_threshold", default=0, type=float,
                                help="mask threshold, default is 0, decrease to find more and larger masks")
    algorithm_args.add_argument("--niter", default=None, type=float,
                                help="Number of Euler iterations, enter value to override Omnipose diameter estimation (under/over-segment)")
    algorithm_args.add_argument("--min_depth", default=1.5, type=float,
                                help="pixels move at full speed until they are this deep in their cell (predicted distance, in pixels), "
                                     "so that weak flow at cell edges does not merge cells. 0 turns this off. "
                                     "Not used with --affinity_seg. Default: %(default)s")
    algorithm_args.add_argument("--connectivity", default=None, type=int,
                                help="which converged pixels join into one mask: 1 = edge (2D) or face (3D) neighbors only, "
                                     "the number of dimensions = diagonal neighbors too (default)")
    algorithm_args.add_argument("--anisotropy", required=False, default=1.0, type=float,
                                help="anisotropy of volume in 3D (only with --do_3D). Default: %(default)s")
    algorithm_args.add_argument("--diam_threshold", required=False, default=12.0, type=float,
                                help="cell diameter threshold for upscaling before mask reconstruction, default 12")
    algorithm_args.add_argument("--exclude_on_edges", action="store_true",
                                help="discard masks which touch edges of image")
    algorithm_args.add_argument("--min_size", default=15, type=float,
                                help="minimum size for masks, helps if small debris is labeled. Default: %(default)s")
    algorithm_args.add_argument("--max_size", default=None, type=float,
                                help="maximum size for masks, helps if background patches are labeled")

    # output settings
    output_args = parser.add_argument_group("output arguments")
    output_args.add_argument("--save_png", action="store_true", help="save masks as png")
    output_args.add_argument("--save_tif", action="store_true", help="save masks as tif")
    output_args.add_argument("--no_npy", action="store_true", help="suppress saving of npy")
    output_args.add_argument("--savedir", default=None, type=str,
                             help="folder to which segmentation results will be saved (defaults to input image directory)")
    output_args.add_argument("--dir_above", action="store_true",
                             help="save output folders adjacent to image folder instead of inside it (off by default)")
    output_args.add_argument("--in_folders", action="store_true",
                             help="flag to save output in folders (off by default)")
    output_args.add_argument("--save_flows", action="store_true",
                             help="whether or not to save RGB images of flows when masks are saved (disabled by default)")
    output_args.add_argument("--save_ncolor", action="store_true",
                             help="whether or not to save minimal 'n-color' masks (disabled by default)")
    output_args.add_argument("--transparency", action="store_true",
                             help="store flows with background transparent (alpha=flow magnitude) (disabled by default)")

    # training settings
    training_args = parser.add_argument_group("training arguments")
    training_args.add_argument("--train", action="store_true", help="train network using images in dir")
    training_args.add_argument("--mask_filter",
                               default="_masks", type=str,
                               help="end string for masks to run on. Default: %(default)s")
    training_args.add_argument("--test_dir",
                               default=[], type=str, help="folder of test images and labels (optional); their loss is logged every --test_every epochs")
    training_args.add_argument("--test_every",
                               default=10, type=int, help="epochs between two evaluations of the test loss. Default: %(default)s")
    training_args.add_argument("--learning_rate",
                               default=0.2, type=float, help="learning rate. Default: %(default)s")
    training_args.add_argument("--n_epochs",
                               default=500, type=int, help="number of epochs. Default: %(default)s")
    training_args.add_argument("--batch_size",
                               default=8, type=int, help="batch size. Default: %(default)s")
    training_args.add_argument("--num_workers",
                               default=0, type=int, help="number of dataloader workers. Default: %(default)s")
    training_args.add_argument("--min_train_masks",
                               default=1, type=int,
                               help="minimum number of masks a training image must have to be used (only applied with --logits). Default: %(default)s")
    training_args.add_argument("--residual_on",
                               default=1, type=int, help="use residual connections (currently has no effect)")
    training_args.add_argument("--style_on",
                               default=1, type=int, help="use style vector (currently has no effect)")
    training_args.add_argument("--concatenation",
                               default=0, type=int,
                               help=("concatenate downsampled layers with upsampled layers "
                                     "(off by default which means they are added) (currently has no effect)"))
    training_args.add_argument("--save_every",
                               default=100, type=int, help="number of epochs to skip between saves. Default: %(default)s")
    training_args.add_argument("--model_name_out", default=None, type=str,
                               help="file name of the trained model. Default: made from the settings, the folder, and the time")
    training_args.add_argument("--save_each", action="store_true",
                               help="save the model under a different filename per --save_every epoch for later comparison")
    training_args.add_argument("--no_save", action="store_true",
                               help="disable saving trained model checkpoints")
    training_args.add_argument("--RAdam", action="store_true", help="use RAdam instead of SGD")
    training_args.add_argument("--allow_blank_masks", action="store_true",
                               help="also train on images without cells, and on empty crops (default: such images are left out)")

    training_args.add_argument("--checkpoint", action="store_true",
                               help="turn on checkpoints to reduce memory usage (currently has no effect)")
    training_args.add_argument("--dropout", action="store_true", help="Use dropout in training (currently has no effect)")
    training_args.add_argument("--tyx",
                               default=None, type=str, help="list of yx, zyx, or tyx dimensions for training")
    training_args.add_argument("--links", action="store_true",
                               help="Search and use link files for multi-label objects.")
    training_args.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None,
                               help="Mixed-precision training (float16 autocast). Default: on for 3D on NVIDIA GPUs, off otherwise; --no-amp forces fp32.")
    training_args.add_argument("--cuda_graph", action="store_true",
                               help="Run each training step's forward, loss, and backward as a CUDA graph (NVIDIA "
                                    "GPUs), captured once per input shape. Helps most on short steps (2D, --amp).")
    training_args.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None,
                               help="Run the network through torch.compile while training. Default: on a Mac, on for runs of at least "
                                    "1000 steps; on NVIDIA GPUs, timed for runs of about 20 minutes or more and used if faster.")
    training_args.add_argument("--ndtorch", action=argparse.BooleanOptionalAction, default=None,
                               help="Train with ndtorch's Metal and Triton kernels in place of PyTorch's layers. On by "
                                    "default when ndtorch is installed; --no-ndtorch switches it off.")
    training_args.add_argument("--gpus", default=None, type=str,
                               help="Train on several GPUs with DistributedDataParallel, one process per GPU: a "
                                    "count (2) or device ids (0,1). --batch_size is per GPU. 1 = one GPU, no "
                                    "automatic DataParallel.")
    training_args.add_argument("--gpu_augment", action=argparse.BooleanOptionalAction, default=None,
                               help="Augment each batch on the GPU in the main process, batched, with the training "
                                    "images kept on the GPU; dataloader workers only fetch arrays (NVIDIA and Apple GPUs). "
                                    "On by default with --graph_aug; --no-gpu_augment switches it off.")
    training_args.add_argument("--sym_kernels", action="store_true",
                               help="Enforce symmetric convolution kernels after each optimizer step.")
    training_args.add_argument("--symmetry_weight", default=0.0, type=float,
                               help="Flip-consistency penalty: any value above 0 turns on extra flipped forward passes "
                                    "each step (about 40%% of the step time); 0 (default) relies on augmentation alone.")
    training_args.add_argument("--affinity_field", action="store_true",
                               help="Use summed affinity instead of distance field.")
    training_args.add_argument("--graph_aug", action=argparse.BooleanOptionalAction, default=None,
                               help="Augment the affinity graph directly instead of labels + links. On by default in 2D "
                                    "(2D only); --no-graph_aug augments labels + links.")
    training_args.add_argument("--graph_interp", default="vote", choices=["vote", "nearest"],
                               help="With --graph_aug: how the graph is resampled. vote: coverage vote over the four "
                                    "source pixels around each sample point; nearest: nearest neighbor. Default: %(default)s")
    training_args.add_argument("--graph_clean", default="complete", choices=["complete", "blocks", "support", "none", "redecide", "fg", "graph"],
                               help="With --graph_aug: how spurs of the warped graph are handled. complete: spurs and one-pixel bridges are "
                                    "completed where the original supports it and erased where safe; blocks: the result is built from fully "
                                    "connected 2 x 2 blocks (no spur possible); support: the mask pipeline's support rule; none: "
                                    "left alone; redecide, fg, graph: earlier variants, "
                                    "kept for comparison. Default: %(default)s")

    # settings for CPU vs GPU
    hardware_args = parser.add_argument_group("hardware arguments")
    hardware_args.add_argument("--use_gpu", action="store_true", help="use gpu if torch installed")
    hardware_args.add_argument("--gpu_number", default=None, type=int, help="set gpu number (if multiple are available)")
    hardware_args.add_argument("--deterministic", action="store_true",
                               help="force deterministic GPU behavior (slower)")

    # misc settings
    development_args = parser.add_argument_group("development arguments")
    development_args.add_argument("--verbose", action="store_true",
                                  help="flag to output extra information (e.g. diameter metrics) for debugging and fine-tuning parameters")
    development_args.add_argument("--testing", action="store_true",
                                  help="flag to suppress CLI user confirmation for saving output; for test scripts")
    development_args.add_argument("--timing", action="store_true",
                                  help="flag to output timing information for select modules")
    development_args.add_argument("--seed", default=None, type=int, help="random seed for reproducible runs")

    parser.set_defaults(omni=True)

    return parser
