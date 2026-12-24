"""The ``omnipose`` command: train a model or segment a folder of images."""
from __future__ import annotations

import random

import matplotlib
import numpy as np
from tqdm import tqdm
import torch

from .imports import *
from .. import io, models, utils
from ..gpu import seed_all, get_device
from ..logger import TqdmToLogger
from ..utils import Result
from .parser import get_arg_parser

logger = logging.getLogger(__name__)


def confirm_prompt(question: str) -> bool:
    reply = None
    while reply not in ("", "y", "n"):
        reply = input(f"{question} (y/n): ").lower()
    return reply in ("", "y")


def parse_gpus(value):
    """Parse the ``--gpus`` value: None, a count (``"2"``), or comma-separated device ids (``"0,1"``)."""
    if value is None or str(value).strip() == "":
        return None
    value = str(value).strip()
    if "," in value:
        return [int(v) for v in value.split(",") if v.strip()]
    return int(value)


def _resolve_channels(args):
    if (args.nchan == 2 or args.chan or args.chan2) and not args.all_channels:
        return [args.chan, args.chan2]
    return None


def _resolve_model(args, device, norm_type: str):
    builtin_model = np.any([args.pretrained_model == s for s in models.MODEL_NAMES])
    if args.pretrained_model is not None and "omni" in args.pretrained_model:
        args.omni = True

    if builtin_model:
        return models.OmniModel(
            gpu=args.use_gpu,
            device=device,
            model_type=args.pretrained_model,
            omni=args.omni,
            net_avg=(not args.fast_mode and not args.no_net_avg),
            nclasses=args.nclasses,
            logits=args.logits,
            nsample=args.nsample,
            nchan=args.nchan,
            dim=args.dim,
            norm_type=norm_type,
        )

    # a path, None for a new model, or the name of a model added with --add_model; anything else raises
    return models.OmniModel(
        gpu=args.use_gpu,
        device=device,
        pretrained_model=args.pretrained_model,
        use_torch=True,
        arch=args.arch,
        omni=args.omni,
        net_avg=False,
        nclasses=args.nclasses,
        logits=args.logits,
        nsample=args.nsample,
        nchan=args.nchan,
        dim=args.dim,
        norm_type=norm_type,
    )


def _one_image(masks, flows):
    """The result of one file for the savers, which take a single image: eval returns one entry per 2D image, so a stack
    of images has one per plane."""
    if len(flows) == 1:
        return masks[0], flows[0]
    out = {}
    for k, axis in (("rgb", 0), ("dP", 1), ("dist", 0), ("p", 1)):
        planes = [getattr(f, k) for f in flows]
        same = all(p is not None and np.shape(p) == np.shape(planes[0]) for p in planes)
        out[k] = np.stack(planes, axis=axis) if same and np.ndim(planes[0]) > axis else planes
    return np.asarray(masks), Result(**out)


def _run_evaluation(args) -> None:
    if args.pretrained_model is None:
        # without this, a new network with random weights would run and save its output as masks
        raise SystemExit("Name the model to segment with, for example --pretrained_model bact_phase_omni, or give the path "
                         "to your own. To train a new model, add --train.")
    # figures only go to files here, so do not load a window toolkit, which can be missing or broken
    matplotlib.use("Agg")
    if args.tyx is not None:
        args.tyx = tuple(int(s) for s in args.tyx.split(","))

    if not args.testing:
        saving_something = (
            args.save_png
            or args.save_tif
            or args.save_flows
            or args.save_ncolor
        )
        if not saving_something and not confirm_prompt("Proceed without saving any outputs?"):
            sys.exit(0)

    device, _gpu_available = models.assign_device(args.use_gpu, args.gpu_number)
    norm_type = "batch"
    model = _resolve_model(args, device, norm_type)
    channels = _resolve_channels(args)

    image_names = io.get_image_files(
        args.dir,
        args.mask_filter,
        img_filter=args.img_filter,
        look_one_level_down=args.look_one_level_down,
    )
    if not image_names:
        raise ValueError(f"No images found under {args.dir}")

    cellpose_model = np.any([args.pretrained_model == s for s in models.CP_MODELS])
    if args.diameter == 0:
        diameter = None if cellpose_model else model.diam_mean
        logger.info("Estimating diameter for each image" if diameter is None else "Using model diam_mean")
    else:
        diameter = args.diameter
        logger.info("Using diameter %s for all images", diameter)

    tqdm_out = TqdmToLogger(logger, level=logging.INFO)
    for image_name in tqdm(image_names, file=tqdm_out):
        image = io.imread(image_name)
        masks, flows = model.eval(
            image,
            channels=channels,
            diameter=diameter,
            rescale_factor=args.rescale,
            do_3D=args.do_3D,
            net_avg=(not args.fast_mode and not args.no_net_avg),
            augment=False,
            tile=getattr(args, "tile", False),
            bsize=getattr(args, "bsize", None) or 224,
            stitch_threshold=getattr(args, "stitch_threshold", 0.0),
            resample=(not args.no_resample and not args.fast_mode),
            flow_threshold=args.flow_threshold,
            mask_threshold=args.mask_threshold,
            niter=args.niter,
            min_depth=args.min_depth,
            connectivity=args.connectivity,
            diam_threshold=args.diam_threshold,
            invert=args.invert,
            batch_size=args.batch_size,
            interp=(not args.no_interp),
            cluster=args.cluster,
            suppress=(not args.no_suppress),
            channel_axis=args.channel_axis,
            z_axis=args.z_axis,
            omni=args.omni,
            affinity_seg=args.affinity_seg,
            anisotropy=args.anisotropy,
            verbose=args.verbose,
            min_size=args.min_size,
            max_size=args.max_size,
            transparency=args.transparency,
            model_loaded=True,
        )
        masks, flows = _one_image(masks, flows)

        if args.exclude_on_edges:
            masks = utils.clean_boundary(
                masks,
                boundary_thickness=1,
                area_thresh=np.inf,
                cutoff=0.0,
            )
            utils.fastremap.renumber(masks, in_place=True)

        if not args.no_npy:
            io.masks_flows_to_seg(image, masks, flows, diameter, image_name, channels)

        if (
            args.save_png
            or args.save_tif
            or args.save_flows
            or args.save_ncolor
        ):
            io.save_masks(
                image,
                masks,
                flows,
                image_name,
                png=args.save_png,
                tif=args.save_tif,
                save_flows=args.save_flows,
                save_ncolor=args.save_ncolor,
                dir_above=args.dir_above,
                savedir=args.savedir,
                in_folders=args.in_folders,
                omni=args.omni,
                channel_axis=args.channel_axis,
                channels=channels,
            )


def _run_training(args) -> None:
    if args.tyx is not None:
        args.tyx = tuple(int(s) for s in args.tyx.split(","))
    if args.batch_size is not None and args.batch_size < 2:
        logger.warning("Batch size %s is too small; using 2 instead.", args.batch_size)
        args.batch_size = 2
    device, _gpu_available = models.assign_device(args.use_gpu, args.gpu_number)
    norm_type = "batch"

    test_dir = args.test_dir if len(args.test_dir) > 0 else None
    output = io.load_train_test_data(
        args.dir,
        test_dir=test_dir,
        image_filter=args.img_filter,
        mask_filter=args.mask_filter,
        look_one_level_down=args.look_one_level_down,
        omni=args.omni,
        do_links=args.links,
    )

    (
        images,
        labels,
        links,
        image_names,
        test_images,
        test_labels,
        test_links,
        image_names_test,
    ) = output

    model = _resolve_model(args, device, norm_type)
    save_path = None if args.no_save else os.path.realpath(args.dir)
    cpmodel_path = model.train(
        images,
        labels,
        links,
        test_data=test_images,
        test_labels=test_labels,
        test_links=test_links,
        learning_rate=args.learning_rate,
        channels=None,
        channel_axis=args.channel_axis,
        save_path=save_path,
        netstr=getattr(args, "model_name_out", None),
        save_every=args.save_every,
        save_each=args.save_each,
        do_rescale=(args.diameter != 0),
        n_epochs=args.n_epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        min_train_masks=args.min_train_masks if args.logits else 0,
        allow_blank_masks=getattr(args, "allow_blank_masks", False),
        test_every=getattr(args, "test_every", 10),
        SGD=(not args.RAdam),
        tyx=args.tyx,
        timing=args.timing,
        do_autocast=args.amp,
        cuda_graph=getattr(args, "cuda_graph", False),
        ndtorch=getattr(args, "ndtorch", None),
        compile=getattr(args, "compile", None),
        gpu_augment=getattr(args, "gpu_augment", None),
        gpus=parse_gpus(getattr(args, "gpus", None)),
        affinity_field=args.affinity_field,
        graph_aug=getattr(args, "graph_aug", None),
        graph_clean=getattr(args, "graph_clean", "complete"),
        graph_interp=getattr(args, "graph_interp", "vote"),
        sym_kernels=args.sym_kernels,
        symmetry_weight=args.symmetry_weight,
    )
    model.pretrained_model = cpmodel_path
    if save_path is None:
        logger.info("Model trained without saving checkpoints")
    else:
        logger.info("Model trained and saved to %s", cpmodel_path)


def main(argv: list[str] | None = None) -> None:
    """Run the ``omnipose`` command line: train a model or segment a folder of images."""
    args = get_arg_parser().parse_args(argv)
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        seed_all(args.seed)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        _, gpu_available = get_device()
        warn_only = bool(args.use_gpu and gpu_available)
        torch.use_deterministic_algorithms(True, warn_only=warn_only)
        torch.autograd.set_detect_anomaly(True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.enabled = False
    if args.add_model:
        path = models.add_model(args.add_model)
        name = os.path.basename(path)
        logger.info("Model added: use it with --pretrained_model %s, OmniModel(model_type=%r), or in the viewer", name, name)
    elif args.train:
        _run_training(args)
    else:
        _run_evaluation(args)
