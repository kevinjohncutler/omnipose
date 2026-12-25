"""Find, load, and save label files and segmentation results."""
from .imports import *
from .links import load_links
from skimage.transform import resize as skimage_resize


# I modified this work better with the save_masks function. Complexity added for subfolder and directory flexibility,
# and simplifications made because we can safely assume how output was saved.
# the one place it is needed internally 
def get_label_files(img_names, label_filter='_cp_masks', img_filter='', ext=None,
                    dir_above=False, subfolder='', parent=None, links=False):
    """Get the corresponding labels and flows for the given file images.

    If no extension is given, looks for TIF, TIFF, PNG, NPY, and NPZ, in this order. If multiple are present, the first
    is used; an image without a label file is left out, with a warning.
    If extension is given, no checks for file existence are made - useful for nonstandard output like txt or npy.

    Parameters
    ----------
    img_names : list of str
        list of full image file paths
    label_filter : str, default '_cp_masks'
        the label filter suffix, can be _flows, _ncolor, etc.
    img_filter : str, default ''
        the image filter suffix, e.g. _img
    ext : str, optional
        the label extension
        can be .tif, .png, .txt, etc.
    dir_above : bool, default False
        whether or not masks are stored in the image parent folder
    subfolder : str, default ''
        the name of the subfolder where the labels are stored
    parent : str or list, optional
        parent folder or list of folders where masks are stored, if different from images
    links : bool, default False
        whether or not to search for and return stored link files

    Returns
    -------
    label_paths : list of str
        label paths. With links=True, a tuple of this list and the list of link files (None where there is none).
    """

    nimg = len(img_names)
    label_base = [getname(i,suffix=img_filter) for i in img_names]
    
    # allow for the user to specify where the labels are stored, either as a single directory
    # or as a list of directories matching the length of the image list
    if parent is None:
        if dir_above: # for when masks are stored in the directory above (usually in subfolder)
            parent = [Path(i).parent.parent.absolute() for i in img_names]
        else: # for when masks are stored in the same containing forlder as images (usually not in subfolder)
            parent = [Path(i).parent.absolute() for i in img_names]
    
    elif not isinstance(parent, list):
        parent = [parent]*nimg
    
    if ext is None:
        label_paths = []
        extensions = ['.tif', '.tiff', '.png', '.npy', '.npz'] #order preference comes here 

        for p,b in zip(parent,label_base):            
            paths = [os.path.join(p,subfolder,b+label_filter+ext) for ext in extensions]
            found = [os.path.exists(path) for path in paths]
            nfound = np.sum(found)
            
            if nfound == 0:
                io_logger.warning('No TIF, TIFF, PNG, NPY, or NPZ labels of type {} found for image {}.'.format(label_filter, b))
            else:
                idx = np.nonzero(found)[0][0]
                label_paths.append(paths[idx])
                if nfound > 1:
                    io_logger.warning("""Multiple labels of type {} also 
                    found for image {}. Deferring to {} label.""".format(label_filter, b, extensions[idx]))
            
        
    else:
        label_paths = [os.path.join(p,subfolder,b+label_filter+ext) for p,b in zip(parent,label_base)]
    
    ret = [label_paths]

    if links:
        link_paths = []
        imfilters = ['',img_filter] # this allows both flow name conventions to exist in one folder 
        
        for p,b in zip(parent,label_base):            
            paths = [os.path.join(p,subfolder,b+'_links.txt') for imf in imfilters]
            found = [os.path.exists(path) for path in paths]
            nfound = np.sum(found)

            if nfound == 0:
                link_paths.append(None)
            else:
                idx = np.nonzero(found)[0][0]
                link_paths.append(paths[idx])
            
        ret += [link_paths]
    return (*ret,) if len(ret)>1 else ret[0]

# edited to allow omni to not read in training flows if any exist; flows computed on-the-fly and code expects this 
# futher edited to automatically find link files for boundary or timelapse flow generation 
def load_train_test_data(train_dir, test_dir=None, image_filter='', mask_filter='_masks',
                         unet=False, look_one_level_down=True, omni=False, do_links=True,
                         lazy=False):
    """Loads the training and optional test data for training runs.

    Parameters
    ----------
    train_dir : str
        folder with the training images and labels
    test_dir : str, optional
        folder with the test images and labels
    image_filter : str, default ''
        suffix of the image file names, e.g. _img
    mask_filter : str, default '_masks'
        suffix of the label file names
    unet : bool, default False
        not used
    look_one_level_down : bool, default True
        also use images in the subfolders of each folder
    omni : bool, default False
        not used
    do_links : bool, default True
        if False, link files are ignored
    lazy : bool, default False
        When True, return file paths instead of in-memory arrays.
        ``images`` and ``labels`` in the result will be lists of path
        strings; no imread calls are made.  The caller is responsible for
        loading and preprocessing on demand (e.g. inside DataLoader workers).

    Returns
    -------
    result : Result
        Named result that also unpacks in this order: ``images``, ``labels``, ``links``, ``image_names``,
        ``test_images``, ``test_labels``, ``test_links``, and ``image_names_test``.
    """

    image_names = get_image_files(train_dir, mask_filter, image_filter, look_one_level_down)
    nimg_train = len(image_names)

    label_names, link_names = get_label_files(
        image_names,
        label_filter=mask_filter,
        img_filter=image_filter,
        links=True,
    )
    links = [load_links(l) for l in link_names]

    if lazy:
        images = list(image_names)   # paths, not arrays
        labels = list(label_names)
    else:
        images = [imread(image_names[n]) for n in range(nimg_train)]
        labels = [imread(l) for l in label_names]

    if nimg_train == 1:
        io_logger.warning(
            "Single training image detected; duplicating it to reach batch size 2."
        )
        images = images * 2
        labels = labels * 2
        links = links * 2
        image_names = image_names * 2
        nimg_train = len(images)

    # testing data
    nimg_test = 0
    test_images, test_labels, test_links, image_names_test = None, None, [None], None
    if test_dir is not None:
        image_names_test = get_image_files(test_dir, mask_filter, image_filter, look_one_level_down)
        label_names_test, link_names_test = get_label_files(
            image_names_test,
            label_filter=mask_filter,
            img_filter=image_filter,
            links=True,
        )
        nimg_test = len(image_names_test)
        test_links = [load_links(link_names_test[n]) for n in range(nimg_test)]
        if lazy:
            test_images = list(image_names_test)
            test_labels = list(label_names_test)
        else:
            test_images = [imread(image_names_test[n]) for n in range(nimg_test)]
            test_labels = [imread(label_names_test[n]) for n in range(nimg_test)]

    # Allow disabling the links even if link files were found
    if not do_links:
        links = [None]*nimg_train
        test_links = [None]*nimg_test

    return Result(images=images, labels=labels, links=links,
                  image_names=image_names, test_images=test_images,
                  test_labels=test_labels, test_links=test_links,
                  image_names_test=image_names_test)



def masks_flows_to_seg(images, masks, flows, diams, file_names, channels=None):
    """Save output of model eval to be loaded in GUI.

    Can be list output (run on multiple images) or single output (run on single image).

    Saved to the image path without its extension, plus ``_seg.npy``.

    Parameters
    ----------
    images : (list of) 2D or 3D arrays
        input images
    masks : (list of) 2D arrays, int
        masks output from eval, where 0=NO masks; 1,2,...=mask labels
    flows : (list of) list of ND arrays
        flows output from eval
    diams : float or array
        diameters used for segmentation
    file_names : (list of) str
        names of files of images
    channels : list of int, optional
        channels used for segmentation, [0,0] if None
    """
    
    if channels is None:
        channels = [0,0]
    
    if isinstance(masks, list):
        if not isinstance(diams, (list, np.ndarray)):
            diams = diams * np.ones(len(masks), np.float32)
        for k, [image, mask, flow, diam, file_name] in enumerate(zip(images, masks, flows, diams, file_names)):
            channels_img = channels
            if channels_img is not None and len(channels) > 2:
                channels_img = channels[k]
            masks_flows_to_seg(image, mask, flow, diam, file_name, channels_img)
        return

    if len(channels)==1:
        channels = channels[0]
    
    flowi = []
    if flows[0].ndim==3:
        Ly, Lx = masks.shape[-2:]
        flowi.append(skimage_resize(flows[0], (Ly, Lx), order=0, preserve_range=True).astype(flows[0].dtype)[np.newaxis,...])
    else:
        flowi.append(flows[0])

    if flows[0].ndim==3:
        cellprob = (np.clip(normalize99(flows[2]), 0, 1) * 255).astype(np.uint8)
        cellprob = skimage_resize(cellprob, (Ly, Lx), order=0, preserve_range=True).astype(np.uint8)
        flowi.append(cellprob[np.newaxis,...])
        flowi.append(np.zeros(flows[0].shape, dtype=np.uint8))
        flowi[-1] = flowi[-1][np.newaxis,...]
    else:
        flowi.append((np.clip(normalize99(flows[2]), 0, 1) * 255).astype(np.uint8))
        flowi.append((flows[1][0]/10 * 127 + 127).astype(np.uint8))
    if len(flows)>2:
        flowi.append(flows[3])
        flowi.append(np.concatenate((flows[1], flows[2][np.newaxis,...]), axis=0))
    outlines = masks * masks_to_outlines(masks)
    base = os.path.splitext(file_names)[0]
    if masks.ndim==3:
        np.save(base+ '_seg.npy',
                    {'outlines': outlines.astype(np.uint16) if outlines.max()<2**16-1 else outlines.astype(np.uint32),
                        'masks': masks.astype(np.uint16) if outlines.max()<2**16-1 else masks.astype(np.uint32),
                        'chan_choose': channels,
                        'img': images,
                        'ismanual': np.zeros(masks.max(), bool),
                        'filename': file_names,
                        'flows': flowi,
                        'est_diam': diams})
    else:
        if images.shape[0]<8:
            np.transpose(images, (1,2,0))
        np.save(base+ '_seg.npy',
                    {'img': images,
                        'outlines': outlines.astype(np.uint16) if outlines.max()<2**16-1 else outlines.astype(np.uint32),
                     'masks': masks.astype(np.uint16) if masks.max()<2**16-1 else masks.astype(np.uint32),
                     'chan_choose': channels,
                     'ismanual': np.zeros(masks.max().astype(int), bool),
                     'filename': file_names,
                     'flows': flowi,
                     'est_diam': diams})    


# Now saves flows, masks, etc. to separate folders.
def save_masks(images, masks, flows, file_names, png=True, tif=False,
               suffix='', save_flows=False, outline_col=[1,0,0],
               save_ncolor=False, dir_above=False, in_folders=False, savedir=None,
               save_plot=True, omni=True, channel_axis=None, channels=None):
    """Save masks + nicely plotted segmentation image to png and/or tiff.

    In the file names below, ``NAME`` is the image file name without its extension:

    - if png, masks[k] for images[k] are saved to ``NAME_cp_masks.png``
    - if tif, masks[k] for images[k] are saved to ``NAME_cp_masks.tif``
    - if png and save_plot, the full segmentation figure is saved to ``NAME_cp_output.png``
    - if save_ncolor, the N-color labels are saved to ``NAME_cp_ncolor_masks.png``
    - if save_flows, the RGB flow picture and the flow field are saved to ``NAME_flows.tif`` and ``NAME_dP.tif``

    A suffix, if given, goes just before the extension. 3D masks and stacks are always saved as TIF.

    Parameters
    ----------
    images : (list of) 2D, 3D, or 4D arrays
        images input into the model
    masks : (list of) 2D arrays, int
        masks output from OmniModel.eval, where 0=NO masks; 1,2,...=mask labels
    flows : (list of) list of ND arrays
        flows output from OmniModel.eval
    file_names : (list of) str
        names of files of images
    png : bool, default True
        save the masks as PNG
    tif : bool, default False
        save the masks as TIF
    suffix : str, default ''
        text added to the end of each file name; a leading underscore is added if missing
    save_flows : bool, default False
        save the flows
    outline_col : list, default [1,0,0]
        not used
    save_ncolor : bool, default False
        save the N-color labels.
        ncolor is a 4 (or 5, if 4 takes too long) index version of the labels that
        is way easier to visualize than having hundreds of unique colors that may
        be similar and touch. Any color map can be applied to it (0,1,2,3,4,...).
    dir_above : bool, default False
        save to the parent of the image directory (ignored if savedir is given)
    in_folders : bool, default False
        sort the outputs into the subfolders ``masks``, ``ncolor_masks``, ``flows``, and ``cp_output``
    savedir : str, optional
        absolute path where images will be saved. Default is None (saves to image directory)
    save_plot : bool, default True
        save the segmentation figure (PNG option only)
    omni : bool, default True
        draw the figure for Omnipose results
    channel_axis : int, optional
        axis of the image that holds the channels, for the figure
    channels : list, optional
        not used
    """
    # Batch mode: ``file_names`` is the unambiguous signal — a single path
    # is a string / Path, a batch is a sequence of those. ``masks`` may be
    # a Python list, a stacked ndarray, or an ``ocdkit.io.Result``; ``flows``
    # is typically a list of per-image Result objects from ``model.eval``.
    # Iterating each via ``zip`` works for all three.
    if not isinstance(file_names, (str, bytes, os.PathLike)):
        for image, mask, flow, file_name in zip(images, masks, flows, file_names):
            save_masks(image, mask, flow, file_name, png=png, tif=tif, suffix=suffix, dir_above=dir_above,
                       save_flows=save_flows, outline_col=outline_col,
                       save_ncolor=save_ncolor, savedir=savedir, save_plot=save_plot,
                       in_folders=in_folders, omni=omni, channel_axis=channel_axis, channels=channels)
        return

    # make sure there is a leading underscore if any suffix was supplied
    if len(suffix):
        if suffix[0]!='_':
            suffix = '_'+suffix
        
    if masks.ndim > 2 and png and not tif:
        io_logger.warning('PNG files cannot hold 3D masks, saving TIF instead')
#     base = os.path.splitext(file_names)[0]
    
    if savedir is None: 
        if dir_above:
            savedir = Path(file_names).parent.parent.absolute() #go up a level to save in its own folder
        else:
            savedir = Path(file_names).parent.absolute()

    check_dir(savedir) 
            
    basename = os.path.splitext(os.path.basename(file_names))[0]
    if in_folders:
        maskdir = os.path.join(savedir,'masks')
        ncolordir = os.path.join(savedir,'ncolor_masks')
        flowdir = os.path.join(savedir,'flows')
        cpdir = os.path.join(savedir,'cp_output')
    else:
        maskdir = savedir
        ncolordir = savedir
        flowdir = savedir
        cpdir = savedir
    check_dir(maskdir) 

    exts = []
    if masks.ndim > 2:
        png = False
        tif = True
    if png:    
        if masks.max() < 2**16:
            masks = masks.astype(np.uint16) 
            exts.append('.png')
        else:
            png = False 
            tif = True
            io_logger.warning('found more than 65535 masks in each image, cannot save PNG, saving as TIF')
    
    if tif:
        exts.append('.tif')

    # format_labels will also automatically use lowest bit depth possible
    masks = ncolor.format_labels(masks) 
    if png:
        masks = masks.astype(np.uint16)     # PNG cannot hold the int32 that format_labels may return

    # save masks
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for ext in exts:
            
            imwrite(os.path.join(maskdir,basename + '_cp_masks' + suffix + ext), masks)
    
    SSNLoss = not (min(images.shape) > 3 and images.ndim >=3)
    
    if png and SSNLoss and save_plot:
        from .. import plot
        img = images.copy()
        # if img.ndim<3:
        #     img = img[:,:,np.newaxis]
        # elif img.shape[0]<8:
        #     np.transpose(img, (1,2,0))
        
        fig = plot.show_segmentation(None, img, masks, flows[0], 
                                     omni=omni, channel_axis=channel_axis, 
                                        hold=True)[0]
        check_dir(cpdir) 
        fig.savefig(os.path.join(cpdir,basename + '_cp_output' + suffix + '.png'), dpi=300)
        plt.close(fig)

    # ncolor labels (ready for color map application)
    if masks.ndim < 3 and save_ncolor:
        check_dir(ncolordir)
        #convert masks to minimal n-color reresentation 
        imwrite(os.path.join(ncolordir, basename + '_cp_ncolor_masks' + suffix + '.png'),
               ncolor.label(masks))
    
    # save RGB flow picture
    if masks.ndim < 3 and save_flows:
        check_dir(flowdir)
        imwrite(os.path.join(flowdir, basename + '_flows' + suffix + '.tif'), flows[0].astype(np.uint8))
        #save full flow data
        imwrite(os.path.join(flowdir, basename + '_dP' + suffix + '.tif'), flows[1]) 
    
