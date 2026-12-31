# PyInstaller recipe for the standalone Omnipose app. Run it with packaging/build_mac.sh or build_win.ps1.
import importlib.util
import os
import struct
import sys
from PyInstaller.utils.hooks import collect_all, collect_submodules, copy_metadata

ROOT = os.path.dirname(SPECPATH)
NAME = "Omnipose"
from omnipose import __version__

datas, binaries, hidden = [], [], []
# packages that read their own source or web files, or load modules by name at run time
for pkg in ("omnipose", "ocdkit", "ncolor", "ndbscan", "ndtorch", "opencodecs", "imagecodecs", "cmap", "torchvf",
            "torchvision", "mgen"):
    if importlib.util.find_spec(pkg) is None:
        continue   # ndtorch is optional
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hidden += h
# plugins are looked up through package metadata (entry points)
for dist in ("omnipose", "ocdkit", "imageio"):
    datas += copy_metadata(dist)
hidden += collect_submodules("uvicorn") + ["edt", "fastremap"]
datas += [(os.path.join(ROOT, "docs", "test_files", "e1t1_crop.tif"), "samples"), (os.path.join(ROOT, "LICENSE"), ".")]

if sys.platform == "win32":
    # the downloaded PyTorch with NVIDIA support (nvidia.py) may import any standard module
    skip = ("idlelib", "lib2to3", "test", "tkinter", "turtle", "turtledemo", "antigravity", "this")
    hidden += [m for m in sys.stdlib_module_names if m not in skip and importlib.util.find_spec(m)]
    hidden += collect_submodules("unittest") + ["nvidia"]

a = Analysis(
    [os.path.join(SPECPATH, "launcher.py")],
    datas=datas, binaries=binaries, hiddenimports=hidden,
    # notebook, test, and other window toolkits that only come along as optional dependencies
    excludes=["cv2", "jedi", "IPython", "ipywidgets", "notebook", "jupyter", "pytest", "tkinter", "PyQt5", "PyQt6",
              "PySide6", "tensorboard", "omnipose.experimental"],
)
icon = os.environ.get("OMNIPOSE_ICNS")
if sys.platform == "win32":
    # an .ico file is a short header in front of a PNG of at most 256 x 256 pixels
    import imagecodecs
    import numpy as np
    from skimage.transform import resize
    with open(os.path.join(ROOT, "src", "omnipose", "gui", "icon.png"), "rb") as f:
        rgba = resize(imagecodecs.png_decode(f.read()), (256, 256), anti_aliasing=True)
    png = imagecodecs.png_encode((rgba * 255).round().astype(np.uint8))
    icon = os.path.join(workpath, "omnipose.ico")
    os.makedirs(workpath, exist_ok=True)
    with open(icon, "wb") as f:
        f.write(struct.pack("<HHHBBBBHHII", 0, 1, 1, 0, 0, 0, 0, 1, 32, len(png), 22) + png)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, exclude_binaries=True, name=NAME, console=False, upx=False, icon=icon)
coll = COLLECT(exe, a.binaries, a.datas, name=NAME, upx=False)
if sys.platform == "darwin":
    app = BUNDLE(
        coll, name=f"{NAME}.app", icon=icon, version=__version__,
        # the id that omnipose.gui gives its wrapper app, so both count as the same program
        bundle_identifier="com.omnipose.viewer",
        info_plist={
            "CFBundleShortVersionString": __version__,
            "LSApplicationCategoryType": "public.app-category.education",
            "LSMinimumSystemVersion": "15.0",
            "NSHighResolutionCapable": True,
            "NSRequiresAquaSystemAppearance": False,
            "NSAppTransportSecurity": {"NSAllowsLocalNetworking": True},
        },
    )
