# PyInstaller recipe for the standalone Omnipose app. Run it with packaging/build_mac.sh.
import os
import sys
from PyInstaller.utils.hooks import collect_all, collect_submodules, copy_metadata

ROOT = os.path.dirname(SPECPATH)
NAME = "Omnipose"
from omnipose import __version__

datas, binaries, hidden = [], [], []
# packages that read their own source or web files, or load modules by name at run time
for pkg in ("omnipose", "ocdkit", "ncolor", "ndbscan", "ndtorch", "opencodecs", "imagecodecs", "cmap", "torchvf",
            "torchvision", "mgen"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hidden += h
# plugins are looked up through package metadata (entry points)
for dist in ("omnipose", "ocdkit", "imageio"):
    datas += copy_metadata(dist)
hidden += collect_submodules("uvicorn") + ["edt", "fastremap"]
datas += [(os.path.join(ROOT, "docs", "test_files", "e1t1_crop.tif"), "samples"), (os.path.join(ROOT, "LICENSE"), ".")]

a = Analysis(
    [os.path.join(SPECPATH, "launcher.py")],
    datas=datas, binaries=binaries, hiddenimports=hidden,
    # notebook, test, and other window toolkits that only come along as optional dependencies
    excludes=["cv2", "jedi", "IPython", "ipywidgets", "notebook", "jupyter", "pytest", "tkinter", "PyQt5", "PyQt6",
              "PySide6", "tensorboard", "omnipose.experimental"],
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, exclude_binaries=True, name=NAME, console=False, upx=False)
coll = COLLECT(exe, a.binaries, a.datas, name=NAME, upx=False)
if sys.platform == "darwin":
    app = BUNDLE(
        coll, name=f"{NAME}.app", icon=os.environ.get("OMNIPOSE_ICNS"), version=__version__,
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
