"""Entry point of the standalone Omnipose app (see omnipose.spec).

The same launcher as ``omnipose`` from a pip install, with what a frozen app needs on top: worker processes that start
from the bundle, no code reloading, and none of the wrapper app that ocdkit makes for pip installs (this IS the app)."""
import multiprocessing
import os
import sys
import traceback
from pathlib import Path


def main():
    has_console = sys.stderr is not None
    if sys.platform == "win32":
        import nvidia
        if sys.argv[1:2] == ["--nvidia"]:
            sys.exit(nvidia.command(sys.argv[2:]))
        if os.environ.get(nvidia.FOLDER):
            nvidia.activate()              # before a worker process imports torch
    multiprocessing.freeze_support()   # a worker process re-runs this executable; this is where it turns into a worker
    here = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    sample = here / "samples" / "e1t1_crop.tif"
    if sample.is_file():
        os.environ.setdefault("OCDKIT_VIEWER_SAMPLE_IMAGE", str(sample))
    # the app folder must not change once it is signed, so caches go to the user's own folder
    if sys.platform == "darwin":
        cache = Path.home() / "Library" / "Caches" / "Omnipose"
    elif sys.platform == "win32":
        cache = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Omnipose" / "Cache"
    else:
        cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "omnipose"
    if sys.stdout is None or sys.stderr is None:   # a windowed program on Windows has no output, and printing would fail
        cache.mkdir(parents=True, exist_ok=True)
        log = open(cache / "omnipose.log", "w", encoding="utf-8", errors="replace", buffering=1)
        sys.stdout = sys.stdout or log
        sys.stderr = sys.stderr or log
    os.environ.setdefault("NUMBA_CACHE_DIR", str(cache / "numba"))
    os.environ.setdefault("MPLCONFIGDIR", str(cache / "matplotlib"))

    if sys.platform == "win32":
        try:
            if not sys.argv[1:] and not has_console:   # started with a double click
                nvidia.offer()
            nvidia.activate()
        except Exception:                  # the app works without it
            traceback.print_exc()

    from ocdkit.desktop import pinning
    if sys.platform == "win32":
        pinning._build_wrapper_exe = pinning._create_windows_shortcut = lambda app: None
    elif sys.platform == "darwin":
        pinning.setup_platform = lambda app: None
        pinning.relaunch_via_bundle = lambda app: None
        # setting the icon from code replaces the Dock's own rendering of the bundle icon with a flat picture
        pinning.set_window_icon = lambda app, **kw: None

    args = sys.argv[1:]
    from omnipose.__main__ import _wants_gui, main as omnipose_main
    if _wants_gui(args):
        args = [*args, "--no-reload"]
    omnipose_main(args)


if __name__ == "__main__":
    has_output = sys.stderr is not None
    try:
        main()
    except Exception:
        # PyInstaller shows an error window and waits for a click, which blocks a script that runs the app's command line
        if sys.platform != "win32" or not has_output:
            raise
        traceback.print_exc()
        sys.exit(1)
