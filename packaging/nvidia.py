"""NVIDIA support for the standalone Windows app, as an optional download.

The app contains the PyTorch that computes on the processor (PyTorch with NVIDIA support would add about 4 GB). On a
computer with an NVIDIA card, the app offers to download the same version of PyTorch with NVIDIA support from
PyTorch's own server, into the user's own folder. It is used only after a test computation on the card gave the right
numbers, and the test is repeated when the card or its driver changes. Whenever something is missing or fails, the app
computes on the processor.

    Omnipose.exe --nvidia status | install | remove"""
import ctypes
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

# the app is built with these versions too (build_win.ps1 reads them from here)
TORCH, TORCHVISION = "2.14.1", "0.29.1"
SERVER = "https://download-r2.pytorch.org/whl"
# newest first: the lowest driver and the range of card generations ("compute capability") that each build supports
BUILDS = {
    "cu130": dict(driver=(580, 0), cards=((7, 5), (99, 0)), size=1_990_608_063 + 6_566_385, files={
        f"torch-{TORCH}": "0a09031e93632d14ef49553acd6211ece3ae9cdc0969a369b8c24e3cc4d15be9",
        f"torchvision-{TORCHVISION}": "14d3195e5e657fef46d08de0d3470da03a983fa383d8aa279e36e47e95d991c6"}),
    "cu126": dict(driver=(560, 76), cards=((5, 0), (9, 0)), size=2_602_768_778 + 6_111_898, files={
        f"torch-{TORCH}": "97e3bc87ea74367518b740d912a7f5259c25a3c8115bf5916abee1d53ff115a4",
        f"torchvision-{TORCHVISION}": "ab045bfb0ac014b80afb478190d14c6f7d3b57ade0d1fcd6ffc07414a0266b96"}),
}
UNPACKED = 4_300_000_000
FOLDER = "OMNIPOSE_NVIDIA_FOLDER"   # set for the app's own worker and test processes


class Cancelled(Exception):
    pass


def root():
    return Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Omnipose" / "nvidia"


def cards():
    """(name, compute capability, driver version) of each NVIDIA card, from the library that comes with the driver."""
    system = Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "System32"
    try:
        nvml = ctypes.CDLL(str(system / "nvml.dll"))
    except OSError:
        return []
    if nvml.nvmlInit_v2():
        return []
    try:
        text = ctypes.create_string_buffer(96)
        count = ctypes.c_uint()
        if nvml.nvmlSystemGetDriverVersion(text, 96) or nvml.nvmlDeviceGetCount_v2(ctypes.byref(count)):
            return []
        driver, found = text.value.decode(), []
        for i in range(count.value):
            card, major, minor = ctypes.c_void_p(), ctypes.c_int(), ctypes.c_int()
            if (nvml.nvmlDeviceGetHandleByIndex_v2(i, ctypes.byref(card)) or nvml.nvmlDeviceGetName(card, text, 96)
                    or nvml.nvmlDeviceGetCudaComputeCapability(card, ctypes.byref(major), ctypes.byref(minor))):
                continue
            found.append((text.value.decode(), (major.value, minor.value), driver))
        return found
    finally:
        nvml.nvmlShutdown()


def choose(found):
    """The build for the first card (the one Omnipose uses), or None."""
    if not found:
        return None
    _, capability, driver = found[0]
    version = tuple(int(x) for x in driver.split(".")[:2])
    for tag, b in BUILDS.items():
        if version >= b["driver"] and b["cards"][0] <= capability <= b["cards"][1]:
            return tag
    return None


def folder(tag):
    return root() / f"{TORCH}-{tag}"


def _tested(tag):
    try:
        return json.loads((folder(tag) / "tested.json").read_text())
    except (OSError, ValueError):
        return None


def _use(path):
    # in front of the PyTorch inside the app. Worker processes get it through the environment.
    sys.path.insert(0, str(path))
    os.environ[FOLDER] = str(path)


def activate(report=print):
    """Use the downloaded PyTorch if it is there and works with this computer's card. Call before importing torch."""
    if sys.platform != "win32":
        return False
    if os.environ.get(FOLDER):
        _use(os.environ[FOLDER])
        return True
    found = cards()
    tag = choose(found)
    if tag is None or not folder(tag).is_dir():
        return False
    last = _tested(tag)
    now = [list(map(str, c)) for c in found]
    if last is None or last["cards"] != now:
        ok, text = self_test(folder(tag))
        last = {"cards": now, "ok": ok, "text": text}
        (folder(tag) / "tested.json").write_text(json.dumps(last))
    if not last["ok"]:
        report(f"NVIDIA support is not used, because its test failed: {last['text']}")
        return False
    _use(folder(tag))
    return True


def self_test(path):
    """Run the test in its own process: a library that does not fit can end the process without a Python error."""
    command = [sys.executable] if getattr(sys, "frozen", False) else [sys.executable, str(Path(__file__).with_name("launcher.py"))]
    try:
        p = subprocess.run([*command, "--nvidia", "test"], env={**os.environ, FOLDER: str(path)}, timeout=300, text=True,
                           stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, errors="replace",
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, str(e)
    text = (p.stdout.strip().splitlines() or [f"exit code {p.returncode}"])[-1]
    return p.returncode == 0, text


def _test():
    _use(os.environ[FOLDER])
    import torch
    import torchvision  # noqa: F401  its library must load together with this torch
    if not Path(torch.__file__).is_relative_to(os.environ[FOLDER]):
        raise RuntimeError(f"torch was loaded from {torch.__file__}")
    torch.manual_seed(0)
    for d in (2, 3):
        net = getattr(torch.nn, f"Conv{d}d")(2, 8, 3, padding=1)
        x = torch.randn(1, 2, *(32,) * d)
        expected = net(x)
        got = net.cuda()(x.cuda())
        got.square().sum().backward()
        if not torch.allclose(got.detach().cpu(), expected.detach(), atol=1e-4) or not net.weight.grad.isfinite().all():
            raise RuntimeError(f"wrong numbers in {d}D")
    print(f"{torch.cuda.get_device_name(0)} works with PyTorch {torch.__version__}")


def _download(url, sha256, target, progress, attempts=5):
    """Download to ``target``, going on where an earlier download stopped, and check the content."""
    part = target.with_suffix(".part")
    for attempt in range(attempts):
        have = part.stat().st_size if part.exists() else 0
        try:
            request = urllib.request.Request(url, headers={"Range": f"bytes={have}-", "User-Agent": "Omnipose"})
            try:
                reply = urllib.request.urlopen(request, timeout=60)
            except urllib.error.HTTPError as e:
                if e.code != 416:   # 416: nothing left to send
                    raise
                reply = None
            if reply is not None:
                with reply, open(part, "ab" if reply.status == 206 else "wb") as f:
                    progress(f.tell())
                    while block := reply.read(1 << 20):
                        f.write(block)
                        progress(f.tell())
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(2 ** attempt)
            continue
        digest = hashlib.sha256()
        with open(part, "rb") as f:
            while block := f.read(1 << 24):
                digest.update(block)
        if digest.hexdigest() == sha256:
            part.replace(target)
            return
        # a connection that ended early leaves a good first part, anything else is not worth keeping
        if reply is None or have + int(reply.headers.get("Content-Length", 0)) <= part.stat().st_size:
            part.unlink()
    raise OSError(f"the download of {target.name} is damaged")


def install(progress=lambda done, total, what: None, cancelled=lambda: False):
    """Download, unpack, and test. Returns what the test said, or raises."""
    tag = choose(cards())
    if tag is None:
        raise RuntimeError("There is no NVIDIA card that PyTorch supports, or its driver is too old.")
    build, base = BUILDS[tag], root()
    work, new = base / f"download-{tag}", base / f"new-{tag}"
    work.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(base).free + sum(f.stat().st_size for f in work.iterdir())
    if free < build["size"] + UNPACKED:
        raise RuntimeError(f"This needs {(build['size'] + UNPACKED) / 1e9:.0f} GB of free disk space for a moment.")

    def step(done, what):
        if cancelled():
            raise Cancelled
        progress(done, build["size"], what)

    wheels, done = [], 0
    for name, sha256 in build["files"].items():
        wheel = work / f"{name}.whl"
        if not wheel.exists():
            url = f"{SERVER}/{tag}/{name}%2B{tag}-cp312-cp312-win_amd64.whl"
            _download(url, sha256, wheel, lambda n: step(done + n, "Downloading"))
        done += wheel.stat().st_size
        wheels.append(wheel)
    shutil.rmtree(new, ignore_errors=True)
    for wheel in wheels:
        with zipfile.ZipFile(wheel) as z:
            for item in z.infolist():
                # only needed to compile programs against PyTorch
                if not item.filename.endswith(".lib") and not item.filename.startswith(("torch/include/", "torch/bin/")):
                    step(build["size"], "Unpacking")
                    z.extract(item, new)
    step(build["size"], "Testing")
    ok, text = self_test(new)
    if not ok:
        shutil.rmtree(new, ignore_errors=True)
        raise RuntimeError(f"The card did not pass the test: {text}")
    shutil.rmtree(folder(tag), ignore_errors=True)
    new.rename(folder(tag))
    found = [list(map(str, c)) for c in cards()]
    (folder(tag) / "tested.json").write_text(json.dumps({"cards": found, "ok": True, "text": text}))
    for other in base.iterdir():   # the downloaded files, and the versions of earlier apps
        if other.is_dir() and other != folder(tag):
            shutil.rmtree(other, ignore_errors=True)
    return text


def command(args):
    what = args[0] if args else "status"
    if what == "test":
        try:
            _test()
        except Exception as e:
            print(f"{type(e).__name__}: {str(e).strip().splitlines()[0] if str(e).strip() else ''}")
            return 1
        return 0
    if what == "install":
        shown = [None]

        def progress(done, total, stage):
            line = f"{stage} {100 * done // total}%" if stage == "Downloading" else stage
            if line != shown[0]:
                shown[0] = line
                print(line, flush=True)
        try:
            print(install(progress))
        except Exception as e:
            print(f"NVIDIA support was not installed. {e}")
            return 1
        return 0
    if what == "remove":
        shutil.rmtree(root(), ignore_errors=True)
        print("NVIDIA support is removed." if not root().exists() else "Close Omnipose first, then try again.")
        return int(root().exists())
    if what == "status":
        found = cards()
        for name, capability, driver in found:
            print(f"{name}, compute capability {capability[0]}.{capability[1]}, driver {driver}")
        tag = choose(found)
        if not found:
            print("No NVIDIA card was found.")
        elif tag is None:
            print("This card is not supported, or its driver is too old.")
        elif not folder(tag).is_dir():
            print(f"NVIDIA support ({tag}) is not installed.")
        else:
            print(f"NVIDIA support ({tag}) is installed. Last test: {(_tested(tag) or {}).get('text', 'not yet tested')}")
        return 0
    print("Use --nvidia status, install, or remove.")
    return 2


# ---- the windows ----------------------------------------------------------------------------------------------------
def _task_dialog(title, text, buttons, checkbox=None, timer=None):
    """A standard Windows dialog. ``buttons`` are {id: label}, ``timer(send)`` runs about 5 times a second and draws the
    progress bar. Returns (id of the button, whether the box is checked). Id 2 is also the close button."""
    from ctypes import wintypes as w
    callback_type = ctypes.WINFUNCTYPE(ctypes.c_long, w.HWND, w.UINT, w.WPARAM, w.LPARAM, ctypes.c_ssize_t)

    class Button(ctypes.Structure):
        _pack_ = 1
        _fields_ = [("id", ctypes.c_int), ("text", w.LPCWSTR)]

    class Config(ctypes.Structure):
        _pack_ = 1
        _fields_ = [("size", w.UINT), ("parent", w.HWND), ("instance", w.HINSTANCE), ("flags", w.DWORD),
                    ("common_buttons", w.DWORD), ("window_title", w.LPCWSTR), ("icon", ctypes.c_void_p),
                    ("title", w.LPCWSTR), ("text", w.LPCWSTR), ("n_buttons", w.UINT), ("buttons", ctypes.POINTER(Button)),
                    ("default_button", ctypes.c_int), ("n_radio", w.UINT), ("radio", ctypes.c_void_p),
                    ("default_radio", ctypes.c_int), ("checkbox", w.LPCWSTR), ("more", w.LPCWSTR),
                    ("more_open", w.LPCWSTR), ("more_closed", w.LPCWSTR), ("footer_icon", ctypes.c_void_p),
                    ("footer", w.LPCWSTR), ("callback", callback_type), ("callback_data", ctypes.c_ssize_t),
                    ("width", w.UINT)]

    send_message = ctypes.windll.user32.SendMessageW
    send_message.argtypes = [w.HWND, w.UINT, w.WPARAM, ctypes.c_void_p]

    def on_event(window, event, _wparam, _lparam, _data):
        if timer is not None and event == 4:   # TDN_TIMER
            def send(position=None, text=None, click=None):
                if position is not None:
                    send_message(window, 0x400 + 106, position, None)              # TDM_SET_PROGRESS_BAR_POS
                if text is not None:
                    send_message(window, 0x400 + 108, 0, ctypes.cast(ctypes.c_wchar_p(text), ctypes.c_void_p))   # content
                if click is not None:
                    send_message(window, 0x400 + 102, click, None)                 # TDM_CLICK_BUTTON
            timer(send)
        return 0

    listed = (Button * len(buttons))(*buttons.items())
    config = Config(size=ctypes.sizeof(Config), flags=0x8 | (0x200 | 0x800 if timer else 0), window_title="Omnipose",
                    title=title, text=text, n_buttons=len(buttons), buttons=listed, checkbox=checkbox,
                    callback=callback_type(on_event))
    button, checked = ctypes.c_int(), w.BOOL()
    show = ctypes.windll.comctl32.TaskDialogIndirect
    show.argtypes = [ctypes.POINTER(Config), ctypes.POINTER(ctypes.c_int), ctypes.c_void_p, ctypes.POINTER(w.BOOL)]
    show.restype = ctypes.HRESULT
    show(ctypes.byref(config), ctypes.byref(button), None, ctypes.byref(checked))
    return button.value, bool(checked.value)


def _install_window():
    """Install behind a progress window. Returns an error text, or None."""
    state = {"done": 0, "total": 1, "what": "Downloading", "error": None, "end": False}
    stop = threading.Event()

    def run():
        try:
            install(lambda done, total, what: state.update(done=done, total=total, what=what), stop.is_set)
        except Cancelled:
            pass
        except Exception as e:
            traceback.print_exc()
            state["error"] = str(e) or type(e).__name__
        state["end"] = True

    def timer(send):
        if state["end"]:
            send(click=2)
            return
        gb = f"{state['done'] / 1e9:.1f} of {state['total'] / 1e9:.1f} GB"
        text = {"Downloading": f"Downloading: {gb}", "Unpacking": "Unpacking..."}.get(state["what"], "Testing the card...")
        send(position=100 * state["done"] // state["total"], text=text)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    _task_dialog("Getting NVIDIA support", "Downloading...", {2: "Cancel"}, timer=timer)
    stop.set()
    thread.join(10)   # a download notices the cancel within one block
    return state["error"]


def offer():
    """Ask once per start whether to download NVIDIA support, if there is a card that could use it."""
    found = cards()
    tag = choose(found)
    declined = root() / "declined"
    # an installed one that failed its test is offered again: downloading it anew repairs damaged files
    works = tag is not None and folder(tag).is_dir() and (_tested(tag) or {"ok": True})["ok"]
    if tag is None or works or declined.exists():
        return
    size = BUILDS[tag]["size"] / 1e9
    button, never = _task_dialog(
        "Use your NVIDIA card?",
        f"Omnipose can segment faster with the card in this computer ({found[0][0]}). This needs a one-time download of "
        f"{size:.1f} GB from the PyTorch project. Without it, Omnipose computes on the processor.",
        {1: "Download", 2: "Not now"}, checkbox="Don't ask again")
    if button != 1:
        if never:
            declined.parent.mkdir(parents=True, exist_ok=True)
            declined.touch()
        return
    error = _install_window()
    if error:
        _task_dialog("NVIDIA support was not installed", f"{error}\n\nOmnipose will compute on the processor.", {1: "OK"})
