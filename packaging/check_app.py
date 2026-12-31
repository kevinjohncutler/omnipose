"""Check a built Omnipose app without opening a window.

    env/bin/python packaging/check_app.py path/to/Omnipose.app/Contents/MacOS/Omnipose

Run it with the Python of the build environment, whose normal install is the reference. The app gets an empty home folder
and an empty environment, like on a new computer, so this also covers the first model download. It checks that
  1. the command line in the app gives the same masks as the normal install,
  2. the app's own server shows the page, finds the Omnipose plugin, and segments an image."""
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.cookiejar import CookieJar
from pathlib import Path

import numpy as np
import tifffile

APP = Path(sys.argv[1]).resolve()
SAMPLES = Path(__file__).resolve().parents[1] / "docs" / "test_files"
IMAGES = ("e1t1_crop.tif", "caulo_15.tif")
FLAGS = ["--pretrained_model", "bact_phase_omni", "--omni", "--use_gpu", "--save_tif", "--no_npy"]


def environment(home):
    """An empty home folder and little else, but with the folders that every Windows account has."""
    windows = {}
    if os.name == "nt":
        windows = {"LOCALAPPDATA": str(home / "AppData" / "Local"), "APPDATA": str(home / "AppData" / "Roaming")}
        for folder in windows.values():
            os.makedirs(folder, exist_ok=True)
    keep = {k: os.environ[k] for k in ("TMPDIR", "SYSTEMROOT", "TEMP", "TMP") if k in os.environ}
    path = os.environ["PATH"] if os.name == "nt" else "/usr/bin:/bin"
    return {**keep, **windows, "HOME": str(home), "USERPROFILE": str(home), "PATH": path}


def command_line(name, command, work):
    images, home = work / name, work / f"home_{name}"
    images.mkdir()
    home.mkdir()
    for f in IMAGES:
        shutil.copy(SAMPLES / f, images)
    start = time.time()
    try:
        p = subprocess.run([*command, "--dir", str(images), *FLAGS], env=environment(home), capture_output=True, text=True,
                           timeout=300)
    except subprocess.TimeoutExpired as e:
        raise SystemExit(f"{name}: not done after {e.timeout} s\n{(e.stdout or b'')[-3000:]}\n{(e.stderr or b'')[-3000:]}")
    if p.returncode:
        raise SystemExit(f"{name}: exit {p.returncode}\n{(p.stdout + p.stderr)[-3000:]}")
    print(f"{name}: segmented {len(IMAGES)} images in {time.time() - start:.0f} s, model download included")
    return [tifffile.imread(images / f.replace(".tif", "_cp_masks.tif")) for f in IMAGES]


def server(work):
    home = work / "home_server"
    home.mkdir()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    web = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(CookieJar()))
    url = f"http://127.0.0.1:{port}"

    def call(path, body=None):
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(url + path, data, {"Content-Type": "application/json", "Origin": url})
        with web.open(request, timeout=120) as r:
            return r.read().decode()

    log = open(work / "server.log", "w")
    start = time.time()
    p = subprocess.Popen([str(APP), "--server", "--host", "127.0.0.1", "--port", str(port)], env=environment(home),
                         stdout=log, stderr=subprocess.STDOUT)
    try:
        while True:
            try:
                page = call("/")
                break
            except OSError:
                if p.poll() is not None or time.time() - start > 90:
                    raise SystemExit("the server did not start:\n" + (work / "server.log").read_text()[-3000:])
                time.sleep(0.2)
        print(f"server: page after {time.time() - start:.1f} s")
        session = re.search(r'"sessionId"\s*:\s*"([^"]+)"', page).group(1)
        plugins = call("/api/plugins")
        assert "omnipose" in plugins.lower(), plugins[:500]
        call("/api/open_image", {"sessionId": session, "path": str(SAMPLES / IMAGES[0])})
        t = time.time()
        reply = json.loads(call("/api/segment", {"sessionId": session}))
        assert not reply.get("error") and reply.get("mask"), str(reply)[:1000]
        print(f"server: segmented in {time.time() - t:.1f} s, reply has {', '.join(sorted(reply))[:200]}")
        text = (work / "server.log").read_text()
        for bad in ("preload failed", "failed to load plugin", "Traceback"):
            assert bad not in text, text[-3000:]
    finally:
        p.terminate()
        p.wait(20)
        log.close()


work = Path(tempfile.mkdtemp(prefix="omnipose_app_check_"))
try:
    normal = Path(sys.executable).parent / ("omnipose.exe" if os.name == "nt" else "omnipose")
    with ThreadPoolExecutor(3) as pool:
        served = pool.submit(server, work)
        ours, reference = pool.map(lambda a: command_line(*a, work), [("app", [str(APP)]), ("install", [str(normal)])])
        for f, a, b in zip(IMAGES, ours, reference):
            print(f"{f}: {a.max()} cells, {'same masks' if np.array_equal(a, b) else 'DIFFERENT masks'}")
            assert a.max() > 0 and np.array_equal(a, b)
        served.result()
    print("OK")
finally:
    shutil.rmtree(work)
