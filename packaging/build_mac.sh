#!/bin/bash
# Build the standalone Omnipose.app for this Mac's processor. Needs uv (https://docs.astral.sh/uv).
#   packaging/build_mac.sh               build, ad hoc signed (runs on this Mac)
#   SIGN_ID="Developer ID Application: ..." packaging/build_mac.sh    signed for other Macs (notarize it afterwards)
# Everything is built in OUT, which must be on a local disk: signing fails on network drives.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=${OUT:-$HOME/Library/Caches/omnipose-app}
mkdir -p "$OUT"
cd "$OUT"

[ -x env/bin/python ] || uv venv -q --managed-python -p 3.12 env
uv pip install -q -p env --reinstall-package omnipose "omnipose[fast,gui] @ file://$ROOT" pyinstaller

# the same icon conversion as the wrapper app of a pip install
env/bin/python - "$OUT/Omnipose.icns" "$ROOT/src/omnipose/gui/icon.png" <<'EOF'
import sys
from ocdkit.desktop.pinning import _create_macos_icns
sys.exit(not _create_macos_icns(*sys.argv[1:]))
EOF

export OMNIPOSE_ICNS="$OUT/Omnipose.icns"
env/bin/python -m PyInstaller --noconfirm --distpath "$OUT/dist" --workpath "$OUT/build" "$ROOT/packaging/omnipose.spec"
rm -r "$OUT/dist/Omnipose"   # the same files again, without the app around them

APP="$OUT/dist/Omnipose.app"
if [ -n "${SIGN_ID:-}" ]; then
    # inside out: every library first, then the app
    find "$APP/Contents" -type f \( -name '*.so' -o -name '*.dylib' -o -perm +111 \) -print0 |
        while IFS= read -r -d '' f; do file -b "$f" | grep -q Mach-O && printf '%s\0' "$f"; done |
        xargs -0 -n 40 -P 4 codesign --force --options runtime --timestamp --sign "$SIGN_ID"
    codesign --force --options runtime --timestamp --entitlements "$ROOT/packaging/entitlements.plist" --sign "$SIGN_ID" "$APP"
fi
codesign --verify --strict --deep "$APP"
du -sh "$APP"
