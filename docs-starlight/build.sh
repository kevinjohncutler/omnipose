#!/usr/bin/env bash
# Rebuild the Starlight trial of the Omnipose docs from docs/ and src/. Run from docs-starlight/.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
PY="${PY:-python}"
export OMNI_SRC="$REPO/src"
cd "$HERE/site"
[ -d node_modules ] || npm ci
"$PY" "$HERE/tools/api_allowlist.py" "$REPO/src" pydocs-include.json   # API: only objects defined in the package
"$PY" "$HERE/tools/theme.py" .                                          # Furo palette, sinebow, Pygments -> Shiki
# placeholders so the first pass builds (convert.py rewrites both)
mkdir -p src/content/docs && [ -e src/content/docs/index.md ] || printf -- '---\ntitle: Omnipose\n---\n' > src/content/docs/index.md
[ -e src/styles/sidebar-colors.css ] || : > src/styles/sidebar-colors.css
OMNI_FIRST_PASS=1 npx astro build > /dev/null                           # first pass: writes dist/api/omnipose/symbols.json
"$PY" -I "$HERE/tools/convert.py" "$REPO/docs" .                        # RST + notebooks -> Markdown, resolves :mod:/:doc:/:ref:
npx astro build                                                         # second pass, with link validation
"$PY" "$HERE/tools/linkcheck.py" dist                                   # every internal link and anchor, API included
