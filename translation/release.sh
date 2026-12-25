#!/usr/bin/env bash
# Checks the translation models of this folder, and publishes the list that apps read once a day.
#
#   translation/release.sh              only checks; needs an Apple silicon Mac and downloads the models (850 MB)
#   translation/release.sh --publish    also publishes; needs gh
#
# Normally GitHub does this, see .github/workflows/translation.yml.
set -euo pipefail
cd "$(dirname "$0")"

REPO=thanhngochoang/image-generator-model
AT="https://github.com/$REPO/releases/download"
LIST=translation-models-v1
OUT=build
mkdir -p "$OUT"

# The program has the code of the app that runs the models. Its source is not public.
PROGRAM="$OUT/model-check"
if ! shasum -a 256 -c model-check.sha256 >/dev/null 2>&1; then
  curl -fsSL --retry 3 -o "$PROGRAM" "$AT/$(cat model-check.release)/model-check-macos-arm64"
  shasum -a 256 -c model-check.sha256
fi
chmod +x "$PROGRAM"

# Only a missing list may be ignored, not a failed download.
status="$(curl -sSL --retry 3 -o "$OUT/published.json" -w '%{http_code}' "$AT/$LIST/models.json")"
case "$status" in
  200) python3 build.py "$OUT/models.json" "$OUT/published.json" ;;
  404) python3 build.py "$OUT/models.json" ;;
  *) echo "cannot read the published list: $status" >&2; exit 1 ;;
esac

"$PROGRAM" "$OUT/models.json" tests "${MODELS:-$OUT/models}" | tee "$OUT/report.md"

[ "${1:-}" = --publish ] || exit 0
if gh release view "$LIST" --repo "$REPO" >/dev/null 2>&1; then
  gh release upload "$LIST" "$OUT/models.json" --repo "$REPO" --clobber
else
  gh release create "$LIST" "$OUT/models.json" --repo "$REPO" --latest=false --title "Translation models" \
    --notes "The list of translation models that apps read once a day. See translation/README.md."
fi
