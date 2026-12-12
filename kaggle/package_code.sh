#!/usr/bin/env bash
# Package the committed code (HEAD) as a private Kaggle dataset for the GPU kernel.
#
#   KAGGLE_OWNER=<your-kaggle-username> kaggle/package_code.sh
#   kaggle datasets create  -p dist/verifylens-src            # first time
#   kaggle datasets version -p dist/verifylens-src -m "code"  # afterwards
#   kaggle kernels push -p kaggle/train_eval --accelerator NvidiaTeslaT4
#
# Only committed files are packaged, and the commit hash is stored in COMMIT,
# so every Kaggle result can be traced to the exact code that produced it.
set -euo pipefail

OWNER="${KAGGLE_OWNER:?set KAGGLE_OWNER to your Kaggle username}"
ROOT="$(git rev-parse --show-toplevel)"
OUTDIR="$ROOT/dist/verifylens-src"

if [ -n "$(git -C "$ROOT" status --porcelain --untracked-files=no)" ]; then
  echo "warning: uncommitted changes are NOT included; only HEAD is packaged" >&2
fi

mkdir -p "$OUTDIR"
git -C "$ROOT" archive --format=tar.gz -o "$OUTDIR/verifylens-src.tar.gz" HEAD
git -C "$ROOT" rev-parse HEAD > "$OUTDIR/COMMIT"
cat > "$OUTDIR/dataset-metadata.json" <<EOF
{
  "title": "verifylens-src",
  "id": "$OWNER/verifylens-src",
  "licenses": [{"name": "unknown"}]
}
EOF
echo "packaged commit $(cut -c1-7 "$OUTDIR/COMMIT") into $OUTDIR"
