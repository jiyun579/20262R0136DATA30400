#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONHASHSEED=42
export TOKENIZERS_PARALLELISM=true
export PIP_BREAK_SYSTEM_PACKAGES=1
export HF_HUB_ENABLE_HF_TRANSFER=0

# === 1. Install packages ===
PYTHON=${PYTHON:-python}
$PYTHON -m pip install -q -r requirements.txt

# === 2. Download the provided dataset ===
if [ ! -f dataset/catalog.json ] || [ ! -f dataset/train_gold.json ] || [ ! -f dataset/test_queries.json ]; then
    mkdir -p dataset
    $PYTHON -m gdown 1vtGQnMpvHH_mGBs_fZvIOKK5yrLA5K0Q -O dataset/project_release.zip
    $PYTHON - <<'PY'
import zipfile
from pathlib import Path

FILES = {"catalog.json", "train_gold.json", "test_queries.json", "category_taxonomy.txt"}
with zipfile.ZipFile("dataset/project_release.zip") as z:
    for name in z.namelist():
        if Path(name).name in FILES and "__MACOSX" not in name:
            Path("dataset", Path(name).name).write_bytes(z.read(name))
PY
    rm dataset/project_release.zip
fi

# === 3. Download the trained models ===
if [ "${SMOKE_TEST:-0}" != "1" ] && [ "${TRAIN:-0}" != "1" ]; then
    mkdir -p outputs/checkpoints
    while read -r name file_id md5; do
        if [ ! -f "outputs/checkpoints/$name" ]; then
            $PYTHON -m gdown "$file_id" -O "outputs/checkpoints/$name"
        fi
        $PYTHON -c "import hashlib, sys; h = hashlib.md5(open(sys.argv[1], 'rb').read()).hexdigest(); \
sys.exit(0 if h == sys.argv[2] else f'Checksum mismatch: {sys.argv[1]}')" "outputs/checkpoints/$name" "$md5"
    done <<'EOF'
biencoder_listwise.pt 18uIGloFC4ckwoa6aPh5c2Pux8x9SIJ-5 a0ebefcc2a0a20538f37295e50580e8e
late_interaction_listwise.pt 1X8TVarmlWgNb8vcmltBjPQt1Qmoe4_QV bd63e9e0fc122bdf42e14b9857802d04
cross_encoder_listwise_ep4.pt 1L3Fa_mcUHys4esckoqOV3bnAxP-9whVB 6bee8354166f0a7bac7b394e6551885a
EOF
fi

# === 4. Run the notebooks in order ===
OUT=outputs
if [ "${SMOKE_TEST:-0}" = "1" ]; then OUT=outputs_smoke; fi
mkdir -p $OUT/notebooks
for nb in 1.BM25 2.bi-encoder-zero-shot 3.bi-encoder-listwise 4.late-interaction-listwise 5.fusion 6.cross-encoder-rerank; do
    echo "===== $nb ====="
    $PYTHON -m papermill "$nb.ipynb" "$OUT/notebooks/$nb.ipynb" --log-output --no-progress-bar -k python3
done
