#!/usr/bin/env bash
# Full pipeline. Tested on a Kaggle notebook (GPU T4, Internet on) with the SCVD dataset attached.
# Usage: bash run_all.sh [work_dir]     (default /kaggle/working)
set -e
W=${1:-/kaggle/working}
REPO=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$W/logs" "$W/results_final/preds"
cp "$REPO"/src/*.py "$W"/
for f in "$REPO"/data/*.csv.gz; do gunzip -c "$f" > "$W/$(basename "${f%.gz}")"; done
cd "$W"
export DW="$W" PYTHONWARNINGS=ignore
pip install -q ultralytics git+https://github.com/ultralytics/CLIP.git > logs/pip.txt 2>&1

# 1. features (data/ already holds the outputs; rerun only to reproduce them)
if [ "${REDO_FEATURES:-0}" = "1" ]; then
  python clipfeat.py > logs/clipfeat_run.txt 2>&1
  python cropfeat.py > logs/cropfeat.txt 2>&1
  python -c "import weapfeat as wf; m, s = wf.make_world(); wf.run('$W/manifest.csv', '$W/weapon_feats.csv', s)" > logs/w1.txt 2>&1
  python w2run.py > logs/w2run.txt 2>&1
fi

# 2. models
python zoo.py > logs/zoo.txt 2>&1
python c_nn.py > logs/c_nn.txt 2>&1
python parzen.py > logs/parzen.txt 2>&1
python ft.py > logs/ft.txt 2>&1
python ft_eval.py > logs/ft_eval.txt 2>&1

# 3. evaluation and analysis
for s in an6 an7 an8 an9 an10 an11 c1; do python $s.py > logs/$s.txt 2>&1; done
WFILE=weapon_feats.csv python c25.py > logs/c25_v1.txt 2>&1
WFILE=weapon_feats2.csv python c25.py > logs/c25.txt 2>&1
python clipsum.py > logs/clipfeat.txt 2>&1
REPS=5 python improve.py > logs/improve.txt 2>&1
python extra.py > logs/extra.txt 2>&1
python figs.py
python build_nb.py > logs/build.txt 2>&1
echo "done: results in $W/results_final, logs in $W/logs"
