#!/usr/bin/env bash
# One-command reproduction: verify data -> unit tests -> build caches ->
# reproduce CL -> build and audit the report card -> make the figure.
set -euo pipefail
cd "$(dirname "$0")"

echo "== [0/6] dependencies =="
python3 -m pip install -q -r requirements.txt

echo "== [1/6] data check (if missing, run: python fetch_data.py --download) =="
python3 fetch_data.py --check

cd code
echo "== [2/6] metric unit tests =="
python3 test_metrics.py

echo "== [3/6] building descriptor caches =="
python3 build_cache.py

echo "== [4/6] reproducing CL on RetargetMe (37 images; EH runs as a diagnostic) =="
python3 repro_cl_retargetme.py --eh

echo "== [5/6] building and auditing the report card =="
python3 make_card.py
python3 irqa_report.py audit --card out/report_card_irqa.json

echo "== [6/6] figure =="
python3 mkfig1.py

echo
echo "Done. Artifacts: code/out/*.json, code/out/*.csv, figs/*.pdf"
