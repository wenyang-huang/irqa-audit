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
# NRID 的票数表由 user_study.html 现场解析；缺这一步，build_cache.py 会读不到输入。
# --check 让解析结果当场与包内参考答案（derived/nrid_votes.csv）逐格对齐。
python3 parse_user_study.py --check ../derived/nrid_votes.csv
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
