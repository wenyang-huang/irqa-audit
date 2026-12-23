#!/usr/bin/env bash
# One-command reproduction: verify data -> unit tests -> build caches ->
# reproduce CL -> reliability + standard report -> operator-count curve ->
# report card + audit -> all three figures and the derived tables.
#
# Every generated artefact in code/out/, figs/ and derived/ is regenerated
# from scratch, so this also passes after deleting them (see README,
# "from a clean clone").
set -euo pipefail
cd "$(dirname "$0")"

# 选解释器：优先环境变量 PYTHON，其次 python3，最后 python。
# Windows 上只装 python.org 版本时，Git Bash 里可能只有 python 而没有 python3。
if [ -n "${PYTHON:-}" ]; then
    PY="$PYTHON"
elif command -v python3 >/dev/null 2>&1; then
    PY=python3
elif command -v python >/dev/null 2>&1; then
    PY=python
else
    echo "ERROR: no Python interpreter found. Install Python 3.8+ and retry," >&2
    echo "       or set PYTHON=/path/to/python before running this script." >&2
    exit 1
fi

# 显式指定的解释器必须真的可执行，否则会在 [0/6] 才炸出一个不好读的报错
if [ ! -x "$PY" ] && ! command -v "$PY" >/dev/null 2>&1; then
    echo "ERROR: interpreter '$PY' not found or not executable." >&2
    echo "       Set PYTHON to a full path, e.g. PYTHON=/usr/bin/python3 bash reproduce.sh" >&2
    exit 1
fi
echo "Using: $PY ($("$PY" -V 2>&1))"

echo "== [0/6] dependencies =="
# 慢网可改用镜像（见 README "Slow PyPI"）：
#   pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
"$PY" -m pip install -r requirements.txt

echo "== [1/6] data check (if missing, run: $PY fetch_data.py --download) =="
"$PY" fetch_data.py --check

cd code
echo "== [2/6] metric unit tests =="
"$PY" test_metrics.py

echo "== [3/6] building descriptor caches =="
# NRID 的票数表由 user_study.html 现场解析；缺这一步，build_cache.py 会读不到输入。
# --check 让解析结果当场与包内参考答案（derived/nrid_votes.csv）逐格对齐。
"$PY" parse_user_study.py --check ../derived/nrid_votes.csv
"$PY" build_cache.py

echo "== [4/6] reproducing CL on RetargetMe (37 images; EH runs as a diagnostic) =="
"$PY" repro_cl_retargetme.py --eh

echo "== [5/6] report card: reliability -> standard report -> operator curve -> card -> audit =="
# 这四步都是 [6/6] 的输入，缺一处 make_card / mkfig1_audit 会直接报文件不存在。
"$PY" reliability.py
"$PY" irqa_report.py compute \
    --subj ../data/retargetme/subjData-ref_37.mat \
    --obj-mat ../data/retargetme/objData_37.mat \
    --out out
"$PY" opsize_curve.py --dir ../data/retargetme
"$PY" make_card.py
"$PY" irqa_report.py audit --card out/report_card_irqa.json

echo "== [6/6] figures and derived tables =="
# (b) 依赖 out/opsize_summary.json（上一步生成）；完整 Fig.1 依赖 out/standard_report.json；
# Fig.3 依赖 out/standard_report.json。
"$PY" mkfig1b.py
"$PY" mkfig1_audit.py
"$PY" mkfig1.py
"$PY" mkfig3_bump.py
# 三张派生数值表由 [3/6] 的特征缓存重建；derived/nrid_votes.csv 是转录输入，
# 不在重建链里（[3/6] 已用 parse_user_study.py --check 逐格对齐）。
"$PY" export_derived.py

echo
echo "Done. Artifacts: code/out/*.json, code/out/*.csv, figs/*.pdf"
echo "Verify: sha256sum -c SHA256SUMS"
