#!/usr/bin/env bash
# Run every script's --selftest. Green means the code is ready to check by ear.
# It does not mean the result sounds right.
#
#   ./selftest.sh              # uses .venv/bin/python
#   PY=python3 ./selftest.sh   # any Python with numpy, librosa and mido
set -uo pipefail
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}
[ -x "$PY" ] || PY=python3

fail=0
for s in transcribe interpret mine_cells contact_sheet quiet_parts; do
    printf '%-14s ' "$s"
    if out=$("$PY" "$s.py" --selftest 2>&1); then
        echo "${out##*$'\n'}"
    else
        echo "FAIL"
        echo "$out" | sed 's/^/    /'
        fail=1
    fi
done
printf '%-14s ' mine.sh
PY=$PY ./mine.sh --selftest || fail=1
exit $fail
