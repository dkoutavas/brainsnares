#!/usr/bin/env bash
# Records in, drum cells out.
#
#   ./mine.sh                     # every .flac, .mp3 and .wav in refs/
#   ./mine.sh ~/Music/Some_Album  # the same for any folder, which is only read
#   FORCE=1 ./mine.sh             # redo notes and cells after a code change
#
# Finished tracks are skipped, so you can stop and start again at any time.
# FORCE=1 keeps the separated stems, because they are the slow part.
set -euo pipefail

src=${1:-$(dirname "$0")/refs}
[ "$src" = --selftest ] || src=$(realpath "$src")
cd "$(dirname "$0")"
root=$PWD
PY=${PY:-.venv/bin/python}
PY=$(realpath -s "$(command -v "$PY" || echo "$PY")")  # LarsNet runs from its own folder
log=$root/work/mine.log
stems=work/larsnet_all

die() { echo "$*" >&2; exit 1; }

# File name -> track name. Keeps letters of every alphabet: dropping them made
# two Greek titles both "01", and the second one was skipped as already done.
track_name() {
    "$PY" -c 'import re, sys, unicodedata as u
print(re.sub(r"[\W_]+", "_", u.normalize("NFC", sys.argv[1]).lower()).strip("_"))' "$1"
}

if [ "$src" = --selftest ]; then
    [ "$(track_name "Band - 01 It's A Song (Live)")" = band_01_it_s_a_song_live ] || die "ASCII name"
    [ "$(track_name "Μπάντα - 01 Νύχτα")" = μπάντα_01_νύχτα ] || die "Greek name"
    echo "OK — track names are safe and keep non-Latin letters"
    exit
fi

# ── checks, so that a missing piece is named before the work starts ──────────
[ -x "$PY" ] || die "No Python at $PY. Follow 'Install' in README.md."
command -v ffmpeg >/dev/null || die "ffmpeg is not installed."
[ -f larsnet/separate.py ] || die "LarsNet is missing. Follow 'Install' in README.md."
for d in kick snare toms hihat cymbals; do
    compgen -G "larsnet/pretrained_larsnet_models/$d/*.pth" >/dev/null ||
        die "The LarsNet model for $d is missing. Follow 'Install' in README.md."
done
[ -d "$src" ] || die "No folder at $src."
shopt -s nullglob nocaseglob
files=("$src"/*.{flac,mp3,wav})
[ ${#files[@]} -gt 0 ] || die "No .flac, .mp3 or .wav files in $src."

mkdir -p work/{drumstems,parts,bars}
tmp=$(mktemp -d "$root/work/tmp.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
: > "$log"
device=$("$PY" -c 'import torch; print("cuda:0" if torch.cuda.is_available() else "cpu")')
echo "tracks: ${#files[@]}, separating on $device"

# ── one track at a time: a whole album at once does not fit on a 6 GB GPU ────
have_stems() {
    local d
    for d in kick snare toms hihat cymbals; do [ -f "$stems/$d/$1.wav" ] || return 1; done
}

split_drums() {  # split_drums <device>
    (cd larsnet && "$PY" separate.py -i "$tmp/in" -o "$tmp/out" -d "$1") >>"$log" 2>&1
}

mine_track() {  # mine_track <audio file> <track name>
    # the name is the only link to finished work, so "01 Intro.mp3" from a second
    # album must not pick up the result of the first one
    local size; size=$(stat -Lc %s "$1")
    if [ "$(cat "work/drumstems/$2.size" 2>/dev/null || echo "$size")" != "$size" ]; then
        echo "A different file already uses the name $2. Rename this one." >>"$log"
        return 1
    fi
    echo "$size" > "work/drumstems/$2.size"
    if [ ! -f "work/drumstems/$2.wav" ]; then
        echo "   drums out of the mix (demucs)"
        "$PY" -m demucs -n htdemucs --two-stems=drums --filename '{stem}.{ext}' \
            -o "$tmp" "$1" >>"$log" 2>&1 || return 1
        mv "$tmp/htdemucs/drums.wav" "work/drumstems/$2.wav" || return 1
    fi
    if ! have_stems "$2"; then
        echo "   one stem per drum (LarsNet)"
        rm -rf "$tmp/in" "$tmp/out"
        mkdir "$tmp/in" && cp "work/drumstems/$2.wav" "$tmp/in/" || return 1
        if ! split_drums "$device"; then
            [ "$device" != cpu ] || return 1
            echo "   the GPU failed, probably out of memory: trying the CPU"
            split_drums cpu || return 1
        fi
        mkdir -p "$stems" && cp -r "$tmp/out/." "$stems/" || return 1
    fi
    if [ ! -f "work/bars/$2.json" ] || [ -n "${FORCE:-}" ]; then
        echo "   notes"
        "$PY" interpret.py "$stems" --name "$2.wav" \
            -o "work/parts/$2.mid" --dump-bars "work/bars/$2.json" >>"$log" 2>&1 || return 1
    fi
    "$PY" mine_cells.py "work/bars/$2.json" -o work/cells >>"$log" 2>&1 || return 1
    "$PY" contact_sheet.py "work/bars/$2.json" -o work/sheets >>"$log" 2>&1 || return 1
}

failed=0
for f in "${files[@]}"; do
    base=$(basename "$f")
    name=$(track_name "${base%.*}")
    echo ">> $name"
    if mine_track "$f" "$name"; then
        cells=("work/cells/$name"_[0-9][0-9]_x*_*bpm.mid)
        echo "   cells: ${#cells[@]}"
    else
        failed=1
        echo "   FAILED. Last lines of $log:" >&2
        tail -n 5 "$log" | sed 's/^/     /' >&2
    fi
done

echo
echo "Listen to the files in work/sheets/ first. Single cells are in work/cells/."
exit $failed
