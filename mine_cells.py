#!/usr/bin/env python3
"""Mine drumgen cell candidates from interpreted bars.

Input: bars.json files from interpret.py. Finds the four-beat figures that
recur in a track, wherever they start, and writes the consensus of each one as a
single-bar .mid, named by recurrence count.

These are candidates. Listen first, then import the keepers into drumgen one at
a time (README, "Use the cells in drumgen").

Pure counting + consensus, deterministic. No inference.

Usage:
    python mine_cells.py work/bars/*.json -o work/cells
    python mine_cells.py --selftest
"""
import argparse
import glob
import json
import os
import tempfile

import mido
import numpy as np

from interpret import BEATS_PER_BAR, CLUSTER_SIM, GRID, jaccard

MIN_RECUR = 3   # figure must appear >= this many times to be a cell
MIN_HITS = 4    # ignore near-empty bars
PPQ = 480       # MIDI ticks per beat
NOTE_TICKS = 48  # short, percussive


def load_bars(path):
    d = json.load(open(path))
    bars = {}
    for b, hits in d["bars"].items():
        bars[int(b)] = {(s, n): v for s, n, v in hits}
    return bars, float(d["bpm"])


def cluster_figures(bars):
    """[(consensus {(slot,note):vel}, count)] sorted by recurrence.

    A figure is four beats long and can start on any beat. Cutting the song
    into fixed bars misses riffs of an odd length, because every repeat lands on
    a different beat of the bar. Repeats are counted without overlaps."""
    beats = {}  # beat number -> {(slot in beat, note): velocity}
    for bar, hits in bars.items():
        for (slot, note), vel in hits.items():
            beat = bar * BEATS_PER_BAR + slot // GRID
            beats.setdefault(beat, {})[(slot % GRID, note)] = vel
    if not beats:
        return []
    windows = {}  # first beat -> {(slot, note): velocity}
    for b in range(min(beats), max(beats) - BEATS_PER_BAR + 2):
        fig = {(i * GRID + slot, note): vel for i in range(BEATS_PER_BAR)
               for (slot, note), vel in beats.get(b + i, {}).items()}
        if len(fig) >= MIN_HITS:
            windows[b] = fig

    # ponytail: compares every pair, about 1 s for a 7 minute track. Compare bit
    # masks instead of sets if that ever gets in the way.
    keys = {b: frozenset(fig) for b, fig in windows.items()}
    similar = {b: [o for o in keys if jaccard(keys[b], keys[o]) >= CLUSTER_SIM]
               for b in keys}
    out, left = [], set(keys)
    while True:
        best = []
        for b in sorted(left):
            candidates = [o for o in similar[b] if o in left]
            if len(candidates) <= len(best):
                continue
            picked = [b]
            for o in candidates:
                if all(abs(o - p) >= BEATS_PER_BAR for p in picked):
                    picked.append(o)
            if len(picked) > len(best):
                best = picked
        if len(best) < MIN_RECUR:
            break
        left = {b for b in left if all(abs(b - p) >= BEATS_PER_BAR for p in best)}
        need = max(2, (len(best) + 1) // 2)
        vels = {}
        for b in best:
            for h, v in windows[b].items():
                vels.setdefault(h, []).append(v)
        consensus = {h: int(np.median(v)) for h, v in vels.items() if len(v) >= need}
        if len(consensus) >= MIN_HITS:
            out.append((consensus, len(best)))
    return out


def write_cell(figure, bpm, path):
    mid = mido.MidiFile(ticks_per_beat=PPQ)
    tr = mid.add_track("drums")
    tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm)))
    events = []  # (tick, note, velocity); velocity 0 ends the note
    for (slot, note), vel in figure.items():
        on = slot * PPQ // GRID
        events += [(on, note, vel), (on + NOTE_TICKS, note, 0)]
    last = 0
    for tick, note, vel in sorted(events):
        tr.append(mido.Message("note_on", channel=9, note=note, velocity=vel,
                               time=tick - last))
        last = tick
    mid.save(path)


def selftest():
    bars = {}
    fig = {(0, 36): 110, (4, 38): 100, (8, 36): 105, (12, 38): 100, (2, 42): 80}
    for b in range(5):
        bars[b] = dict(fig)
    bars[5] = {(0, 49): 90, (1, 41): 70, (2, 41): 70, (3, 47): 80}  # one-off fill
    got = cluster_figures(bars)
    assert len(got) == 1, f"only the recurring figure qualifies, got {len(got)}"
    consensus, count = got[0]
    assert count == 5 and set(consensus) == set(fig), "consensus must match the riff"

    # a riff of five beats: the same four beats plus an extra beat that differs
    # each time. Every repeat starts on another beat of the bar.
    odd = {}
    for rep, extra in enumerate((41, 47, 49, 51)):
        hits = [(rep * 20 + slot, note) for slot, note in fig]
        hits += [(rep * 20 + 16 + s, extra) for s in (0, 1, 2, 3)]
        for slot, note in hits:
            odd.setdefault(slot // 16, {})[(slot % 16, note)] = 100
    got = cluster_figures(odd)
    assert got and got[0][1] == 4 and set(got[0][0]) == set(fig), \
        f"a five-beat riff must be found 4 times, got {[(sorted(f), c) for f, c in got]}"

    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "cell.mid")
        write_cell(fig, 169, p)
        tick, got = 0, {}
        for m in mido.MidiFile(p).tracks[0]:
            tick += m.time
            if m.type == "note_on" and m.velocity:
                got[(tick * GRID // PPQ, m.note)] = m.velocity
    assert got == fig, f"the .mid must hold the figure exactly, got {got}"
    print(f"OK — 1 figure x{count}, fill excluded, five-beat riff found, "
          ".mid round-trips")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsons", nargs="*", help="bars.json files")
    ap.add_argument("-o", "--outdir", default="work/cells")
    ap.add_argument("-n", "--top", type=int, default=6, help="max cells per track")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return
    files = [f for pat in args.jsons for f in glob.glob(pat)]
    if not files:
        ap.error("need bars.json files (or --selftest)")

    os.makedirs(args.outdir, exist_ok=True)
    total = 0
    for path in sorted(files):
        bars, bpm = load_bars(path)
        stem = os.path.basename(path).replace(".json", "")
        # a re-run can change recurrence or bpm, and so the file names: remove
        # this track's older cells so that cells and contact sheet agree
        for old in glob.glob(os.path.join(
                args.outdir, glob.escape(stem) + "_[0-9][0-9]_x*_*bpm.mid")):
            os.remove(old)
        figs = cluster_figures(bars)[:args.top]
        for rank, (fig, count) in enumerate(figs, 1):
            name = f"{stem}_{rank:02d}_x{count}_{int(round(bpm))}bpm.mid"
            write_cell(fig, bpm, os.path.join(args.outdir, name))
        total += len(figs)
        print(f"  {stem[:56]:56s} {len(figs)} cells "
              f"(top recurs {figs[0][1]}x)" if figs else f"  {stem[:56]:56s} none recur")
    print(f"\n{total} cell candidates -> {args.outdir}/")


if __name__ == "__main__":
    main()
