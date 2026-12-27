#!/usr/bin/env python3
"""Find the quiet stretches of a track that keep an even pulse.

mine_cells.py cannot see them. It needs near-identical hits, and transcribe.py
judges each hit against the whole song, so a quiet stretch loses strokes before
the search starts. Longer patterns do not help: tried with 3 and 6 beats.

This works in seconds, without the tempo tracker:
  1. quiet: stretches with about half the notes per second of the busy parts;
  2. pulse: the longest run of evenly spaced snare or kick strokes in there;
  3. split: into how many equal steps the cymbals cut one pulse (3, 4, 6 or 8);
  4. fold: every pulse on top of the others, and what stays is the figure.

2 and 3 are each compared with random strokes, and a stretch that random strokes
could explain is dropped. No inference, and the random numbers have a fixed seed.

Writes one .mid per find to work/quiet/: the stretch as it was played, on the
grid of its own pulse. Raw material to learn from, not a finished cell.

Usage:
    python quiet_parts.py                        # every track in work/parts/
    python quiet_parts.py work/parts/<name>.mid
    python quiet_parts.py --selftest
"""
import argparse
import glob
import os
from collections import Counter

import mido
import numpy as np

from transcribe import (
    arbitrate, peak_db, rms_db, split_cymbals, split_hihat, split_toms, velocity_from_peak,
    E_WIN_S, N_CRASH, N_HAT_CLOSED, N_HAT_OPEN, N_KICK, N_RIDE, N_SNARE, N_TOM_FLOOR,
    N_TOM_RACK, STEM_CFG,
)

WINDOW_S = 6.0        # a stretch is judged over this many seconds
QUIET = 0.55          # of the notes per second in the busy parts
MIN_NOTES_S = 0.8     # below this it is silence, not a part
MIN_STRETCH_S = 8.0
PULSE_S = (0.7, 4.0)  # one pulse: a bar or half a bar
EVEN = 0.08           # a stroke can miss its place by this part of the pulse
MIN_PULSES = 5        # strokes in the run
CHANCE_PULSE = 0.02   # random strokes make a run this long at most this often
CHANCE_SPLIT = 0.005  # random cymbals fit the steps this well at most this often
STEPS = {3: 12, 4: 16, 6: 24, 8: 16}  # cymbal strokes per pulse -> slots per pulse
PPQ = 480

# band (Hz), threshold (standard deviations over the median), shortest gap (s).
# Measured on the quiet part of Shrine Of Azura (Lord Snow, Riften).
STROKES = {
    "kick": ((35, 130), 2.5, 0.15),
    "snare": ((180, 4000), 3.0, 0.30),
    "toms": ((60, 350), 3.0, 0.09),
    "hihat": ((5000, 15000), 1.2, 0.09),
    "cymbals": ((5000, 15000), 1.2, 0.09),
}
NAMES = [(N_CRASH, "crash"), (N_RIDE, "ride"), (N_HAT_OPEN, "open hat"),
         (N_HAT_CLOSED, "hat"), (N_TOM_RACK, "tom"), (N_TOM_FLOOR, "floor tom"),
         (N_SNARE, "snare"), (N_KICK, "kick")]
HANDS = [{N_KICK}, {N_SNARE}, {N_TOM_RACK, N_TOM_FLOOR}, {N_CRASH, N_RIDE, N_HAT_OPEN, N_HAT_CLOSED}]


# ── where ────────────────────────────────────────────────────────────────────

def quiet_stretches(times):
    """[(start, end)] in seconds, from the note times of the whole track."""
    times = np.asarray(times)
    starts = np.arange(0, times[-1], 0.5)
    rate = np.array([((times >= a) & (times < a + WINDOW_S)).sum() for a in starts]) / WINDOW_S
    calm = (rate >= MIN_NOTES_S) & (rate <= QUIET * np.percentile(rate, 75))
    out = []
    for a in starts[calm]:
        if out and a <= out[-1][1]:
            out[-1][1] = a + WINDOW_S
        else:
            out.append([a, a + WINDOW_S])
    out = [(float(a), float(min(b, times[-1]))) for a, b in out]
    return [(a, b) for a, b in out if b - a >= MIN_STRETCH_S]


# ── strokes ──────────────────────────────────────────────────────────────────

def strokes(y, sr, band, threshold, gap):
    """Stroke times. The logarithm brings soft strokes closer to loud ones, and
    transcribe.detect_stem has none: it lost the pulse of Shrine Of Azura."""
    from scipy.signal import find_peaks, stft

    hop, size = int(sr * 0.005), int(sr * 0.02)
    f, t, spec = stft(y, sr, nperseg=size, noverlap=size - hop)
    level = np.log1p(200 * np.abs(spec[(f >= band[0]) & (f < band[1])]))
    rise = np.maximum(level[:, 2:] - level[:, :-2], 0).mean(axis=0)
    peaks, _ = find_peaks(rise, height=np.median(rise) + threshold * rise.std(),
                          distance=max(1, int(gap * sr / hop)))
    return t[1:-1][peaks]


# ── pulse ────────────────────────────────────────────────────────────────────

def even_run(times):
    """The longest run of strokes with the same gap. Other strokes in between
    are allowed, a missing one ends the run."""
    best = np.array([])
    for i, first in enumerate(times):
        for second in times[i + 1:]:
            if second - first > PULSE_S[1]:
                break
            if second - first < PULSE_S[0]:
                continue
            run = [first, second]
            while True:
                gap = (run[-1] - first) / (len(run) - 1)
                miss = np.abs(times - run[-1] - gap)
                if miss.min() > EVEN * gap:
                    break
                run.append(times[miss.argmin()])
            if len(run) > len(best):
                best = np.array(run)
    return best


def phases(times, run):
    """Place of each stroke inside its pulse, 0 to 1."""
    times = np.asarray(times)
    times = times[(times >= run[0]) & (times < run[-1])]
    i = np.searchsorted(run, times, side="right") - 1
    return i, (times - run[i]) / (run[i + 1] - run[i])


def off_grid(ph, n):
    return np.abs(ph * n - np.round(ph * n)).mean(axis=-1)


def find_pulse(kicks, snares, cymbals, start, end):
    """(run, cymbal strokes per pulse, voice) or None if random strokes could do it."""
    rng = np.random.default_rng(1)
    found = []
    for voice, times in (("snare", snares), ("kick", kicks)):
        run = even_run(times)
        if len(run) < MIN_PULSES:
            continue
        lucky = np.mean([len(even_run(np.sort(rng.uniform(start, end, len(times))))) >= len(run)
                         for _ in range(200)])
        _, ph = phases(cymbals, run)
        ph = ph[(ph > 0.04) & (ph < 0.96)]  # strokes on the pulse fit every grid
        if lucky > CHANCE_PULSE or len(ph) < 8:
            continue
        random = rng.uniform(0.04, 0.96, (1000, len(ph)))
        # the fewest steps that fit: what fits 4 steps also fits 8
        n = next((n for n in STEPS
                  if np.mean(off_grid(random, n) <= off_grid(ph, n)) <= CHANCE_SPLIT), None)
        if n:
            found.append((run[-1] - run[0], run, n, voice))
    return max(found, key=lambda x: x[0])[1:] if found else None


# ── figure ───────────────────────────────────────────────────────────────────

def fold(events, run, n):
    """(played, figure): {(pulse, slot, note): vel} and {(half step, note): vel}.
    The figure keeps what comes back in at least half of the pulses. It is
    coarser than the part, because a slow player misses a fine grid."""
    slots = STEPS[n]
    inside = [e for e in events if run[0] <= e["t"] < run[-1]]
    played, seen = {}, {}
    for e, pulse, p in zip(inside, *phases([e["t"] for e in inside], run)):
        slot = int(round(p * slots))
        key = (int(pulse) + slot // slots, slot % slots, e["note"])
        played[key] = max(e["vel"], played.get(key, 0))
        half = int(round(p * 2 * n))
        # a ride can be labeled crash or hat on the next stroke, so count the hand
        hand = next(k for k, notes in enumerate(HANDS) if e["note"] in notes)
        seen.setdefault((half % (2 * n), hand), {})[int(pulse) + half // (2 * n)] = e
    figure = {}
    for (half, _), hits in seen.items():
        if len(hits) >= max(2, (len(run) - 1) / 2):
            note = Counter(e["note"] for e in hits.values()).most_common(1)[0][0]
            figure[(half, note)] = int(np.median([e["vel"] for e in hits.values()]))
    return played, figure


def beat(pulse_s, n):
    """(slots per quarter note, bpm). Takes the note value that gives 100 to 200 bpm."""
    slot = pulse_s / STEPS[n]
    per = 1
    while 60 / (slot * per) >= 200:
        per *= 2
    return per, 60 / (slot * per)


def show(figure, n):
    """The figure as text: two columns per cymbal step, X is loud."""
    lines = []
    for note, name in NAMES:
        row = [figure.get((half, note), 0) for half in range(2 * n)]
        if any(row):
            marks = "".join("X" if v > 100 else "x" if v else "." for v in row)
            lines.append(f"      {name:10s}" + " ".join(marks[k:k + 2] for k in range(0, 2 * n, 2)))
    return "\n".join(lines)


def write_part(played, slots, per_beat, bpm, path):
    mid = mido.MidiFile(ticks_per_beat=PPQ)
    tr = mid.add_track("drums")
    tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm)))
    events = []
    for (pulse, slot, note), vel in played.items():
        on = (pulse * slots + slot) * PPQ // per_beat
        events += [(on, note, vel), (on + PPQ // 10, note, 0)]
    last = 0
    for tick, note, vel in sorted(events):
        tr.append(mido.Message("note_on", channel=9, note=note, velocity=vel, time=tick - last))
        last = tick
    mid.save(path)


# ── one track ────────────────────────────────────────────────────────────────

def note_times(part):
    t, out = 0.0, []
    for m in mido.MidiFile(part):  # a mido loop gives the time in seconds
        t += m.time
        if m.type == "note_on" and m.velocity:
            out.append(t)
    return out


def load_events(stem_dir, name, start, end):
    """Strokes of all drums in the stretch. Leaks, labels and velocities as in
    transcribe.py, but judged against this stretch only."""
    import soundfile as sf

    ys, events = {}, []
    for stem, (band, threshold, gap) in STROKES.items():
        path = os.path.join(stem_dir, stem, name + ".wav")
        sr = sf.info(path).samplerate
        y, _ = sf.read(path, start=int(start * sr), stop=int(end * sr), always_2d=True)
        ys[stem] = y = y.mean(axis=1).astype(np.float32)
        events += [{"t": float(t), "stem": stem, "e_db": rms_db(y, sr, t, E_WIN_S),
                    "p_db": peak_db(y, sr, t)} for t in strokes(y, sr, band, threshold, gap)]
    raw = {s: np.array(sorted(e["t"] for e in events if e["stem"] == s)) for s in STROKES}
    kept = arbitrate(events)
    for e in kept:
        e["note"] = {"kick": N_KICK, "snare": N_SNARE}.get(e["stem"])
    split_toms(kept, ys["toms"], sr)
    split_cymbals(kept, ys["cymbals"], sr)
    split_hihat(kept, ys["hihat"], sr)
    for stem in STROKES:
        mine = [e for e in kept if e["stem"] == stem]
        top = np.percentile([e["p_db"] for e in mine], 95) if mine else 0
        for e in mine:
            e["vel"] = velocity_from_peak(e["p_db"], top, STEM_CFG[stem][1])
    return raw, kept


def track(part, stem_dir, outdir):
    name = os.path.basename(part)[:-len(".mid")]
    for old in glob.glob(os.path.join(outdir, glob.escape(name) + "_quiet_*.mid")):
        os.remove(old)
    lines = []
    for start, end in quiet_stretches(note_times(part)):
        raw, events = load_events(stem_dir, name, start, end)
        cymbals = np.sort(np.concatenate([raw["cymbals"], raw["hihat"]]))
        # the raw strokes: the leak filter can take a stroke out of a run
        found = find_pulse(raw["kick"], raw["snare"], cymbals, 0, end - start)
        if not found:
            continue
        run, n, voice = found
        played, figure = fold(events, run, n)
        per_beat, bpm = beat(np.diff(run).mean(), n)
        at = start + run[0]
        out = os.path.join(outdir, f"{name}_quiet_{int(at):03d}s_{n}steps_{bpm:.0f}bpm.mid")
        write_part(played, STEPS[n], per_beat, bpm, out)
        lines.append(f"  {int(at // 60)}:{at % 60:04.1f} for {run[-1] - run[0]:.0f} s: {voice} every "
                     f"{np.diff(run).mean():.2f} s, {len(run)} times, {n} cymbal steps in between\n"
                     + show(figure, n))
    return name, lines


# ── selftest ─────────────────────────────────────────────────────────────────

def selftest():
    # 40 s busy, 20 s calm, 40 s busy
    t = np.concatenate([np.arange(0, 40, 0.1), np.arange(40, 60, 0.3), np.arange(60, 100, 0.1)])
    got = quiet_stretches(t)
    assert len(got) == 1 and abs(got[0][0] - 40) < 4 and abs(got[0][1] - 60) < 4, got

    # a slow six: snare every 1.7 s, ride on the sixths, kick halfway, a player's
    # jitter, two ghost strokes and a hole in the ride
    rng = np.random.default_rng(3)
    snare = 1 + np.arange(8) * 1.7 + rng.normal(0, 0.02, 8)
    kick = snare[:-1] + 0.85
    ride = np.concatenate([snare[:-1] + k * 1.7 / 6 for k in range(6)])
    ride = np.sort(np.delete(ride, [5, 11]) + rng.normal(0, 0.02, len(ride) - 2))
    ghosts = np.sort(np.append(snare, [3.1, 9.4]))
    run, n, _ = find_pulse(kick, ghosts, ride, 0, 15)
    assert n == 6 and len(run) >= 7 and abs(np.diff(run).mean() - 1.7) < 0.03, (n, run)

    # the same number of strokes with the gaps in random order: nothing to find
    def scramble(x):
        return np.cumsum(rng.permutation(np.diff(np.append(0, x))) * rng.uniform(.6, 1.4, len(x)))
    lucky = sum(find_pulse(scramble(kick), scramble(ghosts), scramble(ride), 0, 15) is not None
                for _ in range(20))
    assert lucky == 0, f"{lucky} of 20 random stretches passed"

    # fold: the ride on every step and the kick halfway stay, a single tom goes.
    # A stroke just before the pulse belongs to the pulse that follows.
    run = np.arange(6) * 1.7
    # The label changes on some pulses, but it is one hand on one cymbal.
    ev = [{"t": a + k * 1.7 / 6 - (0.01 if a else 0), "vel": 60,
           "note": N_CRASH if i in (1, 3) else N_RIDE}
          for i, a in enumerate(run[:-1]) for k in range(6)]
    ev += [{"t": a + 0.85, "note": N_KICK, "vel": 110} for a in run[:-1]]
    ev += [{"t": 0.3, "note": N_TOM_RACK, "vel": 90}]
    _, fig = fold(sorted(ev, key=lambda e: e["t"]), run, 6)
    assert set(fig) == {(s, N_RIDE) for s in range(0, 12, 2)} | {(6, N_KICK)}, sorted(fig)
    per_beat, bpm = beat(1.2, 8)
    assert (per_beat, round(bpm)) == (8, 100), (per_beat, bpm)

    # strokes: four clicks in quiet noise, the last one 12 dB softer
    sr = 16000
    y = rng.normal(0, 1e-4, sr * 3)
    for at, amp in ((0.5, 0.5), (1.0, 0.5), (1.5, 0.5), (2.0, 0.125)):
        i = int(at * sr)
        y[i:i + 800] += amp * rng.normal(0, 1, 800) * np.exp(-np.arange(800) / 150)
    got = strokes(y, sr, (180, 4000), 3.0, 0.3)
    assert len(got) == 4 and np.allclose(got, [0.5, 1.0, 1.5, 2.0], atol=0.02), got
    print("OK — quiet stretch, pulse in six, random strokes refused, fold, soft stroke")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("parts", nargs="*", help="whole-track .mid files from interpret.py")
    ap.add_argument("-s", "--stems", default="work/larsnet_all")
    ap.add_argument("-o", "--outdir", default="work/quiet")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    parts = sorted(args.parts or glob.glob("work/parts/*.mid"))
    if not parts:
        ap.error("no parts. Run mine.sh first")
    os.makedirs(args.outdir, exist_ok=True)
    total = 0
    for part in parts:
        name, lines = track(part, args.stems, args.outdir)
        total += len(lines)
        if lines:
            print("\n".join([name, *lines, ""]))
    print(f"{total} quiet parts -> {args.outdir}/")


if __name__ == "__main__":
    main()
