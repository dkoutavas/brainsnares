# CLAUDE.md

Guidance for Claude Code in this repository. Read `README.md` first for use, and
`NOTES.md` before you change a rule or a threshold.

brainsnares turns reference records into one-bar drum patterns for drumgen
(`~/dev/drumgen`). drumgen's `CLAUDE.md` has a matching section, "Mined cells from
reference records". No model generates notes here. The tool measures and counts, and that
is a hard constraint.

## Commands

```bash
./mine.sh <folder>             # everything: audio files to cells and sheets
FORCE=1 ./mine.sh <folder>     # redo notes and cells after a code change, keep the stems
./selftest.sh                  # all selftests, the same script as in CI

# one step on one track, <name> is the file name in work/drumstems/
.venv/bin/python transcribe.py work/larsnet_all --name <name>.wav -o out.mid
.venv/bin/python interpret.py work/larsnet_all --name <name>.wav -o part.mid --dump-bars bars.json
.venv/bin/python interpret.py ... --no-consensus    # without the repeated-bar rule, for A/B

.venv/bin/python quiet_parts.py                     # quiet parts of all finished tracks
```

## Files

| file | role |
|---|---|
| `mine.sh` | the one entry point: checks, separation, notes, cells. Resumable |
| `transcribe.py` | stems to notes: detection, arbitration, velocity, tempo, MIDI |
| `interpret.py` | notes to part: crash gate, riding, quantize, bar consensus |
| `mine_cells.py` | bars to recurring four-beat figures, from any beat, to `.mid` files |
| `contact_sheet.py` | one MIDI file per track with all its patterns, with markers |
| `quiet_parts.py` | calm stretches with an even pulse, in seconds from the stems. Not part of `mine.sh` |

All data is under `work/`, is ignored by git, and can be made again from the audio. The
drum stems are not bit-identical between two demucs runs, because demucs uses random
shifts. Everything after separation is deterministic.

The thresholds are constants at the top of each script. Those in `transcribe.py` and
`interpret.py` were measured and checked by ear, so a change needs a new listening test.
Those in `quiet_parts.py` were only measured, against strokes in random order.

## Handing cells to drumgen

- Import one file at a time with an explicit `--name` (README). The import of a whole
  folder takes no name or tags, and mixes unheard cells into drumgen's curated pools.
- `--auto-tag` discards `--tags`. After the import, patch tags such as `mined` and the
  band name into the `user_cells/` JSON.
- Cell names are `<track>_<rank>_x<recurrence>_<bpm>bpm.mid`.

## Working agreements

- Nothing is verified until a person has heard it. Green selftests mean that the code is
  ready to check. Say that, and do not claim that it works.
- If the output sounds wrong, ask for a bar number and a description, and follow "How to
  fix a wrong sound" in `NOTES.md`. Do not tune thresholds and hope.
- If a refactor must not change the output, compare `work/bars`, `work/parts` and
  `work/sheets` byte by byte before and after. `bars` holds the notes before bar consensus,
  `parts` after it.
- Every script keeps one `--selftest` for the behavior that matters. A rule in the docs
  needs an assertion behind it.
- Deliberate shortcuts get a `ponytail:` comment with the limit and the way to improve it.
- Never commit `refs/`, `work/` or `larsnet/`: copyrighted audio, data made from it, and
  CC BY-NC models.
