# Notes

The reasons behind the rules in the code, what failed, and what is still open. You do
not need this file to use the tool. Unless a rule says otherwise, the numbers come from
11 tracks by Kidcrash, Lord Snow and Ruined Families, checked by ear in July 2026.

## Why it only measures

drumgen starts from the idea that the taste in the music stays human. So brainsnares
finds and counts what a drummer played, and no model writes notes. A person decides
which patterns are good.

## Rules that work

**One hit, one note.** A single drum hit leaks into two or three of the separated drums.
Without a filter, that gave 2.31 notes per hit, which sounds like an endless drum solo.
The filter removes each hit that is more than 9 dB below the usual level of its own drum.
Leaked hits are 21 to 30 dB below it. Do not compare the drums with each other: their
normal levels differ by more than 20 dB, so a real kick and hi-hat together looks like a
leak.

**A crash is an accent, but some drummers also keep time on it.** Of all crashes within
0.9 seconds, only the strongest one stays. Four or more cymbal hits in steady eighths or
quarters are timekeeping, so they all stay, and they keep their crash or ride label.

**Toms need their own frequency range.** Cymbals hid about 40% of the heavy tom patterns.
Detection on 60 to 350 Hz brought them back.

**The tempo comes from all drums together.** The first guess is 168 bpm. Before this
rule, six of the 11 tracks came out at half speed. The whole-track MIDI file carries a
tempo change on each beat, so the DAW grid follows the drummer.

**Repeated bars correct each other.** Detection errors are random, but a real part
repeats. If a bar is at least 0.7 similar to a pattern that comes back three or more
times, it takes the form of that pattern. Other bars, such as fills, stay as they are.

**A pattern can start on any beat.** Fixed bars of four beats miss a riff of an odd
length, because each repeat lands on a different beat. On two We Were Skeletons tracks,
fixed bars found no pattern at all. Repeats never overlap, so a steady beat does not
count four times. On 20 tracks, with at most six patterns each, the total went from 72 to
86. On 16 of them, the top pattern now repeats more often. As a control, 8 tracks were
also searched with their beats in random order. Patterns then covered 0 to 17% of the
song, against 4 to 52% in the real order.

**A quiet part needs its pulse, not its hits.** The pattern search needs near-identical
hits, and the leak filter judges each hit against the whole song, so a quiet part loses
strokes before the search starts. `quiet_parts.py` looks for evenly spaced kicks or snares
in seconds, without the tempo tracker. Then it asks into how many steps the cymbals cut one
pulse. The first case was the quiet part of *Shrine Of Azura* (Lord Snow). It is in six,
which the tracker cannot show. On 24 tracks it finds 14 parts in 48 calm stretches. As a
control, the strokes of each stretch were put in random order 8 times. Then 3 of 384 passed.
Nobody checked the finds by ear yet.

## What failed

- Counting patterns in the raw notes. In 52 bars, no bar came back exactly. The grid and
  the repeated-bar rule make patterns countable.
- Measuring the small timing differences that make a drummer sound human. The beat grid
  is not accurate enough: the alignment was 0.78, where 1.0 is random.
- Finding drums by frequency range without separation. In a distorted mix, snare and
  cymbals sound together 71% of the time.
- Very raw recordings. The separation of a lo-fi skramz record was good, but the notes
  were not usable.
- Longer or shorter patterns for quiet parts (December 2026). With six beats, the search
  finds no pattern in *Shrine Of Azura*. With three beats, it finds almost as much in beats
  of random order.
- The note detection of `transcribe.py` on a cut of the song. It lost the two best quiet
  parts, because its filter takes single strokes out of an even run.

The scripts for the first three are in the git history.

## Open problems

**Which beat is the "1".** The search finds what repeats, not where the bar begins, so a
pattern can sound turned around. By a rough score for snare on 2 and 4, 22 of 86 patterns
fit better after a move of one to three beats. Some of those can be real patterns with the
snare on 1, so a fix needs a listening test first.

**Longer and odd patterns.** A pattern is always four beats on a sixteenth-note grid. A riff
of seven beats gives four of its beats. The quiet parts are the exception. The repeated-bar rule for the whole-track part still
uses fixed bars.

## How to fix a wrong sound

1. Name the bar, and describe what sounds wrong.
2. Measure that part: hits per second, the mix of drums, the distance to the grid.
3. Find the missing musical rule. Each past problem was a missing rule, not a wrong
   threshold.
4. Change the code, run it again, and listen again.

If a fix changes almost nothing, the idea behind it is wrong. That happened twice.
