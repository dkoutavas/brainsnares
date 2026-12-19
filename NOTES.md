# Notes

The reasons behind the rules in the code, what failed, and what is still open. You do
not need this file to use the tool. The numbers come from 11 reference tracks by
Kidcrash, Lord Snow and Ruined Families, checked by ear in July 2026.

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

## What failed

- Counting patterns in the raw notes. In 52 bars, no bar came back exactly. The grid and
  the repeated-bar rule make patterns countable.
- Measuring the small timing differences that make a drummer sound human. The beat grid
  is not accurate enough: the alignment was 0.78, where 1.0 is random.
- Finding drums by frequency range without separation. In a distorted mix, snare and
  cymbals sound together 71% of the time.
- Very raw recordings. The separation of a lo-fi skramz record was good, but the notes
  were not usable.

The scripts for the first three are in the git history.

## Open problems

**Where the bar begins.** The code counts bars in groups of four beats from the first beat
it finds. Nothing makes sure that this beat is the "1". A rough score for snare on 2 and 4
says that 20 of 51 patterns fit better after a move of one to three beats. Some of those
can be real patterns with the snare on 1, so a fix needs a listening test first. This is
a possible cause of the weak kick and snare.

**Other meters.** Every bar is 4/4 on a sixteenth-note grid.

## How to fix a wrong sound

1. Name the bar, and describe what sounds wrong.
2. Measure that part: hits per second, the mix of drums, the distance to the grid.
3. Find the missing musical rule. Each past problem was a missing rule, not a wrong
   threshold.
4. Change the code, run it again, and listen again.

If a fix changes almost nothing, the idea behind it is wrong. That happened twice.
