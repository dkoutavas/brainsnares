# brainsnares

Point it at a record and get back the drum patterns that the drummer repeats, as
one-bar MIDI files.

brainsnares isolates the drums, writes down the hits, and counts which patterns come
back. It measures and counts. It does not generate music. It works best on fast, heavy
music in 4/4, and the kick and snare need the most attention from you.

The output is raw material for [drumgen](https://github.com/dkoutavas/drumgen), which
builds drum parts from such patterns. You can also drag it into any DAW (music
production software).

The name comes from Kidcrash, *Snacks*, track 6.

## Install

You need Linux, `git`, `ffmpeg`, [uv](https://docs.astral.sh/uv/getting-started/installation/)
and about 8 GB of free disk space. uv installs the correct Python version for you. An
NVIDIA GPU makes the work faster, but it is not required.

1. Get the code and the Python packages:

   ```sh
   git clone https://github.com/dkoutavas/brainsnares.git
   cd brainsnares
   uv venv --python 3.11 .venv
   uv pip install -r requirements.txt
   ```

2. Get LarsNet, the program that splits a drum track into single drums. Clone it inside
   the `brainsnares` folder:

   ```sh
   git clone https://github.com/polimi-ispl/larsnet.git
   ```

3. Download the [trained files for LarsNet](https://drive.google.com/uc?id=1U8-5924B1ii1cjv9p0MTPzayb00P4qoL&export=download)
   (562 MB). Google can show a virus scan warning, because the file is large.
4. Unzip the download into the `larsnet` folder:

   ```sh
   unzip ~/Downloads/<downloaded file>.zip -d larsnet/
   ```

5. Test the install:

   ```sh
   ./selftest.sh
   ```

   Each line must say `OK`. This test covers the note detection, not the separation. When
   `mine.sh` starts, it tells you if a part of the separation is missing.

## Run

Give `mine.sh` a folder with `.flac`, `.mp3` or `.wav` files. For the first try, use a
folder with one song.

```sh
./mine.sh ~/Music/Some_Album
```

On a laptop GPU (RTX 3060, 6 GB), one track takes about one to two minutes. The first run
also downloads the demucs model, which separates the drums from the band.

- Your audio files stay unchanged. Folders inside the folder are not searched.
- Each track uses about 220 MB in `work/`.
- You can stop at any time. The next run skips the finished tracks.
- A track is known by its file name, so each file needs a different name.
- If a track fails, the script shows the last lines of `work/mine.log` and continues with
  the next track.

## Listen

| Folder | Content |
|---|---|
| `work/sheets/` | One MIDI file per track with all its patterns in a row. Start here. |
| `work/cells/` | One MIDI file per pattern. A one-bar pattern is called a cell. |
| `work/parts/` | The drum part of the whole track. |

1. Drag a file from `work/sheets/` onto a drum instrument in your DAW. The instrument must
   use the General MIDI drum map. With another map, the wrong drums play.
2. Set the tempo of your project to the bpm in the cell file names, for example
   `_01_x17_169bpm.mid`.
3. Listen. Each pattern plays twice, and then one bar is silent. So pattern 1 starts at
   bar 1, pattern 2 at bar 4, and pattern 3 at bar 7. Markers show the same numbers:
   `01 x17` is pattern 1, found 17 times.
4. Take the patterns that you like from `work/cells/`.

Trust your ear, not the count. Some patterns will be wrong.

## Find the quiet parts

The pattern search misses calm passages. After `mine.sh`, run this for all finished
tracks:

```sh
.venv/bin/python quiet_parts.py
```

It lists each calm stretch that keeps an even pulse, with its time in the song. Play the
record at that time first. The text picture shows one pulse, from one even kick or snare
to the next. This example is made up and comes from no record:

```
  0:42.0 for 14 s: kick every 2.00 s, 7 times, 4 cymbal steps in between
      hat       x. x. x. x.
      snare     .. .. X. ..
      kick      X. .. .. .x
```

The files in `work/quiet/` hold the whole stretch as it was played, on the grid of its own
pulse. The name `<track>_quiet_042s_4steps_120bpm.mid` gives the start in seconds, the
cymbal steps in one pulse, and the tempo to set in your DAW. Calm means few hits per second, not a low volume.

## Use the cells in drumgen

In your drumgen folder, import one file at a time and give it a name:

```sh
python midi_reader.py path/to/brainsnares/work/cells/<file>.mid --name <name> --auto-tag
```

## Limits

- Every pattern is four beats long. From a riff in an odd meter, you get four of its
  beats, not the whole riff. The quiet parts do not have this limit.
- Every note is on a sixteenth-note grid. Triplets come out smeared. The files in
  `work/quiet/` use the grid of their own pulse instead.
- The tool does not know which beat is the "1". If a pattern sounds turned around, loop it
  and start the loop one, two or three beats later.
- Kick and snare are the least accurate. Toms and steady cymbals are better.
- The tempo detection expects 140 to 200 bpm. Slower music can come out at the wrong
  speed.
- Very raw recordings do not work, because the drums blur together.

## How it works

```
audio file
  → demucs            the drums, without the band
  → LarsNet           kick, snare, toms, hi-hat and cymbals as separate audio
  → transcribe.py     audio to notes
  → interpret.py      notes to a clean part on the grid
  → mine_cells.py     the patterns that repeat, as one-bar files
  → contact_sheet.py  one file per track for listening

  quiet_parts.py      a separate search for calm passages
```

[NOTES.md](NOTES.md) explains the reasons behind the rules, and what failed.

## Legal

The code is under the MIT license. The LarsNet models have their own license, CC BY-NC
4.0, which does not allow commercial use.

This repository contains no audio, no transcriptions and no models. Do not publish
transcriptions of songs that other people wrote. Use them to learn, and then write your
own patterns.
