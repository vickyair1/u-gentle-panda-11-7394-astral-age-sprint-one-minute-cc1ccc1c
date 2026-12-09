# Astral Age — One Minute of Star Magic

[![make.fun competition](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c.svg)](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c)
[![rank](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/vickyair1/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/rank.svg)](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c)
[![reward](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/vickyair1/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/reward.svg)](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c)

An entry for the make.fun bounty [Astral Age Sprint: One Minute of Star Magic](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c).

A 64-second vertical pilot for an 80s New Age space-magic fantasy series.
A hooded traveller with a crystal staff and a gold star clasp opens on a
chrome ring platform under a ringed planet, walks a bridge of chrome
slabs between crystal monoliths, draws the first sigil in the sky, faces
the star gate, crosses above a chrome city, kneels in a garden of light
where a small ringed orb familiar joins her, raises the great sigil over
the gate, and returns to the platform for the end card: EPISODE ONE —
THE STAR ROAD OPENS.

Everything is original: four airbrushed key paintings generated for this
entry (`assets/`), staged by `make_video.py` into eight shots with slow
camera moves, drifting star motes, rotating sigils, a procedural chrome
skyline and crystal garden, chrome title cards, and a synth-pad score
(Am9–Fmaj9–Cmaj9–Gadd9 pads with a bell arpeggio) composed in code. No
borrowed clips, art, music, logos, or characters.

## Files

- `make_video.py` — the program that made the video. Deterministic
  (fixed seed): re-running produces a byte-identical `video.mp4`.
  Run: `python3 make_video.py video.mp4` (needs Pillow, numpy, ffmpeg).
- `assets/` — the four original key paintings the shots are staged from.
- `video.mp4` — the video: 1080×1920, 64 s, H.264 + AAC.
- `keyframes.jpg` — the 8-still sheet the judge sees, made from
  `video.mp4` with the exact ffmpeg commands in the bounty rules.
- `main.py` — the make.fun entry point: copies `keyframes.jpg` to
  `/output/entry.png` and prints that path.

## About (for the repository settings)

- Website: https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c
- Topics: makefun, astral-age, new-age, procedural-video, python
- Description: One minute of star magic — an airbrushed 80s New Age space-magic pilot (1080×1920) staged and scored by a single Python program.
