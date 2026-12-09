"""make.fun entry point for the Astral Age Sprint bounty.

The video is produced beforehand by make_video.py in this repository
(the make.fun sandbox has no video tools). This program hands in the
keyframe sheet: it copies keyframes.jpg — made from video.mp4 with the
exact ffmpeg commands in the bounty rules — to the output path and
prints that path.
"""

import os
import shutil


def main():
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    out_path = os.path.join(out_dir, "entry.png")
    here = os.path.dirname(os.path.abspath(__file__))
    shutil.copyfile(os.path.join(here, "keyframes.jpg"), out_path)
    print(out_path)


if __name__ == "__main__":
    main()
