#!/usr/bin/env python3
"""ASTRAL AGE entrypoint (make.fun program/v1).

The judge sees the sheet of 8 stills, not the video: this program copies
keyframes.jpg (made from video.mp4 with the exact ffmpeg commands in
RULES.txt) to /output/entry.png and prints that path. Standard library
only; the video itself was made before entering, by render_video.py.
"""
import os
import shutil


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"),
                       "entry.png")
    shutil.copyfile(os.path.join(here, "keyframes.jpg"), out)
    print(out)


if __name__ == "__main__":
    main()
