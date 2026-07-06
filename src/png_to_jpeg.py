#!/usr/bin/env python3
"""Convert every PNG in a folder to JPEG copies saved in a sub-folder
called "JPGs".

Usage
-----
$ python -m src.png_to_jpeg /path/to/folder     # explicit folder
$ python -m src.png_to_jpeg                     # defaults to current dir
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image


def convert_folder(folder: Path, quality: int = 95) -> None:
    """Convert all *.png files in *folder* to *.jpg copies in <folder>/JPGs."""
    out_dir = folder / "JPGs"
    out_dir.mkdir(exist_ok=True)

    for png_path in folder.glob("*.png"):  # non-recursive
        jpg_path = out_dir / (png_path.stem + ".jpg")

        with Image.open(png_path) as im:
            # Flatten transparency against black; change as needed.
            rgb = im.convert("RGB")
            rgb.save(jpg_path, "JPEG", quality=quality)

        print(f"Converted {png_path.name} -> JPGs/{jpg_path.name}")


def main() -> None:
    target_dir = Path(sys.argv[1] if len(sys.argv) > 1 else ".").expanduser().resolve()
    if not target_dir.is_dir():
        sys.exit(f"Error: {target_dir} is not a directory.")
    convert_folder(target_dir)


if __name__ == "__main__":
    main()
