"""Build a local ImageNet-100 subset from a full ImageNet ImageFolder (train/ and val/, per-class).

    python scripts/make_imagenet100.py --source-root <imagenet> [--data-dir data] [--seed 0]

Picks 100 of the source's 1000 classes with a fixed seed (independent of any run seed) and writes an
ImageFolder of symlinks

    <data-dir>/imagenet100/{train,val}/<wnid>/<image>.JPEG

linking every train and val image of the chosen classes (no sub-sampling: full ImageNet-100). The
source root is passed on the command line so no cluster/user path is baked into the repository.
`val/` is the test set; the engine carves its own validation split from `train/`. Rerunning is
idempotent: correct links are kept, missing ones created.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def link(src: Path, dst: Path) -> None:
    """Create dst as a symlink to src, keeping an already-correct link and refusing a real file."""
    if dst.is_symlink():
        if dst.resolve() == src.resolve():
            return
        dst.unlink()
    elif dst.exists():
        raise FileExistsError(f"{dst} exists and is not a symlink")
    dst.symlink_to(src.resolve())


def build(source: Path, data_dir: Path, seed: int) -> Path:
    """Symlink 100 seeded-random classes of `source` (train/ + val/) into data_dir/imagenet100."""
    wnids = sorted(d.name for d in (source / "train").iterdir() if d.is_dir())
    if len(wnids) < 100:
        raise ValueError(f"{source/'train'} has {len(wnids)} classes, need >= 100")
    rng = np.random.default_rng(seed)
    classes = sorted(rng.choice(wnids, 100, replace=False).tolist())
    out = data_dir / "imagenet100"
    for split in ("train", "val"):
        for wnid in classes:
            src_dir = source / split / wnid
            if not src_dir.is_dir():
                raise FileNotFoundError(f"missing {src_dir}")
            dst_dir = out / split / wnid
            dst_dir.mkdir(parents=True, exist_ok=True)
            for img in sorted(src_dir.iterdir()):
                link(img, dst_dir / img.name)
    (out / "CLASSES.txt").write_text(f"ImageNet-100: seed {seed}, 100 of {len(wnids)} classes\n"
                                     + "\n".join(classes) + "\n")
    for split in ("train", "val"):
        total = sum(len(list((out / split / w).iterdir())) for w in classes)
        print(f"{out/split}: {len(classes)} classes, {total} images")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True,
                        help="full ImageNet ImageFolder with train/<wnid>/ and val/<wnid>/ subfolders")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=0, help="class-selection seed (fixed, not a run seed)")
    args = parser.parse_args()
    build(args.source_root, args.data_dir, args.seed)
