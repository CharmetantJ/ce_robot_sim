#!/usr/bin/env python3
"""Check a multi-goal dataset file, and make it STANDALONE before copying it to another machine.

build_labels_multi*.py creates `images` as a VIRTUAL dataset by default: the file only stores links to the raw.h5
files (absolute paths). On another machine those paths do not exist and h5py returns ZEROS without any error.

  # 1) on the machine where the raw.h5 files still are (Linux): copy the images INTO the file (no re-tracking needed)
  python3 scripts/materialize_images.py /home/justin/ce_dataset/combined_scene1/train_goals_s1.h5 \
                                        /home/justin/ce_dataset/combined_scene2/train_goals_s2.h5 \
                                        /home/justin/ce_dataset/combined_scene3/train_goals_s3.h5

  # 2) after copying to Windows (or any time): verify that the images are real
  python scripts/materialize_images.py --check D:\\data\\combined_scene1\\train_goals_s1.h5

Needs only h5py and numpy. The file grows by the size of the images (about 0.8 GB per 1500 samples, less with lzf).
"""
import argparse
import os
import sys

import h5py


def zero_samples(ds, batch=32):
    """Number of samples whose 19 lens images are ALL zero (= a missing virtual source)."""
    z = 0
    for a in range(0, ds.shape[0], batch):
        blk = ds[a:a + batch]
        z += int((blk.reshape(len(blk), -1).max(axis=1) == 0).sum())
    return z


def check(path):
    with h5py.File(path, "r") as f:
        ds = f["images"]
        virt = bool(getattr(ds, "is_virtual", False))
        z = zero_samples(ds)
        print("%s\n   images %s | virtual=%s | all-zero samples=%d" % (path, tuple(ds.shape), virt, z))
        if virt:
            for s in ds.virtual_sources():
                print("   source: %s  (%s)" % (s.file_name, "found" if os.path.exists(s.file_name) else "MISSING"))
        if z:
            print("   -> PROBLEM: %d samples are all zeros (missing sources). Do not train on this file." % z)
        elif virt:
            print("   -> works HERE, but is not standalone: run without --check on the machine that has the raw.h5 files.")
        else:
            print("   -> OK: standalone and non-empty.")
        return z == 0


def materialize(path, batch=32):
    with h5py.File(path, "r+") as f:
        ds = f["images"]
        if not getattr(ds, "is_virtual", False):
            print("%s: images are already stored in the file - nothing to do" % path)
            return True
        missing = [s.file_name for s in ds.virtual_sources() if not os.path.exists(s.file_name)]
        if missing:
            print("%s: ERROR, source files not found: %s" % (path, sorted(set(missing))))
            return False
        n = ds.shape[0]
        new = f.create_dataset("images_tmp", shape=ds.shape, dtype=ds.dtype, chunks=(1,) + tuple(ds.shape[1:]),
                               compression="lzf")
        zeros = 0
        for a in range(0, n, batch):
            blk = ds[a:a + batch]
            zeros += int((blk.reshape(len(blk), -1).max(axis=1) == 0).sum())
            new[a:a + len(blk)] = blk
        if zeros:
            del f["images_tmp"]
            print("%s: ERROR, %d samples read as all zeros; file left unchanged" % (path, zeros))
            return False
        del f["images"]                      # remove the virtual dataset
        f.move("images_tmp", "images")
        print("%s: %d samples copied into the file (standalone now)" % (path, n))
        return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--check", action="store_true", help="only verify, do not modify")
    a = ap.parse_args()
    ok = all([(check if a.check else materialize)(p) for p in a.files])
    if not a.check and ok:
        print("\nverifying...")
        ok = all([check(p) for p in a.files])
    sys.exit(0 if ok else 1)
