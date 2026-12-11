#!/usr/bin/env python3
"""Convert compound_eye_extrinsics.yaml into a layout .npz (optional; train.py can read the YAML directly).
Usage: python scripts/make_layout.py configs/compound_eye_extrinsics.yaml configs/layout_19.npz"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ce_ibvs.geometry import layout_from_extrinsics_yaml  # noqa: E402

if __name__ == "__main__":
    lay = layout_from_extrinsics_yaml(sys.argv[1])
    lay.save(sys.argv[2])
    print("saved %d-lens layout to %s" % (lay.num_eyes, sys.argv[2]))
