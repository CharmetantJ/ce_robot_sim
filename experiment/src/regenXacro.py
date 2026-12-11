#!/usr/bin/env python3
import math

FOV_SPACING_DEG = 8.0
HEX_SIDE = 5

coords = []
for q in range(-HEX_SIDE, HEX_SIDE + 1):
    for r in range(-HEX_SIDE, HEX_SIDE + 1):
        s = -q - r
        if abs(q) <= HEX_SIDE and abs(r) <= HEX_SIDE and abs(s) <= HEX_SIDE:
            coords.append((q, r))

print(f"Total lenses: {len(coords)}")

for idx, (q, r) in enumerate(coords):
    dx = FOV_SPACING_DEG * (q + r * 0.5)
    dy = FOV_SPACING_DEG * (r * math.sqrt(3) / 2)
    az = math.radians(dx)
    el = math.radians(dy)
    pitch = -el
    yaw   = az
    print(f'    <xacro:ommatidium idx="{idx}" r="0" '
          f'p="{pitch:.6f}" y="{yaw:.6f}" '
          f'parent="compound_eye_base_link"/>')
