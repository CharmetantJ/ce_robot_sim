#!/usr/bin/env python3
"""
generate_hex_dirs.py
--------------------
Computes the 91 directions for a compound eye with a hexagonal layout
of side-length 6 (rings 0..5), distributed on a hemisphere.

The output is a Python list of (az_rad, el_rad) tuples ready to be pasted
into compound_eye.xacro, and also a human-readable table.

Usage:
    python3 generate_hex_dirs.py

Coordinate convention (matches Gazebo camera frame):
    - Camera optical axis points along +X of the camera_link.
    - Azimuth  : rotation about Z (yaw   in the camera plane)
    - Elevation: rotation about Y (pitch in the camera plane)
    The xacro origin rpy for each sub-camera will be (0, -elevation, azimuth)
    relative to a common "compound_eye_base_link".

Hex grid:
    91 cells = sum_{r=0}^{5} (1 if r==0 else 6r) = 1+6+12+18+24+30 = 91  ✓
    Angular spacing between adjacent lenses: FOV_SPACING_DEG
    (tune this to set how much of the scene each lens covers and overlap)
"""

import math
import itertools

# ── tuneable parameters ───────────────────────────────────────────────────────
FOV_SPACING_DEG = 8.0   # angular centre-to-centre spacing between adjacent lenses (degrees)
HEX_SIDE        = 5     # rings 0..5  →  side length 6  →  91 lenses
# ─────────────────────────────────────────────────────────────────────────────


def axial_hex_coords(side):
    """
    Generate all axial (q, r) coordinates for a hex grid of given side length.
    Side length N means rings 0..N-1, total cells = 3N^2 - 3N + 1.
    For side=6: 3*36 - 18 + 1 = 91.
    """
    coords = []
    for q in range(-side, side + 1):
        for r in range(-side, side + 1):
            s = -q - r
            if abs(q) <= side and abs(r) <= side and abs(s) <= side:
                coords.append((q, r))
    return coords


def hex_to_spherical(q, r, spacing_deg):
    """
    Convert axial hex coordinates to (azimuth, elevation) in radians.
    Uses a flat-top hex layout projected onto the sphere.
    """
    # Flat-top hex: x along q-axis, y along r-axis with 60° shear
    dx = spacing_deg * (q + r * 0.5)          # azimuth offset  [deg]
    dy = spacing_deg * (r * math.sqrt(3) / 2) # elevation offset [deg]

    az_rad = math.radians(dx)
    el_rad = math.radians(dy)
    return az_rad, el_rad


def main():
    coords = axial_hex_coords(HEX_SIDE)
    assert len(coords) == 91, f"Expected 91 lenses, got {len(coords)}"

    directions = []
    print(f"{'idx':>4}  {'q':>4}  {'r':>4}  {'az_deg':>9}  {'el_deg':>9}  "
          f"{'rpy[0]':>9}  {'rpy[1]':>9}  {'rpy[2]':>9}")
    print("-" * 80)

    for idx, (q, r) in enumerate(coords):
        az, el = hex_to_spherical(q, r, FOV_SPACING_DEG)
        # xacro rpy for the sub-camera link:
        #   roll  = 0
        #   pitch = -el   (tilt upward/downward)
        #   yaw   = az    (pan left/right)
        rpy = (0.0, -el, az)
        directions.append(rpy)
        print(f"{idx:>4}  {q:>4}  {r:>4}  "
              f"{math.degrees(az):>9.3f}  {math.degrees(el):>9.3f}  "
              f"{rpy[0]:>9.5f}  {rpy[1]:>9.5f}  {rpy[2]:>9.5f}")

    print(f"\nTotal lenses: {len(directions)}")

    # Print as a Python list for embedding directly in xacro generation scripts
    print("\n# ── Python list (rpy tuples, radians) ──────────────────────────────")
    print("DIRECTIONS = [")
    for rpy in directions:
        print(f"    ({rpy[0]:.6f}, {rpy[1]:.6f}, {rpy[2]:.6f}),")
    print("]")

    # Print max total FOV
    max_az = max(abs(math.degrees(r[2])) for r in directions)
    max_el = max(abs(math.degrees(r[1])) for r in directions)
    print(f"\nMax azimuth  offset: ±{max_az:.1f}°")
    print(f"Max elevation offset: ±{max_el:.1f}°")
    print(f"Total hemispheric span: ~{2*max(max_az,max_el):.1f}° diameter")


if __name__ == "__main__":
    main()
