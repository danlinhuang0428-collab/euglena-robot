"""
Scheme A v2 - same layout as Ring_A_dots (radial rays, same wave field), with
stronger contrast: high grains higher, low grains lower, big grains bigger,
small grains smaller.  Output: Ring_A_dots_v2.stl / .3mf

usage:  python generate_ring_A_v2.py
"""
import os, sys, math
import numpy as np
import trimesh

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generate_ring_texture import (R_OUT, EDGE_GAP, DOT_PITCH, make_rays,
                                   local_spacing, envelope, field, shimmer,
                                   smoothstep, grain_mesh, report)

CONTRAST = 1.8            # stretch of the wave field around its middle
H_LO, H_HI = 0.45, 6.4    # grain height at the low / high end (was ~0.6 / 4.9)
A_LO, A_HI = 0.55, 1.45   # half length along the ray  (was 0.82 .. 1.40)
B_LO, B_HI = 0.50, 1.18   # half width across the ray  (was 0.66 .. 1.02)
GAP = 0.5                 # min clear gap between neighbouring bases (mm)
MIN_H = 0.4               # two layers


def contrast(u):
    return smoothstep((u - 0.42) * CONTRAST + 0.5)


def build_dots_v2(rays):
    Vs, Fs, off = [], [], 0
    stats = []
    a_max = (DOT_PITCH - GAP) / 2           # neighbours on the same ray
    for k, (th, rs) in rays.items():
        stagger = 0.5 * ((k // 2) % 2) + 0.25 * (k % 2)
        r = rs + 1.6 + stagger * DOT_PITCH
        while r < R_OUT - EDGE_GAP - 1.7:
            rr = np.array([r])
            e = float(envelope(rr, rs)[0])
            uc = float(contrast(field(rr, th))[0])
            h = e * (H_LO + (H_HI - H_LO) * uc)
            h += e * (0.15 + 0.3 * uc) * (float(shimmer(rr, th)[0]) - 0.5)
            if h >= MIN_H:
                g = 0.45 + 0.55 * e                 # still shrinks at the inner edge
                sp = float(local_spacing(k, rr, rays)[0])
                a = min((A_LO + (A_HI - A_LO) * uc) * g, a_max)
                b = min(max((B_LO + (B_HI - B_LO) * uc) * g, B_LO),
                        (sp - GAP) / 2)
                a = max(a, b)                      # keep it radially elongated
                cx, cy = r * math.cos(th), r * math.sin(th)
                V, F = grain_mesh(cx, cy, th, h, a, b)
                Vs.append(V); Fs.append(F + off); off += len(V)
                stats.append((h, a, b))
            r += DOT_PITCH
    m = trimesh.Trimesh(np.vstack(Vs), np.vstack(Fs), process=True)
    m.fix_normals()
    st = np.array(stats)
    for i, n in enumerate(("height", "half-length a", "half-width b")):
        p = np.percentile(st[:, i], [5, 50, 95])
        print(f"  {n:14s} min {st[:, i].min():.2f}  p5 {p[0]:.2f}  median {p[1]:.2f}  "
              f"p95 {p[2]:.2f}  max {st[:, i].max():.2f}")
    return m


if __name__ == "__main__":
    out = os.path.dirname(os.path.abspath(__file__))
    m = build_dots_v2(make_rays())
    report("A_dots_v2", m)
    m.export(os.path.join(out, "Ring_A_dots_v2.stl"))
    m.export(os.path.join(out, "Ring_A_dots_v2.3mf"))
