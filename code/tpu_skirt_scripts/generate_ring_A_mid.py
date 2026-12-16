"""
Scheme A mid - halfway between the original Ring_A_dots and Ring_A_dots_v2.
Same rays, same grain positions; for every grain the height / length / width
are blended:  value = (1 - MIX) * original + MIX * v2.
MIX = 0 -> original A,  MIX = 1 -> v2.   Output: Ring_A_dots_mid.stl / .3mf

usage:  python generate_ring_A_mid.py [MIX]
"""
import os, sys, math
import numpy as np
import trimesh

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generate_ring_texture import (R_OUT, EDGE_GAP, DOT_PITCH, DOT_H_SCALE,
                                   make_rays, local_spacing, envelope, field,
                                   shimmer, height, grain_mesh, report)
from generate_ring_A_v2 import (contrast, H_LO, H_HI, A_LO, A_HI, B_LO, B_HI,
                                GAP, MIN_H)

MIX = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5


def original_grain(r, th, rs, sp):
    h, u, e = height(np.array([r]), th, rs)
    h, u, e = float(h[0]) * DOT_H_SCALE, float(u[0]), float(e[0])
    s = (0.45 + 0.55 * e) * (0.7 + 0.3 * u)
    a = 0.55 + 0.85 * s
    b = min(0.50 + 0.55 * s, 0.36 * sp)
    return h, a, b


def v2_grain(r, th, rs, sp):
    rr = np.array([r])
    e = float(envelope(rr, rs)[0])
    uc = float(contrast(field(rr, th))[0])
    h = e * (H_LO + (H_HI - H_LO) * uc)
    h += e * (0.15 + 0.3 * uc) * (float(shimmer(rr, th)[0]) - 0.5)
    g = 0.45 + 0.55 * e
    a = (A_LO + (A_HI - A_LO) * uc) * g
    b = max((B_LO + (B_HI - B_LO) * uc) * g, B_LO)
    return h, a, b


def build_dots_mid(rays, mix=MIX):
    Vs, Fs, off = [], [], 0
    stats = []
    a_max = (DOT_PITCH - GAP) / 2
    for k, (th, rs) in rays.items():
        stagger = 0.5 * ((k // 2) % 2) + 0.25 * (k % 2)
        r = rs + 1.6 + stagger * DOT_PITCH
        while r < R_OUT - EDGE_GAP - 1.7:
            sp = float(local_spacing(k, np.array([r]), rays)[0])
            g0, g1 = original_grain(r, th, rs, sp), v2_grain(r, th, rs, sp)
            h, a, b = ((1 - mix) * x0 + mix * x1 for x0, x1 in zip(g0, g1))
            if h >= MIN_H:
                a = min(a, a_max)
                b = min(b, (sp - GAP) / 2)
                a = max(a, b)
                cx, cy = r * math.cos(th), r * math.sin(th)
                V, F = grain_mesh(cx, cy, th, h, a, b)
                Vs.append(V); Fs.append(F + off); off += len(V)
                stats.append((h, a, b))
            r += DOT_PITCH
    m = trimesh.Trimesh(np.vstack(Vs), np.vstack(Fs), process=True)
    m.fix_normals()
    st = np.array(stats)
    print(f"  {len(st)} grains, MIX={mix}")
    for i, n in enumerate(("height", "half-length a", "half-width b")):
        p = np.percentile(st[:, i], [5, 50, 95])
        print(f"  {n:14s} min {st[:, i].min():.2f}  p5 {p[0]:.2f}  median {p[1]:.2f}  "
              f"p95 {p[2]:.2f}  max {st[:, i].max():.2f}")
    return m


if __name__ == "__main__":
    out = os.path.dirname(os.path.abspath(__file__))
    m = build_dots_mid(make_rays())
    report("A_dots_mid", m)
    m.export(os.path.join(out, "Ring_A_dots_mid.stl"))
    m.export(os.path.join(out, "Ring_A_dots_mid.3mf"))
