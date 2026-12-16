"""
TPU-on-fabric ring texture generator (no base layer).

Ring: inner diameter 115 mm, outer diameter 250 mm (11.5 cm / 25 cm).
All features follow RADIAL rays (perpendicular to the ring tangent) and grow
outward from the inner edge, which fades in from zero height.

Scheme A  "dots"  : elongated tapered grains on radial rays (close to the
                    reference lattice), size/height driven by a wave-
                    interference field.
Scheme B  "fins"  : continuous radial fins (trapezoid cross-section, flat
                    bottom on the fabric) whose top edge follows the same field.

Everything is a straight vertical extrusion or an inward taper, so nothing
needs support. Output is in millimetres, centred at the origin, z=0 = fabric.

usage:  python generate_ring_texture.py  [outdir]
"""
import sys, os, math
import numpy as np
import trimesh

# ----------------------------------------------------------------- parameters
R_IN = 115.0 / 2          # inner radius (mm)
R_OUT = 250.0 / 2         # outer radius (mm)
EDGE_GAP = 1.0            # keep features this far inside the ring edges
FADE_IN = 24.0            # inner-edge fade length (mm)
RAY_FADE = 14.0           # fade-in length of a newly branching ray (mm)

N_RAYS = 256              # rays at the outer edge
N_START = 128             # rays that already exist at the inner edge
RAY_PITCH = 2 * math.pi * R_OUT / N_RAYS  # target tangential spacing (~3.07)

H_MIN, H_MAX = 0.8, 6.5   # height range inside the fully-faded-in zone (mm)
SHIMMER_AMP = 0.45        # fine ripple on top for the "glitter" (mm)

# fins
FIN_BASE_W = (1.15, 2.0)   # base width clamp; ~45-55% of local ray spacing
FIN_TOP_W = 0.84           # top width = 2 lines of a 0.42 mm line width
FIN_STEP = 0.5             # sampling step along the ray (mm)

# dots
DOT_PITCH = 3.4            # spacing along a ray (mm)
DOT_MIN_H = 0.4            # drop grains lower than 2 layers
DOT_SEG = 14               # polygon resolution of each grain
DOT_H_SCALE = 0.75         # grains a bit lower than fins (max ~4.9 mm)


# ----------------------------------------------------------------- the field
SOURCES = [(26.0, 0.35, 0.0), (24.0, 2.45, 1.7), (28.0, 4.30, 3.1)]  # r, angle, phase


def smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def field(r, th):
    """0..1 wave-interference value (no envelope)."""
    x, y = r * np.cos(th), r * np.sin(th)
    # 1. outward ripple, wavefront bent organically by low angular harmonics
    w1 = np.cos(2 * np.pi * (r - R_IN) / 21.0
                + 1.5 * np.sin(3 * th + 0.4) + 0.8 * np.sin(5 * th - 1.1))
    # 2. three point sources hidden inside the hole -> interference
    w2 = 0
    for sr, sa, ph in SOURCES:
        d = np.hypot(x - sr * np.cos(sa), y - sr * np.sin(sa))
        w2 = w2 + np.cos(2 * np.pi * d / 15.5 + ph)
    w2 = w2 / len(SOURCES)
    # 3. slow swirl of intensity around the ring
    w3 = np.cos(7 * th + 2 * np.pi * r / 47.0 + 0.6)
    s = 0.46 * w1 + 0.36 * w2 + 0.18 * w3
    u = 0.5 + 0.5 * s / 0.92
    return np.clip(u, 0, 1) ** 1.25


def shimmer(r, th):
    """fine, fast ripple -> 'sparkle' on the silk top surfaces"""
    return 0.5 + 0.5 * np.cos(2 * np.pi * r / 5.2 + 2.6 * np.sin(9 * th + 0.3))


def envelope(r, r_start):
    inner = smoothstep((r - (R_IN + EDGE_GAP)) / FADE_IN)
    ray = smoothstep((r - r_start) / RAY_FADE)
    return inner * ray


def height(r, th, r_start):
    e = envelope(r, r_start)
    u = field(r, th)
    return e * (H_MIN + (H_MAX - H_MIN) * u + SHIMMER_AMP * (shimmer(r, th) - 0.5)), u, e


# ----------------------------------------------------------------- rays
def van_der_corput(n, base=2):
    q, denom = 0.0, 1.0
    while n:
        denom *= base
        n, rem = divmod(n, base)
        q += rem / denom
    return q


def branch_front(th):
    """radius where the in-between rays emerge: an organic wavy front."""
    return 104.0 + 5.5 * np.sin(3 * th + 0.9) + 2.5 * np.sin(8 * th - 0.4)


def make_rays(seed=7):
    """N_START rays begin at the inner edge; the remaining rays (between them)
    emerge along a smooth wavy front and fade in, so the tangential spacing
    stays printable and the density grows gradually outward."""
    rng = np.random.default_rng(seed)
    rays = {}
    step = N_RAYS // N_START
    for k in range(N_RAYS):
        th = 2 * np.pi * k / N_RAYS
        if k % step == 0:
            rs = R_IN + EDGE_GAP
        else:
            rs = float(branch_front(th)) + rng.uniform(-1.2, 1.2)
        rays[k] = (th, rs)
    return rays


def local_spacing(k, r, rays):
    """tangential gap to the neighbouring rays at radius r (mm)."""
    fine = r * 2 * np.pi / N_RAYS
    if k % (N_RAYS // N_START):
        return fine + 0 * r
    nb = [rays[(k - 1) % N_RAYS][1], rays[(k + 1) % N_RAYS][1]]
    e_nb = np.mean([smoothstep((r - x) / RAY_FADE) for x in nb], axis=0)
    return 2 * fine * (1 - 0.5 * e_nb)


# ----------------------------------------------------------------- scheme B: fins
def fin_mesh(k, th, rs, rays):
    r0 = rs
    r1 = R_OUT - EDGE_GAP
    if r1 - r0 < 6:
        return None
    rr = np.arange(r0, r1 + 1e-6, FIN_STEP)
    h, u, e = height(rr, th, rs)
    h = np.maximum(h, 0.04)
    # end taper in plan as well, so the fin begins as a point and grows
    plan = 0.35 + 0.65 * smoothstep((rr - r0) / 6.0)
    sp = local_spacing(k, rr, rays)
    wb = np.clip((0.38 + 0.12 * u) * sp, FIN_BASE_W[0], FIN_BASE_W[1]) * plan
    wt = np.minimum(FIN_TOP_W * plan, wb * 0.9)
    radial = np.array([np.cos(th), np.sin(th)])
    tang = np.array([-np.sin(th), np.cos(th)])
    n = len(rr)
    P = np.zeros((n, 4, 3))
    for j, (sx, wz) in enumerate([(-1, 'b'), (1, 'b'), (1, 't'), (-1, 't')]):
        w = wb if wz == 'b' else wt
        xy = rr[:, None] * radial + (sx * w / 2)[:, None] * tang
        P[:, j, :2] = xy
        P[:, j, 2] = 0 if wz == 'b' else h
    V = P.reshape(-1, 3)
    F = []
    for i in range(n - 1):
        a, b = 4 * i, 4 * (i + 1)
        for j in range(4):
            j2 = (j + 1) % 4
            F += [[a + j, b + j, b + j2], [a + j, b + j2, a + j2]]
    F += [[0, 2, 1], [0, 3, 2]]                      # start cap
    l = 4 * (n - 1)
    F += [[l, l + 1, l + 2], [l, l + 2, l + 3]]      # end cap
    m = trimesh.Trimesh(V, np.array(F), process=True)
    m.fix_normals()
    return m


# ----------------------------------------------------------------- scheme A: dots
def grain_mesh(cx, cy, th, h, a, b, flare=1.0):
    """elongated grain: vertical foot (0.4 mm) then tapers to a soft peak."""
    t = np.linspace(0, 2 * np.pi, DOT_SEG, endpoint=False)
    radial = np.array([np.cos(th), np.sin(th)])
    tang = np.array([-np.sin(th), np.cos(th)])
    foot = min(0.4, 0.35 * h)
    # (z, scale) rings - convex, always shrinking -> no overhang
    rings = [(0.0, 1.0), (foot, 1.0), (foot + 0.45 * (h - foot), 0.66),
             (foot + 0.8 * (h - foot), 0.42), (h, 0.24)]
    if flare > 1.0:   # one-layer skirt for more contact with the fabric
        skirt = min(0.2, 0.5 * foot)
        rings = [(0.0, flare), (skirt, flare)] + rings[1:]
    V = []
    for z, s in rings:
        for tt in t:
            p = np.array([cx, cy]) + s * (a * np.cos(tt) * radial + b * np.sin(tt) * tang)
            V.append([p[0], p[1], z])
    V.append([cx, cy, 0.0])   # bottom centre
    V.append([cx, cy, h])     # top centre
    nb, ntop = len(V) - 2, len(V) - 1
    F = []
    for ri in range(len(rings) - 1):
        for j in range(DOT_SEG):
            j2 = (j + 1) % DOT_SEG
            a0, a1 = ri * DOT_SEG + j, ri * DOT_SEG + j2
            b0, b1 = a0 + DOT_SEG, a1 + DOT_SEG
            F += [[a0, a1, b1], [a0, b1, b0]]
    top = (len(rings) - 1) * DOT_SEG
    for j in range(DOT_SEG):
        j2 = (j + 1) % DOT_SEG
        F += [[nb, j2, j], [ntop, top + j, top + j2]]
    return np.array(V), np.array(F)


def build_dots(rays):
    Vs, Fs, off = [], [], 0
    for k, (th, rs) in rays.items():
        stagger = 0.5 * ((k // 2) % 2) + 0.25 * (k % 2)
        r = rs + 1.6 + stagger * DOT_PITCH
        while r < R_OUT - EDGE_GAP - 1.7:
            h, u, e = height(np.array([r]), th, rs)
            h, u, e = float(h[0]) * DOT_H_SCALE, float(u[0]), float(e[0])
            sp = float(local_spacing(k, np.array([r]), rays)[0])
            if h >= DOT_MIN_H:
                s = (0.45 + 0.55 * e) * (0.7 + 0.3 * u)
                a = 0.55 + 0.85 * s      # half length along the ray
                b = min(0.50 + 0.55 * s, 0.36 * sp)  # half width across the ray
                cx, cy = r * math.cos(th), r * math.sin(th)
                V, F = grain_mesh(cx, cy, th, h, a, b)
                Vs.append(V); Fs.append(F + off); off += len(V)
            r += DOT_PITCH
    m = trimesh.Trimesh(np.vstack(Vs), np.vstack(Fs), process=True)
    m.fix_normals()
    return m


def build_fins(rays):
    parts = [m for m in (fin_mesh(k, th, rs, rays) for k, (th, rs) in rays.items()) if m is not None]
    return trimesh.util.concatenate(parts)


def report(name, m):
    b = m.bounds
    print(f"{name}: {len(m.split(only_watertight=False))} bodies, {len(m.faces)} faces, "
          f"watertight={m.is_watertight}, size={np.round(b[1]-b[0],1)} mm, "
          f"zmin={b[0,2]:.3f}, volume={m.volume/1000:.1f} cm3")


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    rays = make_rays()
    A = build_dots(rays)
    B = build_fins(rays)
    report("A_dots", A)
    report("B_fins", B)
    for name, m in (("A_dots", A), ("B_fins", B)):
        m.export(os.path.join(out, f"Ring_{name}.stl"))
        m.export(os.path.join(out, f"Ring_{name}.3mf"))
    print("written to", out)
