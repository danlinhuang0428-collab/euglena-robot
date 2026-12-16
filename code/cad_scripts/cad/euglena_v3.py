"""
眼虫小机器人 v3 —— 驾驶舱（在 v2 基础上）
运行：WAVE_STL=blender/parts_v2_wave_source.stl <venv>/bin/python cad/euglena_v3.py
     → stl/v3/*.stl、blender/parts_v3/*.stl + manifest.json，并做碰撞/视场/走线/取放检查

改了什么（对应用户 2026-11-11 的需求）：
 1. 驾驶舱外形：沿用用户「圆环」物体的外轮廓（cad/data/cockpit_profile.json），
    水平方向放大 S_WIDEN（底边正好接上支撑筒外壁 51.98），壁厚 3.2；
    6 个孔均匀分布（每 60°），超椭圆圆角 + 内外边 R1.3 圆角。
 2. 下半驾驶舱和支撑筒（圆环轴）一体打印：筒壁一直长到分件线，
    12 个卡扣槽改成完整的椭圆窗（上下各 9mm），绕环转的零件完全不受挡。
    显微镜：上半驾驶舱顶部内侧做一个“套筒定位槽”，形状就是显微镜顶部的外形（+0.3 间隙），
    显微镜从下往上推进去、顶面贴住槽顶，热熔胶固定。
 3. 分件：z = SEAM_Z（孔下方 14mm）。下半有一圈 4mm 高的止口，上半套上去；
    4 对 Ø6×2 磁铁（分件面两边各一片），止口上有一个定位键，只能一个方向放回。
 4. 灯座（lamp_holder）：5mm LED 从下往上插进去，向上照载玻片；载物台 + 2 个压片夹；
    3 条臂用 M3 螺丝固定在下半驾驶舱内壁的 3 个凸台上（螺丝从上面拧，拿掉上半就能操作）。
 5. 摄像头 Arducam B0196：正前方，按用户示例的位置和 6° 仰角；4 个凸台从内壁伸出来托住板子，
    正面开一个按视场角（62.2°×48.8° 再各放 4°）外扩的圆角窗；板子背后全空，线从背后往下走到上层板中心孔。
"""
import math, os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lekiwi_cad as C
import euglena_v2 as V2
import manifold3d
from manifold3d import Manifold, CrossSection, JoinType

box, cyl_z = C.box, C.cyl_z
union, _hull, pol, cone_z = V2.union, V2._hull, V2.pol, V2.cone_z
HERE = os.path.dirname(os.path.abspath(__file__))
STL_DIR = os.path.join(C.ROOT, "stl", "v3")
PARTS_DIR = os.path.join(C.ROOT, "blender", "parts_v3")
REF_DIR = os.path.join(C.ROOT, "blender", "user_refs")

# ======================= 参数 =======================
WALL_T = 3.2                         # 驾驶舱壁厚（和支撑筒一样）
SEAM_Z = 157.0                       # 分件线（用户画的红线约 z 162；孔底在 171，这里再往下 5mm，离孔 14mm）
HOLE_ANGLES = [0, 60, 120, 180, 240, 300]   # 6 个孔，均匀分布（正前方一个，和原设计一样）
HOLE_ZC = 182.2                      # [用户] 原来孔的中心高度
HOLE_HALF_H = 11.3                   # [用户] 原孔高 22.6
HOLE_HALF_W = 16.0                   # 外表面上的半宽（弧长）→ 约 40°，孔间立柱 ~16mm
HOLE_EXP = 3.0                       # 超椭圆指数：2 = 椭圆，越大越接近圆角矩形
HOLE_FILLET = 1.3                    # 孔边内外圆角

# --- 止口 + 磁铁 ---
SPIG_H = 4.0                         # 止口高
SPIG_CLR = 0.15                      # 止口和上半外皮之间的间隙
SKIN_T = 1.5                         # 上半在止口处剩下的外皮厚度
KEY_ANGLE, KEY_W = 0.0, 5.8          # 定位键（上半）/ 键槽（下半，宽 +0.6）
MAG_D, MAG_T = 6.0, 2.0              # 磁铁 Ø6×2（两片合起来 4mm ≥ 3mm）
MAG_RECESS = 0.3                     # 磁铁面比分件面低 0.3（两边共 0.6 的气隙：吸得住，又拿得下来）
MAG_ANGLES = [60, 120, 240, 300]     # 在孔的正下方，避开前面的摄像头和左右两端的载玻片
PAD_DEPTH, PAD_W, PAD_H = 7.6, 10.0, 3.4   # 磁铁凸台：径向深、切向宽、厚

# --- 显微镜定位槽 ---
PLUG_WALL_Z = 208.0                  # 顶部实心塞从这个高度的内壁开始，45° 往里往上长（打印不用支撑）
SOCKET_CLR = 0.3
SOCKET_TOP_GAP = 0.2                 # 显微镜顶面和槽顶之间留给胶

# --- 摄像头 Arducam B0196 [规格: Arducam B0196 datasheet] ---
CAM_O = np.array([39.36, 0.0, 137.22])        # [用户] 示例方块中心
CAM_TILT = 6.0                                # [用户] 示例方块仰角（板子顶部往后靠 6°）
CAM_BOARD, CAM_PCB_T = 38.0, 1.6
CAM_HOLE_PITCH = 28.0                         # 用内圈 28×28 的孔（Ø2.8），M2.5 自攻
CAM_PCB_FRONT = 1.5                           # 板子正面在相机坐标 u=1.5（示例方块前表面）
CAM_MOD, CAM_MOD_H = 8.5, 5.5                 # IMX219 模组 8.5×8.5，镜头高出板面约 5.5 [估计] TODO MEASURE
CAM_FOV_H, CAM_FOV_V = 62.2, 48.8             # [规格]
CAM_FOV_MARGIN = 4.0
CAM_BOSS_D = 5.6
CAM_CONN = (-10.76, -3.2, -15.53, -11.72)     # 背面 ZH 4P 插座（v0,v1,w0,w1），按图纸从正面看在左下 [规格/推断]

# --- 灯座 ---
LAMP_Z0 = 140.0                      # 灯座底面（3 条臂的底面 = 内壁凸台顶面）
ARM_T, ARM_W = 5.0, 8.0
ARM_ANGLES = [90, 180, 270]
HUB_R = 7.0
SLIDE_Z0, SLIDE_T = 175.08, 1.2      # [用户] 载玻片底面
SLIDE_L, SLIDE_W = 76.0, 25.0
POCKET_D = 0.9                       # 载玻片槽深（玻片高出台面 0.3 → 压片夹有 0.3 预压）
STAGE_TOP = SLIDE_Z0 + POCKET_D
STAGE_T = 3.6
STAGE_X, STAGE_Y, STAGE_R = 19.0, 28.0, 6.0
LED_TIP_Z = 167.0                    # LED 顶端离玻片底面 8mm
LED_D, LED_FLANGE_D, LED_FLANGE_T, LED_H = 5.0, 5.8, 1.0, 8.6   # 标准 5mm 直插 LED [规格]
CLIP_PIVOTS = [(16.0, 22.0), (-16.0, -22.0)]
CLIP_T, CLIP_W, CLIP_L = 1.2, 5.0, 12.7

# ======================= 驾驶舱外形 =======================
_prof = json.load(open(os.path.join(HERE, "data", "cockpit_profile.json")))
_Z = np.array([p[0] for p in _prof["z_R"]]); _R = np.array([p[1] for p in _prof["z_R"]])
APEX_Z = _prof["apex_z"]
_k = (_Z >= 118) & (_Z <= 126)
_slope0 = np.polyfit(_Z[_k], _R[_k], 1)
def R0(z):
    """用户外轮廓（z<118 用直线外推，去掉底部往里卷的边）"""
    z = np.asarray(z, float)
    return np.where(z < 118, np.polyval(_slope0, z), np.interp(z, _Z, _R))
JOIN_Z0, JOIN_Z1 = 112.0, 124.0      # 从支撑筒竖直外壁平滑过渡到驾驶舱轮廓
S_WIDEN = V2.CROWN_R1 / float(R0(114.0))
def R_out(z):
    z = np.asarray(z, float)
    r = S_WIDEN * R0(z)
    a, b = JOIN_Z0, JOIN_Z1
    rb = S_WIDEN * R0(b); db = S_WIDEN * (R0(b + 0.5) - R0(b - 0.5))
    t = np.clip((z - a) / (b - a), 0, 1)
    h00, h10, h01, h11 = 2*t**3 - 3*t**2 + 1, t**3 - 2*t**2 + t, -2*t**3 + 3*t**2, t**3 - t**2
    blend = h00 * V2.CROWN_R1 + h01 * rb + h11 * db * (b - a) + h10 * 0
    return np.where(z <= a, V2.CROWN_R1, np.where(z < b, blend, r))
def dR_out(z):
    return (R_out(np.asarray(z) + 0.05) - R_out(np.asarray(z) - 0.05)) / 0.1
def R_in(z):
    """内表面半径（法向偏移 WALL_T 的水平近似，离顶点远的地方很准）"""
    return R_out(z) - WALL_T * np.sqrt(1 + dR_out(z) ** 2)

def _profile_pts():
    zs = list(np.arange(60.0, JOIN_Z1, 0.5)) + list(_Z[_Z >= JOIN_Z1])
    pts = [(float(R_out(z)), float(z)) for z in zs if z < APEX_Z - 0.01]
    return pts
def outer_cs():
    pts = _profile_pts()
    full = pts + [(0.0, APEX_Z)] + [(-x, z) for (x, z) in reversed(pts)]
    return CrossSection([full])
def _half(cs, z0=-1e3, z1=1e3):
    return cs ^ CrossSection.square([200, z1 - z0]).translate([0, z0])
def outer_solid():
    return Manifold.revolve(_half(outer_cs(), 0), 360).rotate([0, 0, 0.37])
def inner_solid():
    return Manifold.revolve(_half(outer_cs().offset(-WALL_T, JoinType.Round, circular_segments=96), 0), 360).rotate([0, 0, 0.37])
def shell_solid():
    o = outer_cs()
    sh = o - o.offset(-WALL_T, JoinType.Round, circular_segments=96)
    return Manifold.revolve(_half(sh, 0), 360).rotate([0, 0, 0.37])

# 止口相关半径
R_SKIN_IN = float(R_out(SEAM_Z + SPIG_H + 1.8)) - SKIN_T
R_SP_OUT = R_SKIN_IN - SPIG_CLR
R_SP_IN = float(R_in(SEAM_Z + SPIG_H))
PAD_R1 = R_SP_IN - 0.2                # 上半磁铁凸台外表面（在止口里面）
PAD_R0 = PAD_R1 - PAD_DEPTH
MAG_R = (PAD_R0 + PAD_R1) / 2

def ring_z(r0, r1, z0, z1, n=360):
    return Manifold.extrude(V2.ring_xy(r0, r1, n), z1 - z0).translate([0, 0, z0])
def sector(a_deg, w, r0=0, r1=200, z0=0, z1=400):
    """以 a_deg 为中心、切向宽 w（直的平行边）的条，从 r0 到 r1"""
    return box(r0, r1, -w / 2, w / 2, z0, z1).rotate([0, 0, a_deg])
def cone_below(A, z_low):
    """{ z <= A - r } 这个区域（往里往上 45° 的锥面以下），从 z_low 开始"""
    h = A - z_low
    return Manifold.cylinder(h, h, 0, 256).translate([0, 0, z_low])

# ---------- 孔：超椭圆 + 内外圆角，贴着曲面弯过去 ----------
def _superellipse(a, b, n, k=120):
    t = np.linspace(0, 2 * np.pi, k, endpoint=False)
    c, s = np.cos(t), np.sin(t)
    return [(a * np.sign(ci) * abs(ci) ** (2 / n), b * np.sign(si) * abs(si) ** (2 / n)) for ci, si in zip(c, s)]
def _layers_cutter(outline_cs, w_list, d_of_w, extra=None):
    """沿深度 w 叠层：每层轮廓外扩 d(w)，相邻两层取凸包 → 带圆角的切刀（局部坐标 u,v,w）"""
    layers = []
    for w in w_list:
        d = d_of_w(w)
        cs = outline_cs.offset(d, JoinType.Round, circular_segments=48) if d > 1e-4 else outline_cs
        if extra is not None:
            cs = extra(w, cs)
        pts = [p for poly in cs.to_polygons() for p in poly]
        layers.append(np.array([[p[0], p[1], w] for p in pts]))
    segs = [Manifold.hull_points(np.vstack([layers[i], layers[i + 1]])) for i in range(len(layers) - 1)]
    return union(segs)
def _fillet_d(w, T, rf):
    if w <= 0 or w >= T: return rf
    if w < rf: return rf - math.sqrt(max(rf * rf - (rf - w) ** 2, 0))
    if w > T - rf: return rf - math.sqrt(max(rf * rf - (rf - (T - w)) ** 2, 0))
    return 0.0
def _fillet_ws(T, rf, K=7):
    a = [rf * (1 - math.cos(math.pi / 2 * k / K)) for k in range(K + 1)]
    return [-2.0] + a + [T - x for x in reversed(a)] + [T + 2.0]

def shell_hole_cutter(theta_deg, zc, half_w, half_h, n_exp, rf):
    R_ref = float(R_out(zc))
    outline = CrossSection([_superellipse(half_w, half_h, n_exp)])
    m = _layers_cutter(outline, _fillet_ws(WALL_T, rf), lambda w: _fillet_d(w, WALL_T, rf))
    m = m.refine_to_length(0.7)
    th0 = math.radians(theta_deg)
    def warp(P):
        P = np.asarray(P)
        u, v, w = P[:, 0], P[:, 1], P[:, 2]
        th = th0 - u / R_ref      # 取负号：保持网格朝向（不然体积为负）
        zs = zc + v
        R = R_out(zs); dR = dR_out(zs); nrm = np.sqrt(1 + dR * dR)
        r = R - w / nrm
        z = zs + w * dR / nrm
        return np.column_stack([r * np.cos(th), r * np.sin(th), z])
    return m.warp_batch(warp)

# ======================= 摄像头 =======================
def cam_frame():
    a = math.radians(CAM_TILT)
    U = np.array([math.cos(a), 0, math.sin(a)]); V = np.array([0, 1.0, 0]); W = np.array([-math.sin(a), 0, math.cos(a)])
    return U, V, W
def cam_place(m):
    """相机局部坐标 (u 朝前, v 朝左, w 朝上) → 世界"""
    U, V, W = cam_frame()
    M = [[U[0], V[0], W[0], CAM_O[0]], [U[1], V[1], W[1], CAM_O[1]], [U[2], V[2], W[2], CAM_O[2]]]
    return m.transform(M)
def cam_box(u0, u1, v0, v1, w0, w1): return cam_place(box(u0, u1, v0, v1, w0, w1))
def cam_cyl_u(d, u0, u1, v, w, n=40):
    return cam_place(Manifold.cylinder(u1 - u0, d / 2, d / 2, n).rotate([0, 90, 0]).translate([u0, v, w]))
def cam_ref():
    h = CAM_BOARD / 2
    pcb = box(CAM_PCB_FRONT - CAM_PCB_T, CAM_PCB_FRONT, -h, h, -h, h)
    for s in (-1, 1):
        for t in (-1, 1):
            pcb -= Manifold.cylinder(4, 1.4, 1.4, 24).rotate([0, 90, 0]).translate([-2, s * CAM_HOLE_PITCH / 2, t * CAM_HOLE_PITCH / 2])
            pcb -= Manifold.cylinder(4, 1.3, 1.3, 24).rotate([0, 90, 0]).translate([-2, s * 17, t * 17])
    mod = box(CAM_PCB_FRONT, CAM_PCB_FRONT + CAM_MOD_H - 1.5, -CAM_MOD / 2, CAM_MOD / 2, -CAM_MOD / 2, CAM_MOD / 2)
    lens = Manifold.cylinder(1.5, 3.0, 3.0, 40).rotate([0, 90, 0]).translate([CAM_PCB_FRONT + CAM_MOD_H - 1.5, 0, 0])
    v0, v1, w0, w1 = CAM_CONN
    conn = box(CAM_PCB_FRONT - CAM_PCB_T - 4.5, CAM_PCB_FRONT - CAM_PCB_T, v0, v1, w0, w1)
    smd = box(CAM_PCB_FRONT - CAM_PCB_T - 1.2, CAM_PCB_FRONT - CAM_PCB_T, -h + 2, h - 2, -h + 2, h - 2)
    return cam_place(pcb + mod + lens + conn + smd)
def cam_lens_u(): return CAM_PCB_FRONT + CAM_MOD_H
def cam_fov(length=160.0):
    """视场锥（从镜头前端往外，水平 62.2°、垂直 48.8°）"""
    u0 = cam_lens_u() - 0.5
    th, tv = math.tan(math.radians(CAM_FOV_H / 2)), math.tan(math.radians(CAM_FOV_V / 2))
    a0 = 1.5
    p0 = [(u0, sv * a0, sw * a0) for sv in (-1, 1) for sw in (-1, 1)]
    p1 = [(u0 + length, sv * (a0 + length * th), sw * (a0 + length * tv)) for sv in (-1, 1) for sw in (-1, 1)]
    return cam_place(Manifold.hull_points(np.array(p0 + p1)))
def cam_axis_out_u():
    """相机光轴和驾驶舱外表面的交点（u）"""
    U, _, _ = cam_frame()
    for u in np.arange(0, 30, 0.01):
        p = CAM_O + u * U
        if math.hypot(p[0], p[1]) >= float(R_out(p[2])): return u
def cam_window_cutter():
    """按视场外扩的圆角窗（外边 R1.2 圆角）"""
    u_start = CAM_PCB_FRONT + CAM_MOD_H - 1.5
    u_out = cam_axis_out_u()
    th = math.tan(math.radians(CAM_FOV_H / 2 + CAM_FOV_MARGIN)); tv = math.tan(math.radians(CAM_FOV_V / 2 + CAM_FOV_MARGIN))
    a0 = 4.8; rf = 1.2
    base = CrossSection([_superellipse(1.0, 1.0, 3.2, 96)])
    us = [u_start - 0.5] + [u_out - rf + rf * math.sin(math.pi / 2 * k / 6) for k in range(7)] + [u_out + 3.0]
    layers = []
    for u in us:
        e = 0.0 if u <= u_out - rf else (rf if u >= u_out else rf - math.sqrt(max(rf * rf - (u - (u_out - rf)) ** 2, 0)))
        a = a0 + max(u - u_start, 0) * th + e; b = a0 + max(u - u_start, 0) * tv + e
        pts = [p for poly in base.scale([a, b]).to_polygons() for p in poly]
        layers.append(np.array([[u, p[0], p[1]] for p in pts]))
    segs = [Manifold.hull_points(np.vstack([layers[i], layers[i + 1]])) for i in range(len(layers) - 1)]
    return cam_place(union(segs))
def cam_board_keepout():
    h = CAM_BOARD / 2 + 0.4
    return cam_box(CAM_PCB_FRONT - CAM_PCB_T - 2.0, CAM_PCB_FRONT + 0.25, -h, h, -h, h) + \
           cam_box(CAM_PCB_FRONT, CAM_PCB_FRONT + CAM_MOD_H + 0.3, -CAM_MOD / 2 - 0.6, CAM_MOD / 2 + 0.6, -CAM_MOD / 2 - 0.6, CAM_MOD / 2 + 0.6)
def cam_bosses(osol):
    U, _, _ = cam_frame()
    out = []
    for s in (-1, 1):
        for t in (-1, 1):
            v, w = s * CAM_HOLE_PITCH / 2, t * CAM_HOLE_PITCH / 2
            b = cam_cyl_u(CAM_BOSS_D, CAM_PCB_FRONT, CAM_PCB_FRONT + 16, v, w)
            L = 9.0
            g = _hull(b + b.translate(list(U * L + np.array([0, 0, -L]))))     # 45° 托（打印不悬空）
            out.append((b + g) ^ osol)
    m = union(out)
    m -= cam_board_keepout()
    for s in (-1, 1):
        for t in (-1, 1):
            m -= cam_cyl_u(2.1, CAM_PCB_FRONT - 1, CAM_PCB_FRONT + 7, s * CAM_HOLE_PITCH / 2, t * CAM_HOLE_PITCH / 2, 24)
    return m
def cam_cable_keepout():
    """插头 + 线：板子背面下半整块空间留空，再从板子下面绕到前壁内侧往下，沿上层板走到中心孔"""
    k = cam_box(CAM_PCB_FRONT - CAM_PCB_T - 14, CAM_PCB_FRONT - CAM_PCB_T, -CAM_BOARD / 2, CAM_BOARD / 2, -CAM_BOARD / 2, -4)
    k += box(30, 46.5, -5, 5, 112.5, 117.0)          # 板子下沿下面，往前壁走
    k += box(42.5, 47.0, -3.5, 3.5, 79.0, 117.0)      # 沿前壁内侧往下（UNO 边和筒壁之间）
    k += box(6.0, 47.0, -3.5, 3.5, 78.0, 81.5)         # UNO 下面，贴着上层板走到中心孔
    return k

# ======================= 下半驾驶舱 + 支撑筒（一体） =======================
def clip_window_cutter(a):
    ell = CrossSection.circle(1.0, 64).scale([V2.NOTCH_DEPTH, V2.NOTCH_W / 2])
    cut = Manifold.extrude(ell, 16).translate([0, 0, -8]).rotate([0, 90, 0])
    return cut.translate([V2.RING_R, 0, V2.RING_Z + 0.013]).rotate([0, 0, a])

def cockpit_lower(yaw):
    z0 = V2.DECK_TOP
    osol = outer_solid()
    m = shell_solid().trim_by_plane([0, 0, 1], z0).trim_by_plane([0, 0, -1], -SEAM_Z)
    for a in V2.notch_angles():                    # 12 个卡扣窗：上下对称的椭圆（宽 6，环心上下各 9）
        m -= clip_window_cutter(a)
    m += V2.central_ring()
    for a in V2.SEP_ANGLES:
        d = Manifold.cylinder(V2.SEP_T, V2.SEP_D / 2, V2.SEP_D / 2, 48).translate([0, 0, -V2.SEP_T / 2]).rotate([90, 0, 0]).translate([V2.RING_R, 0, V2.RING_Z])
        foot = box(V2.RING_R - V2.CROWN_T / 2 + 0.2, V2.RING_R + V2.CROWN_T / 2 - 0.2, -V2.SEP_T / 2, V2.SEP_T / 2, V2.RING_Z - V2.SEP_D / 2 - 2.2, V2.RING_Z - V2.SEP_D / 2 - 2.0)
        m += _hull(d + foot).rotate([0, 0, a])
    # 法兰 + 螺丝耳（同 v2）
    m += Manifold.extrude(V2.ring_xy(V2.CROWN_R0, V2.FLANGE_R1, 240), V2.FLANGE_H).translate([0, 0, z0])
    m += Manifold.cylinder(V2.FLANGE_R1 - V2.CROWN_R1, V2.FLANGE_R1 - 0.3, V2.CROWN_R1 - 0.3, 240).translate([0, 0, z0 + V2.FLANGE_H - 0.3]).rotate([0, 0, 0.37]) \
         - Manifold.extrude(CrossSection.circle(V2.CROWN_R0 + 0.05, 240), 20).translate([0, 0, z0])
    lugs = V2.choose_lug_angles(yaw)
    for a in lugs:
        lug = _hull(cyl_z(V2.LUG_W, V2.FLANGE_H, V2.LUG_SCREW_R, 0, z0) + box(V2.CROWN_R1 - 1, V2.CROWN_R1, -V2.LUG_W / 2, V2.LUG_W / 2, z0, z0 + V2.FLANGE_H))
        lug += _hull(box(V2.CROWN_R1 - 1, V2.CROWN_R1, -2, 2, z0, z0 + V2.FLANGE_H + 8) + box(V2.LUG_SCREW_R - 4.2, V2.LUG_SCREW_R - 4, -2, 2, z0, z0 + V2.FLANGE_H))
        m += lug.rotate([0, 0, a])
    for a in lugs:
        m -= cyl_z(C.M3_CLR, 20, *pol(V2.LUG_SCREW_R, a), z0 - 5)
        m -= cyl_z(V2.HEAD_D + 0.6, 30, *pol(V2.LUG_SCREW_R, a), z0 + V2.FLANGE_H)
    for name, phi, w, za, zr, zc in V2.crown_windows(yaw):
        m -= V2.window_cutter(phi, w, za, zr, zc)
    # 止口（顶面 45° 斜，内侧高）+ 定位键槽
    spig = ring_z(R_SP_IN, R_SP_OUT, SEAM_Z - 0.6, SEAM_Z + SPIG_H + 3) ^ cone_below(SEAM_Z + SPIG_H + R_SP_OUT, SEAM_Z - 10)
    spig -= sector(KEY_ANGLE, KEY_W + 0.6, z0=SEAM_Z - 0.01)
    m += spig
    # 磁铁凸台（下半）：顶面 = 分件面，下面 45° 托
    for a in MAG_ANGLES:
        top = box(PAD_R0, float(R_in(SEAM_Z)) + 1.0, -PAD_W / 2, PAD_W / 2, SEAM_Z - PAD_H, SEAM_Z)
        bot = box(float(R_in(SEAM_Z - PAD_H - PAD_DEPTH)) - 0.1, float(R_in(SEAM_Z - PAD_H - PAD_DEPTH)) + 1.0, -PAD_W / 2, PAD_W / 2, SEAM_Z - PAD_H - PAD_DEPTH - 1.5, SEAM_Z - PAD_H)
        p = _hull(top + bot).rotate([0, 0, a]) ^ osol
        m += p.trim_by_plane([0, 0, -1], -SEAM_Z)
    # 灯座的 3 个凸台
    for a in ARM_ANGLES:
        rs = lamp_screw_r()
        ri = float(R_in(LAMP_Z0))
        top = box(rs - 5.0, ri + 1.0, -6, 6, LAMP_Z0 - 3.0, LAMP_Z0)
        bot = box(float(R_in(LAMP_Z0 - 16)) - 0.1, float(R_in(LAMP_Z0 - 16)) + 1.0, -6, 6, LAMP_Z0 - 17.5, LAMP_Z0 - 3.0)
        m += _hull(top + bot).rotate([0, 0, a]) ^ osol
        m -= cyl_z(C.M3_PILOT, 12, *pol(rs, a), LAMP_Z0 - 11)
    # 摄像头：4 个凸台 + 视场窗
    m += cam_bosses(osol)
    m -= cam_window_cutter()
    # 磁铁孔
    for a in MAG_ANGLES:
        m -= Manifold.cylinder(MAG_T + MAG_RECESS + 1, (MAG_D + 0.25) / 2, (MAG_D + 0.25) / 2, 48).translate([*pol(MAG_R, a), SEAM_Z - MAG_T - MAG_RECESS])
    return m, lugs

# ======================= 上半驾驶舱 =======================
def socket_pocket():
    """显微镜顶部的“往下扫”的形状（每层轮廓 +0.3，往下累积并集），显微镜能从下往上推进去"""
    mic = load_ref("microscope_camera_platform_arducam_b0196")
    top = mic.bounding_box()[5] + SOCKET_TOP_GAP
    dz = 0.5
    acc = None; slabs = []
    z = top
    while z > PLUG_WALL_Z - 4:
        zb = z - dz
        cs = CrossSection()
        for zz in (min(z, top - SOCKET_TOP_GAP) - 0.01, zb + 0.01):
            s = mic.slice(zz)
            if not s.is_empty(): cs = cs + s
        if not cs.is_empty(): cs = cs.offset(SOCKET_CLR, JoinType.Round, circular_segments=24)
        acc = cs if acc is None else (acc + cs if not cs.is_empty() else acc)
        if acc is not None and not acc.is_empty():
            slabs.append(Manifold.extrude(acc, dz + 0.02).translate([0, 0, zb - 0.01]))
        z = zb
    return union(slabs)

def cockpit_upper():
    osol = outer_solid(); isol = inner_solid()
    m = shell_solid().trim_by_plane([0, 0, 1], SEAM_Z)
    # 止口凹槽（留一条定位键）：顶面往里 45° 升高，打印不悬空
    rec = ring_z(R_SP_IN - 0.1, R_SKIN_IN, SEAM_Z - 1, SEAM_Z + SPIG_H + 6) ^ cone_below(SEAM_Z + SPIG_H + SPIG_CLR * 2 + R_SKIN_IN, SEAM_Z - 10)
    rec -= sector(KEY_ANGLE, KEY_W, z0=SEAM_Z - 2)
    m -= rec
    # 磁铁凸台（上半）：从床面长起来，顶面 45° 并进内壁
    for a in MAG_ANGLES:
        blk = box(PAD_R0, PAD_R1, -PAD_W / 2, PAD_W / 2, SEAM_Z, SEAM_Z + PAD_H)
        tip = box(float(R_in(SEAM_Z + PAD_H + PAD_DEPTH + 1)) - 0.5, float(R_in(SEAM_Z + PAD_H + PAD_DEPTH + 1)) + 1.0, -PAD_W / 2, PAD_W / 2, SEAM_Z + SPIG_H + 2.5, SEAM_Z + PAD_H + PAD_DEPTH + 0.6)
        lo = box(PAD_R0, PAD_R1, -PAD_W / 2, PAD_W / 2, SEAM_Z, SEAM_Z + 0.01)
        p = (_hull(blk + tip) + lo).rotate([0, 0, a]) ^ osol
        p -= ring_z(PAD_R1, 90, SEAM_Z - 1, SEAM_Z + 30) ^ cone_below(SEAM_Z + SPIG_H + SPIG_CLR * 2 + R_SKIN_IN, SEAM_Z - 10)   # 让开下半的止口
        m += p
    # 顶部实心塞（45° 锥面以上）+ 显微镜定位槽
    zp = PLUG_WALL_Z + float(R_in(PLUG_WALL_Z))
    plug = isol - cone_below(zp, PLUG_WALL_Z - 60)
    plug = plug.trim_by_plane([0, 0, 1], PLUG_WALL_Z - 2)
    m += plug
    m -= socket_pocket()
    # 6 个孔
    cut = union([shell_hole_cutter(a, HOLE_ZC, HOLE_HALF_W, HOLE_HALF_H, HOLE_EXP, HOLE_FILLET) for a in HOLE_ANGLES])
    m -= cut
    # 磁铁孔
    for a in MAG_ANGLES:
        m -= Manifold.cylinder(MAG_T + MAG_RECESS + 1, (MAG_D + 0.25) / 2, (MAG_D + 0.25) / 2, 48).translate([*pol(MAG_R, a), SEAM_Z - 1])
    return m

# ======================= 灯座 + 压片夹 =======================
def lamp_screw_r(): return float(R_in(LAMP_Z0 + ARM_T)) - 6.0
def stage_outline():
    return CrossSection.square([2 * (STAGE_X - STAGE_R), 2 * (STAGE_Y - STAGE_R)], True).offset(STAGE_R, JoinType.Round, circular_segments=48)
def lamp_holder():
    z_hub1 = LAMP_Z0 + 6.0
    z_st0 = STAGE_TOP - STAGE_T
    hub = cyl_z(2 * HUB_R, z_hub1 - LAMP_Z0, z=LAMP_Z0)
    loft = Manifold.hull(Manifold.extrude(CrossSection.circle(HUB_R, 64), 0.01).translate([0, 0, z_hub1]) +
                         Manifold.extrude(stage_outline(), 0.01).translate([0, 0, z_st0]))
    stage = Manifold.extrude(stage_outline(), STAGE_T).translate([0, 0, z_st0])
    m = hub + loft + stage
    rs = lamp_screw_r()
    for a in ARM_ANGLES:
        arm = _hull(box(0, 0.01, -ARM_W / 2, ARM_W / 2, LAMP_Z0, LAMP_Z0 + ARM_T) + cyl_z(10, ARM_T, rs, 0, LAMP_Z0))
        arm -= cyl_z(C.M3_CLR, 20, rs, 0, LAMP_Z0 - 1)
        m += arm.rotate([0, 0, a])
    # 载玻片槽、扩散纸凹位、光路、LED 孔
    m -= box(-SLIDE_W / 2 - 0.3, SLIDE_W / 2 + 0.3, -SLIDE_L / 2 - 5, SLIDE_L / 2 + 5, SLIDE_Z0, SLIDE_Z0 + 10)
    m -= cyl_z(11, 0.5 + 0.01, z=SLIDE_Z0 - 0.5)
    m -= Manifold.cylinder(SLIDE_Z0 - LED_TIP_Z + 0.02, 2.7, 4.6, 64).translate([0, 0, LED_TIP_Z - 0.01])
    fl0 = LED_TIP_Z - LED_H
    m -= cyl_z(LED_D + 0.2, LED_TIP_Z - fl0 - LED_FLANGE_T + 0.5, z=fl0 + LED_FLANGE_T)
    m -= cyl_z(LED_FLANGE_D + 0.4, fl0 + LED_FLANGE_T - LAMP_Z0 + 1, z=LAMP_Z0 - 1)
    for (x, y) in CLIP_PIVOTS:
        m -= cyl_z(2.1, 6.5, x, y, STAGE_TOP - 6)
    return m
def led_ref():
    fl0 = LED_TIP_Z - LED_H
    m = cyl_z(LED_FLANGE_D, LED_FLANGE_T, z=fl0)
    m += cyl_z(LED_D, LED_H - LED_FLANGE_T - LED_D / 2, z=fl0 + LED_FLANGE_T)
    m += Manifold.sphere(LED_D / 2, 32).translate([0, 0, LED_TIP_Z - LED_D / 2])
    m += cyl_z(0.5, 25, -1.27, 0, fl0 - 25) + cyl_z(0.5, 25, 1.27, 0, fl0 - 25)
    return m
def stage_clip_local():
    """压片夹（平放打印）：原点 = 螺丝孔，臂朝 +x"""
    m = _hull(cyl_z(6.5, CLIP_T) + cyl_z(CLIP_W, CLIP_T, CLIP_L, 0))
    m -= cyl_z(2.8, 5, z=-1)
    return m
def stage_clips_world():
    out = []
    for (x, y) in CLIP_PIVOTS:
        tx, ty = math.copysign(7.0, x), math.copysign(13.0, y)       # 压在玻片边上（玻片半宽 12.5）
        ang = math.degrees(math.atan2(ty - y, tx - x))
        out.append(stage_clip_local().rotate([0, 0, ang]).translate([x, y, SLIDE_Z0 + SLIDE_T + 0.02]))
    return out

# ======================= 参考件 =======================
def load_ref(name):
    import trimesh
    from manifold3d import Mesh
    t = trimesh.load(os.path.join(REF_DIR, name + ".stl"))
    if t.volume < 0: t.invert()
    return Manifold(Mesh(vert_properties=np.asarray(t.vertices, dtype=np.float32), tri_verts=np.asarray(t.faces, dtype=np.uint32)))
def microscope_board_ref():
    """显微镜里那块 B0196 板（用户模型里没画）：夹在镜头座和平台之间，转 45°"""
    return box(-19, 19, -19, 19, 200.2, 201.8).rotate([0, 0, 45])
def slide_ref():
    return box(-SLIDE_W / 2, SLIDE_W / 2, -SLIDE_L / 2, SLIDE_L / 2, SLIDE_Z0, SLIDE_Z0 + SLIDE_T)

# ======================= 总装 + 检查 =======================
def build():
    yaw, lugs, parts, refs = V2.build()
    low, lugs3 = cockpit_lower(yaw)
    assert lugs3 == lugs
    parts.pop("crown_ring")
    parts["cockpit_lower_crown"] = low
    parts["cockpit_upper"] = cockpit_upper()
    parts["lamp_holder"] = lamp_holder()
    for i, c in enumerate(stage_clips_world()): parts[f"stage_clip_{i + 1}"] = c
    refs["camera_B0196"] = cam_ref()
    refs["led_5mm"] = led_ref()
    refs["slide"] = slide_ref()
    refs["microscope_platform"] = load_ref("microscope_camera_platform_arducam_b0196")
    refs["microscope_spacer"] = load_ref("microscope_lens_spacer_arducam_b0196")
    refs["microscope_board"] = microscope_board_ref()
    return yaw, lugs, parts, refs

def clip_sweeps():
    """每个卡扣：宽 5、半径 4.5，绕管转一圈扫过的空间（不含管本身）"""
    out = []
    for a in V2.notch_angles():
        ring = CrossSection.circle(4.5, 64) - CrossSection.circle(V2.TUBE_D / 2 + 0.1, 64)
        s = Manifold.extrude(ring, 5.0).translate([0, 0, -2.5]).rotate([90, 0, 0]).translate([V2.RING_R, 0, V2.RING_Z]).rotate([0, 0, a])
        out.append(s)
    return union(out)

def check3(yaw, lugs, parts, refs, wave=None):
    hits = []
    allp = dict(parts); allp.update(refs)
    old = C.assembly_parts()
    for k, v in old.items():
        if k.startswith(("mount", "servo", "hub", "wheel")): allp["chassis_" + k] = v
    allp["leg_1"] = C.place(C.leg().translate([C.LEG_R, 0, C.PLATE_Z1]), C.LEG_PHI[0])
    allp["leg_3"] = C.place(C.leg().translate([C.LEG_R, 0, C.PLATE_Z1]), C.LEG_PHI[2])
    if wave is not None: allp["wave_ring_gear"] = wave
    allow = {frozenset(("pinion_m1.5_z24", "motor_JS30")), frozenset(("motor_tower", "motor_JS30")),
             frozenset(("microscope_platform", "microscope_board")), frozenset(("microscope_spacer", "microscope_board")),
             frozenset(("microscope_platform", "microscope_spacer"))}
    names = list(allp)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            if a.startswith("chassis_") and b.startswith("chassis_"): continue
            if frozenset((a, b)) in allow: continue
            v = (allp[a] ^ allp[b]).volume()
            if v > 0.05: hits.append((a, b, round(v, 2)))
    ks = V2.keepouts(yaw, lugs)
    ks.pop("ws_plugs_above_ring", None)
    ks["clip_sweep"] = clip_sweeps()
    ks["camera_fov"] = cam_fov()
    ks["camera_cable"] = cam_cable_keepout()
    for kn, k in ks.items():
        for a in names:
            if kn == "pinion_sweep" and a in ("pinion_m1.5_z24", "motor_JS30", "wave_ring_gear"): continue
            if kn == "camera_fov" and a == "camera_B0196": continue
            if kn == "camera_cable" and a == "camera_B0196": continue
            v = (allp[a] ^ k).volume()
            if v > 0.05: hits.append((a, "keepout:" + kn, round(v, 2)))
    # 上半拿起来：连同显微镜一起竖直往上，0.5~70mm 每一步都不能碰到下面的东西
    moving = union([parts["cockpit_upper"], refs["microscope_platform"], refs["microscope_spacer"], refs["microscope_board"]])
    staying = union([parts["cockpit_lower_crown"], parts["lamp_holder"], refs["slide"], refs["led_5mm"], refs["camera_B0196"]] +
                    [parts[k] for k in parts if k.startswith("stage_clip")])
    worst = 0
    for d in list(np.arange(0.5, 10, 0.5)) + list(np.arange(10, 72, 2)):
        worst = max(worst, (moving.translate([0, 0, d]) ^ staying).volume())
    if worst > 0.05: hits.append(("cockpit_upper(抬起)", "下半/灯座/玻片", round(worst, 2)))
    return hits

def export3(yaw, lugs, parts, refs):
    import trimesh
    os.makedirs(STL_DIR, exist_ok=True); os.makedirs(PARTS_DIR, exist_ok=True)
    def clean(m):
        ps = [q for q in m.decompose() if q.volume() > 1.0]
        return union(ps)
    def tm(m):
        mesh = m.to_mesh()
        return trimesh.Trimesh(vertices=np.array(mesh.vert_properties)[:, :3], faces=np.array(mesh.tri_verts), process=False)
    orient = {
        "cockpit_lower_crown": lambda m: m,                                   # 法兰贴床
        "cockpit_upper": lambda m: m,                                         # 分件面贴床
        "lamp_holder": lambda m: m,                                           # 臂的底面贴床
        "stage_clip_1": lambda m: stage_clip_local(), "stage_clip_2": lambda m: stage_clip_local(),
    }
    rep = []
    new = ["cockpit_lower_crown", "cockpit_upper", "lamp_holder", "stage_clip_1"]
    for n in parts:
        m = clean(parts[n])
        tm(m).export(os.path.join(PARTS_DIR, n + ".stl"))
        if n in new:
            pm = orient[n](m)
            bb = pm.bounding_box(); pm = pm.translate([-(bb[0] + bb[3]) / 2, -(bb[1] + bb[4]) / 2, -bb[2]])
            t = tm(pm)
            fn = "stage_clip_x2" if n == "stage_clip_1" else n
            t.export(os.path.join(STL_DIR, fn + ".stl"))
            rep.append((fn, [round(float(e), 1) for e in t.extents], round(m.volume() / 1000, 1), "cm³", "bodies", len(m.decompose()), "watertight", t.is_watertight))
    for n, m in refs.items():
        tm(m).export(os.path.join(PARTS_DIR, n + ".stl"))
    man = {"yaw": yaw, "lugs": lugs, "printed": [n for n in parts], "refs": list(refs),
           "dims": {"seam_z": SEAM_Z, "s_widen": S_WIDEN, "wall_t": WALL_T, "mag_angles": MAG_ANGLES,
                    "hole_angles": HOLE_ANGLES, "camera_center": CAM_O.tolist(), "camera_tilt": CAM_TILT}}
    json.dump(man, open(os.path.join(PARTS_DIR, "manifest.json"), "w"), indent=2, ensure_ascii=False)
    return rep

if __name__ == "__main__":
    import time
    t0 = time.time()
    print(f"驾驶舱水平放大 S_WIDEN = {S_WIDEN:.4f}；分件线 z={SEAM_Z}；止口 r {R_SP_IN:.2f}–{R_SP_OUT:.2f}，外皮内径 {R_SKIN_IN:.2f}")
    print(f"载玻片高度处内壁半径 {float(R_in(176)):.2f}（玻片角 r=40.0）；摄像头光轴出外壁 u={cam_axis_out_u():.2f}")
    yaw, lugs, parts, refs = build()
    print("build", round(time.time() - t0, 1), "s")
    wave = None
    if os.environ.get("WAVE_STL"):
        wave = V2.wave_ring_with_gear(V2.load_wave())
    hits = check3(yaw, lugs, parts, refs, wave)
    print("==== 碰撞 / 视场 / 走线 / 取放检查 ====")
    for h in hits: print("  干涉:", h)
    if not hits: print("  零干涉")
    print("check", round(time.time() - t0, 1), "s")
    if "--no-export" not in sys.argv:
        for r in export3(yaw, lugs, parts, refs): print("  ", r)
