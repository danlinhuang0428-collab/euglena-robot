"""
眼虫小机器人 v4 —— 波浪环 + 底托 + 齿轮轴孔 + 磁铁贴片区 + 显微镜螺丝孔（在 v3 基础上）
运行：<venv>/bin/python cad/euglena_v4.py   → stl/v4/*.stl、blender/parts_v4/*.stl + manifest.json，并做检查

改了什么（对应用户 2026-11-11 第二轮反馈）：
 1. 波浪环（wave_ring_v4）：尺寸按用户放大后的模型（外径 Ø190.3，内径 Ø152），
    顶面（6 个波峰，z 87.8–100）原样保留（cad/data/wave_top_user.json）。
    下半部分往里收：内齿圈回到 m1.5×90（分度圆 R67.5），正好和原来的 24 齿小齿轮啮合；
    外壁从顶边往下内凹（R95.15 → R89），内壁在齿圈上方用 S 形曲面过渡到 R76。
    底面有一圈 90° V 形槽，坐在底托爪的小球头上：既托住、又对中，接触面积很小。
 2. 上层板 + 底托（top_deck_v4）：从上层板边缘伸出 8 个细长圆润的爪，先往下弯 2mm 让开齿圈，
    再平伸到环底下，爪尖一个 R1.8 半球顶在 V 槽里。爪底面和上层板底面平齐 → 平放打印不用支撑。
    小齿轮下面的板面挖低 1mm（齿轮离板 2mm）。
 3. 小齿轮（pinion_v4）：轴孔改成双 D（实拍：圆轴两边各削一个平面，中间 M3 内螺纹）。
    齿轮靠顶部 M3 螺丝压在轴端定位，下面离板 2mm、离轴套 1mm，不会擦。侧隙 0.2 → 0.3。
    另附 bore_test（4 个不同松紧的双 D 孔），先打这个试插电机轴。
 4. 驾驶舱：磁铁位不再是 Ø6 小圆槽，改成 4 块 20×9 的平整贴片区（下半凹下 3.4，上半与分件面平齐）。
 5. 驾驶舱上半：显微镜 4 个竖直螺丝孔的上方全部让开（Ø6.6 让螺丝头 + Ø3.4 让螺丝杆），螺丝能装进去。
"""
import math, os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lekiwi_cad as C
import euglena_v2 as V2
import euglena_v3 as E3
from manifold3d import Manifold, CrossSection, JoinType, Mesh

box, cyl_z = C.box, C.cyl_z
union, _hull, pol, cone_z = V2.union, V2._hull, V2.pol, V2.cone_z
HERE = os.path.dirname(os.path.abspath(__file__))
STL_DIR = os.path.join(C.ROOT, "stl", "v4")
PARTS_DIR = os.path.join(C.ROOT, "blender", "parts_v4")

# ======================= 参数 =======================
# --- 波浪环 ---
_wt = json.load(open(os.path.join(HERE, "data", "wave_top_user.json")))
_TH = np.array(_wt["theta_deg"]); _ZT = np.array(_wt["z_top"])
WR_R_IN_TOP = _wt["r_in_top"]          # [用户] 顶面内边 76.0
WR_R_OUT = _wt["r_out"]                # [用户] 外径 95.15
WR_Z0 = 77.6                           # 环底面 = 上层板顶面（爪可以做到 4.4 厚）
WR_BAND_H = 6.5                        # [用户] 最下面一圈竖直外壁 6.5mm 高（爪从外面扣住这一圈）
WR_OUT_CURVE_Z1 = 88.0                 # 竖直外壁顶（85.6）→ 这里用 S 形曲面接到顶边 R95.15（波谷顶面 87.8）
WR_OUT_BOT = WR_R_OUT - 1.05 * (WR_OUT_CURVE_Z1 - WR_Z0 - WR_BAND_H) / 1.5   # S 形最陡 ≈46° → R93.47（内收 1.7）
WR_BED_CHAMFER = 1.2                   # 环底外边 45° 倒角（给爪的内圆角让位）
WR_TOP_FILLET = 1.0                    # 顶面内外边圆角
GEAR_Z1 = 85.6                         # 齿圈顶（= v2 WAVE_GEAR_Z1）
R_ROOT_VOID = V2.RING_PITCH_R + 1.25 * V2.GEAR_M + 0.3     # 69.675
INNER_FLARE_Z1 = 88.0                  # 内壁从齿根 S 形过渡到顶面内边
BACKLASH = 0.30
# --- V 槽 + 底托爪 ---
CLAW_N, CLAW_A0 = 8, 7.5                # 7.5° + 45°×k：离小齿轮（120°）22.5°，爪不进小齿轮下面的挖低区
CLAW_TOP = 77.0                        # 爪顶面（环底下留 0.6）→ 爪厚 4.4
BUMP_R, BUMP_AT = 2.5, 80.0            # 托点：半球顶在环底平面上（不是槽，没有楔紧）
HOOK_CLR = 0.6                         # 爪钩内侧离环外壁的径向余量（爪按这个已打印，不再改）
WR_B_GROW_D = 1.2                      # [用户实测] 打印后环在爪上晃约 2mm → v4b 环底竖直外壁直径 +1.2（+1.5 看着太挤；爪不动）
CLAW_RHO = 2.6                         # 爪/钩截面半径（径向、竖直）→ 钩厚 5.2
HOOK_TOP = 83.6                        # 钩顶（竖直外壁顶 84.1 以下）→ 钩扣住 6mm
HOOK_RIN = WR_OUT_BOT + HOOK_CLR
HOOK_R = HOOK_RIN + CLAW_RHO
CLAW_TIP_R = HOOK_R
# --- 小齿轮 / 电机轴（实拍：双 D 轴 + M3 内螺纹）---
SHAFT_D, SHAFT_AF = 5.0, 4.0           # [估计，按 JS30 规格 Ø5 + 照片里两边削平] TODO MEASURE
BORE_CLR_D, BORE_CLR_AF = 0.20, 0.20   # [用户试孔] bore_test 第 2 个孔（+0.2）刚好：稍挤、不晃
# --- 电机塔：电机线从靠近输出轴那一侧的电机外壳出来，沿外壳往下走 [用户实拍] ---
CAN_BORE_D = 31.0                      # 电机外壳那一段孔：Ø24 → Ø31，四周 3.5mm 都能走线
WIRE_POCKET = (10.5, 16.5, 9.0)        # 输出轴一侧：焊点/线的让位（径向从 10.5 到 16.5，切向 ±9；不超过齿轮箱孔 → 无悬空）
PIN_GAP = 1.0                          # 齿轮底面离板面（原 0.5）
DECK_POCKET = 1.0                      # 齿轮下面板面再挖低 1 → 实际间隙 2.0
PIN_Z0 = V2.DECK_TOP + PIN_GAP         # 78.6
PIN_TOP = V2.SHAFT_TOP + 2.5           # 84.6（不变：齿轮顶盖压在轴端）
HUB_Z0 = V2.DECK_Z0 + V2.JS_BUSH_H + 1.0
# --- 磁铁贴片区 ---
MAG_GAP = 3.4                          # 两片软磁贴 + 背胶的总厚（例：1.5 + 1.5 + 胶）
MAG_ANGLES = [45, 135, 225, 315]           # 斜 45°：避开前方摄像头、左右载玻片两端、3 个灯座凸台
LAND_W, LAND_DEPTH = 20.0, 9.0         # 贴片区：切向 20、径向 9（磁铁剪成 ~14×7 就有余量）
LAND_T = 3.4                           # 下半贴片台厚

# ======================= 波浪环 =======================
def z_top(theta_deg):
    return np.interp(np.mod(theta_deg, 360.0), np.append(_TH, 360.0), np.append(_ZT, _ZT[0]))

def wr_profile(r_band=None):
    """环截面（r, z），顶部先做到 z=103，再被顶面高度场切掉。r_band = 最下面竖直外壁半径"""
    WR_OUT_BOT = r_band if r_band is not None else globals()["WR_OUT_BOT"]
    pts = [(R_ROOT_VOID, WR_Z0), (WR_OUT_BOT - WR_BED_CHAMFER, WR_Z0), (WR_OUT_BOT, WR_Z0 + WR_BED_CHAMFER)]
    za = WR_Z0 + WR_BAND_H                 # 竖直一圈
    pts.append((WR_OUT_BOT, za))
    for k in range(1, 25):
        t = k / 24; z = za + t * (WR_OUT_CURVE_Z1 - za); sm = 3 * t * t - 2 * t ** 3
        pts.append((WR_OUT_BOT + (WR_R_OUT - WR_OUT_BOT) * sm, z))
    pts += [(WR_R_OUT, 103.0), (WR_R_IN_TOP, 103.0)]
    for k in range(24, -1, -1):
        t = k / 24; s = 3 * t * t - 2 * t ** 3
        pts.append((R_ROOT_VOID + (WR_R_IN_TOP - R_ROOT_VOID) * s, GEAR_Z1 + t * (INNER_FLARE_Z1 - GEAR_Z1)))
    return CrossSection([pts])

def top_heightfield(n_th=1440):
    """顶面以下的实体：r 60→100，顶面 = 用户波浪面（内外边各 R1 圆角）"""
    rf = WR_TOP_FILLET
    rs = [60.0, WR_R_IN_TOP - 0.5] + [WR_R_IN_TOP + rf * (1 - math.cos(math.pi / 2 * k / 6)) for k in range(7)] + \
         [WR_R_OUT - rf * (1 - math.cos(math.pi / 2 * k / 6)) for k in range(6, -1, -1)] + [WR_R_OUT + 0.5, 100.0]
    rs = sorted(set(round(r, 4) for r in rs))
    def drop(r):
        if r <= WR_R_IN_TOP: return rf
        if r < WR_R_IN_TOP + rf: d = WR_R_IN_TOP + rf - r; return rf - math.sqrt(max(rf * rf - d * d, 0))
        if r >= WR_R_OUT: return rf
        if r > WR_R_OUT - rf: d = r - (WR_R_OUT - rf); return rf - math.sqrt(max(rf * rf - d * d, 0))
        return 0.0
    th = np.linspace(0, 360, n_th, endpoint=False)
    zt = z_top(th)
    nr = len(rs)
    V = []
    for i, a in enumerate(th):
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
        for r in rs: V.append((r * c, r * s, zt[i] - drop(r)))
    for i, a in enumerate(th):
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
        for r in rs: V.append((r * c, r * s, 60.0))
    V = np.array(V, np.float32)
    T = lambda i, j: (i % n_th) * nr + j
    B = lambda i, j: n_th * nr + (i % n_th) * nr + j
    F = []
    for i in range(n_th):
        for j in range(nr - 1):
            F += [(T(i, j), T(i + 1, j), T(i + 1, j + 1)), (T(i, j), T(i + 1, j + 1), T(i, j + 1))]       # 顶
            F += [(B(i, j), B(i + 1, j + 1), B(i + 1, j)), (B(i, j), B(i, j + 1), B(i + 1, j + 1))]       # 底
        F += [(T(i, 0), B(i, 0), B(i + 1, 0)), (T(i, 0), B(i + 1, 0), T(i + 1, 0))]                       # 内侧
        j = nr - 1
        F += [(T(i, j), B(i + 1, j), B(i, j)), (T(i, j), T(i + 1, j), B(i + 1, j))]                       # 外侧
    m = Manifold(Mesh(vert_properties=V, tri_verts=np.array(F, np.uint32)))
    if m.volume() < 0 or m.is_empty():
        F = [(a, c, b) for (a, b, c) in F]
        m = Manifold(Mesh(vert_properties=V, tri_verts=np.array(F, np.uint32)))
    assert not m.is_empty(), m.status()
    return m

def ring_gear_teeth():
    """内齿圈 m1.5×90（世界坐标，相位和 v2 一样 → 和小齿轮对得上）"""
    s_space = math.pi * V2.GEAR_M / 2 + BACKLASH / 2
    rr = V2.RING_PITCH_R
    cutter = V2.involute_gear(V2.Z_RING, V2.GEAR_M, s_space, rr + 1.25 * V2.GEAR_M, rr - V2.GEAR_M - 0.8)
    band = Manifold.extrude(V2.ring_xy(rr - V2.GEAR_M, R_ROOT_VOID + 0.8, 360) - V2.xsec(cutter), GEAR_Z1 - WR_Z0)
    return band.translate([0, 0, WR_Z0])

def wave_ring_v4(r_band=None):
    body = Manifold.revolve(wr_profile(r_band), 360) ^ top_heightfield()
    body += ring_gear_teeth()
    return body

# ======================= 上层板 + 底托爪 =======================
def claw(a_deg):
    """一个爪：从板边伸出去，从环底下穿过，到外面圆滑地弯上去，从外侧扣住环最下面那圈竖直外壁。
    全部由同一种椭球截面（径向/竖直半径 CLAW_RHO）拉成，钩和外侧加强是一个整体凸包 → 没有棱角和接缝。
    底面 = 板底面 z=DECK_Z0（平放打印不用支撑）。"""
    z0 = V2.DECK_Z0
    rho = CLAW_RHO
    def top(r):
        if r <= 61.5: return V2.DECK_TOP
        if r >= 65.0: return CLAW_TOP
        t = (r - 61.5) / 3.5; return V2.DECK_TOP + (CLAW_TOP - V2.DECK_TOP) * (1 - math.cos(math.pi * t)) / 2
    def half_w(r):
        t = min(max((r - 60) / (HOOK_R - 60), 0), 1); return 6.0 - 1.5 * t
    e = lambda r, z, a, b, c: Manifold.sphere(1.0, 64).scale([a, b, c]).translate([r, 0, z])
    RB = 3.6                                                # 弯头中心线半径 → 内侧凹圆角 R1.0，外侧凸圆角 R6.2
    r_bend = HOOK_R - RB
    zc = CLAW_TOP - rho
    rs = [56.0, 58.0, 60.0, 61.5, 62.5, 63.5, 64.5, 65.0, 70.0, 76.0, 82.0, 88.0, r_bend]
    path = [(r, top(r) - rho, half_w(r)) for r in rs]
    hw = half_w(HOOK_R)
    for k in range(1, 17):                                  # 圆弧弯上去（细分 16 段，扫出来是光滑的弯管）
        t = math.pi / 2 * k / 16
        path.append((r_bend + RB * math.sin(t), zc + RB * (1 - math.cos(t)), hw))
    zt = HOOK_TOP - rho
    for z in np.linspace(zc + RB, zt, 4)[1:]:
        path.append((HOOK_R, float(z), hw - 0.3 * (z - zc - RB) / max(zt - zc - RB, 1e-6)))
    foot = lambda r, w: Manifold.extrude(CrossSection.circle(1.0, 64).scale([rho, w]), 0.01).translate([r, 0, z0])
    els = [_hull(e(r, z, rho, w, rho) + foot(r, w)) for (r, z, w) in path]     # 每个截面都带一块贴床的平脚：侧面竖直落到床面，不悬空
    m = union([_hull(els[i] + els[i + 1]) for i in range(len(els) - 1)])
    # 外侧加强：钩的竖直段 + 外侧床面上一个椭球 → 一个整体凸包，外面是一条圆滑斜坡；内侧面仍然竖直
    post_els = [el for (r, z, w), el in zip(path, els) if abs(r - HOOK_R) < 1e-6]
    m += _hull(union(post_els) + _hull(e(HOOK_R + 3.0, z0 + 0.6, rho, hw, rho) + foot(HOOK_R + 3.0, hw)))
    m += Manifold.sphere(BUMP_R, 48).translate([BUMP_AT, 0, WR_Z0 - BUMP_R])
    m = m.trim_by_plane([0, 0, 1], z0)
    return m.rotate([0, 0, a_deg])

def claw_angles():
    """7.5° + 45°×k；小齿轮（120°）两边的两个爪再各往外让 5°（92.5°、147.5°），爪根完全不进小齿轮下面的挖低区"""
    out = []
    for k in range(CLAW_N):
        a = CLAW_A0 + 360.0 / CLAW_N * k
        d = (a - V2.MOTOR_PHI + 180) % 360 - 180
        if abs(d) < 25: a += math.copysign(5.0, d)
        out.append(a)
    return out

def top_deck_v4(yaw, lugs):
    deck = V2.top_deck_v2(yaw, lugs)
    sx, sy = V2.SHAFT_xy()
    r_tip = V2.GEAR_M * V2.Z_PINION / 2 + V2.GEAR_M
    pocket = cyl_z(2 * (r_tip + 1.0), 5, sx, sy, V2.DECK_TOP - DECK_POCKET)   # 小齿轮下面挖低 1mm
    holes = cyl_z(2 * C.DECK_R - 0.4, V2.DECK_T + 0.02, z=V2.DECK_Z0 - 0.01) - deck   # 板上原有的孔/螺母槽/沉头
    claws = union([claw(a) for a in claw_angles()]) - holes
    assert (claws ^ pocket).volume() < 0.01, "爪碰到小齿轮挖低区"
    return deck - pocket + claws

# ======================= 小齿轮 + 电机参考 =======================
def double_d(d, af, n=64):
    return CrossSection.circle(d / 2, n) ^ CrossSection.square([af, d + 2], True)

def pinion_v4():
    s = math.pi * V2.GEAR_M / 2 - BACKLASH / 2
    rp = V2.GEAR_M * V2.Z_PINION / 2
    prof = V2.involute_gear(V2.Z_PINION, V2.GEAR_M, s, rp + V2.GEAR_M, rp - 1.25 * V2.GEAR_M)
    m = Manifold.extrude(V2.xsec(prof), PIN_TOP - PIN_Z0).translate([0, 0, PIN_Z0])
    m += cyl_z(V2.PIN_HUB_D, PIN_Z0 - HUB_Z0 + 0.01, z=HUB_Z0)
    bore = Manifold.extrude(double_d(SHAFT_D + BORE_CLR_D, SHAFT_AF + BORE_CLR_AF), V2.SHAFT_TOP + 0.2 - HUB_Z0 + 1).translate([0, 0, HUB_Z0 - 1])
    m -= bore
    m -= cyl_z(3.4, 20, z=V2.SHAFT_TOP - 1)                                   # M3 螺丝穿过顶盖，拧进轴里
    m -= cyl_z(5.0, 3, z=PIN_TOP - 0.6) - cyl_z(4.0, 3, z=PIN_TOP - 0.6)      # 顶面浅槽：这一面朝下打印
    x, y = V2.SHAFT_xy()
    return m.rotate([0, 0, V2.MOTOR_PHI]).translate([x, y, 0])

def motor_tower_v4():
    """电机塔：在 v2 基础上把电机外壳那一段挖大，输出轴一侧再挖一块放焊点和线，线沿外壳往下到杯底孔"""
    m = V2.motor_tower()
    z1 = V2.TOWER_Z1
    zc = z1 - V2.JS_LEN                                   # 电机尾部（杯底）
    zb = z1 - V2.JS_BOX_H                                 # 齿轮箱底面
    cut = cyl_z(CAN_BORE_D, zb - zc + 0.3, z=zc - 0.3)
    r0, r1, hw = WIRE_POCKET
    cut += box(r0, r1, -hw, hw, zc - 0.3, zb + 0.01)        # 输出轴一侧（+x）：焊点 + 两根线
    cut += box(6.0, 12.0, -4.0, 4.0, V2.CUP_Z0 - 4, zc)     # 线从这里斜穿杯底，接 Ø14 走线孔 → 管柱 → 侧面槽出去
    return m - V2.motor_local(cut)

def js30_motor_v4():
    """电机参考：输出轴改成双 D"""
    m = V2.js30_motor()
    x, y = V2.SHAFT_xy()
    z1 = V2.DECK_Z0 + V2.JS_BUSH_H
    old = cyl_z(V2.JS_SHAFT_D + 0.02, V2.JS_SHAFT_L + 0.1, x, y, z1)
    m -= old
    sh = Manifold.extrude(double_d(SHAFT_D, SHAFT_AF), V2.JS_SHAFT_L).rotate([0, 0, V2.MOTOR_PHI]).translate([x, y, z1])
    sh -= cyl_z(2.5, 8, x, y, V2.SHAFT_TOP - 8 + 0.01)
    zc = V2.DECK_Z0 - V2.JS_LEN
    wires = box(11.5, 15.5, -3, 3, zc + 0.5, zc + V2.JS_CAN_H - 1) + box(7.5, 11.6, -2, 2, zc - 3, zc + 1.5)   # 焊点 + 线（示意）
    return m + sh + V2.motor_local(wires)

def bore_test():
    """试孔片：4 个双 D 孔，间隙 0.1 / 0.2 / 0.3 / 0.4，孔旁边的小圆点数 = 第几个"""
    m = box(0, 52, 0, 14, 0, 4)
    m = Manifold.extrude(CrossSection.square([52, 14]).offset(2, JoinType.Round, circular_segments=24), 4).translate([2, 2, 0]) ^ box(-1, 60, -1, 20, 0, 4)
    for k, c in enumerate([0.1, 0.2, 0.3, 0.4]):
        x = 9 + 12 * k
        m -= Manifold.extrude(double_d(SHAFT_D + c, SHAFT_AF + c), 10).translate([x, 8, -1])
        for j in range(k + 1):
            m -= Manifold.sphere(0.8, 16).translate([x - (k * 1.2) + j * 2.4 - (k * 0.0), 15.2, 4.0])
    return m

# ======================= 驾驶舱：磁铁贴片区 + 显微镜螺丝孔 =======================
def lower_lands():
    """下半：4 块平整贴片台，顶面 = 分件面 - MAG_GAP，下面 45° 托到内壁"""
    osol = E3.outer_solid()
    out = []
    zt = E3.SEAM_Z - MAG_GAP
    r0 = E3.PAD_R1 - LAND_DEPTH
    for a in MAG_ANGLES:
        top = box(r0, float(E3.R_in(zt)) + 1.0, -LAND_W / 2, LAND_W / 2, zt - LAND_T, zt)
        zb = zt - LAND_T - LAND_DEPTH - 1.5
        bot = box(float(E3.R_in(zb)) - 0.1, float(E3.R_in(zb)) + 1.0, -LAND_W / 2, LAND_W / 2, zb, zt - LAND_T)
        out.append((_hull(top + bot).rotate([0, 0, a]) ^ osol))
    return union(out)

def upper_lands():
    """上半：4 块从分件面（打印床面）长起来的台，底面就是贴片面，顶面 45° 并进内壁"""
    osol = E3.outer_solid()
    out = []
    r0 = E3.PAD_R1 - LAND_DEPTH
    for a in MAG_ANGLES:
        blk = box(r0, E3.PAD_R1, -LAND_W / 2, LAND_W / 2, E3.SEAM_Z, E3.SEAM_Z + E3.PAD_H)
        zt = E3.SEAM_Z + E3.PAD_H + LAND_DEPTH + 1
        tip = box(float(E3.R_in(zt)) - 0.5, float(E3.R_in(zt)) + 1.0, -LAND_W / 2, LAND_W / 2, E3.SEAM_Z + E3.SPIG_H + 2.5, zt - 0.4)
        p = _hull(blk + tip).rotate([0, 0, a]) ^ osol
        p -= E3.ring_z(E3.PAD_R1, 90, E3.SEAM_Z - 1, E3.SEAM_Z + 30) ^ E3.cone_below(E3.SEAM_Z + E3.SPIG_H + E3.SPIG_CLR * 2 + E3.R_SKIN_IN, E3.SEAM_Z - 10)
        out.append(p)
    return union(out)

def mic_screw_holes():
    """显微镜平台的 4 个竖直螺丝孔（从参考模型 z=205 截面里找 Ø2.5 的圆）"""
    mic = E3.load_ref("microscope_camera_platform_arducam_b0196")
    out = []
    for p in mic.slice(205.0).to_polygons():
        p = np.array(p); c = p.mean(0); r = np.hypot(*(p - c).T).mean()
        if 0.9 < r < 1.6: out.append((float(c[0]), float(c[1])))
    return out

def mic_screw_clearance():
    """每个孔上方：Ø6.6 让螺丝头/螺母（z 206→226），再 Ø3.4 让螺丝杆（→240），顶端 45° 收尖（打印不用支撑）"""
    cs = []
    for (x, y) in mic_screw_holes():
        c = cyl_z(6.6, 20, x, y, 206) + cone_z(6.6, 0.4, 3.1, x, y, 226 - 0.01)
        c += cyl_z(3.4, 14, x, y, 226) + cone_z(3.4, 0.2, 1.6, x, y, 240 - 0.01)
        cs.append(c)
    return union(cs)

def cockpit_lower_v4(yaw):
    saved, saved_cb = E3.MAG_ANGLES, E3.cam_bosses
    E3.MAG_ANGLES = []                     # 不做 v3 的小凸台和 Ø6 磁铁孔
    E3.cam_bosses = cam_pins               # 摄像头：4 根定位柱代替螺丝托（2026-11-12）
    try:
        m, lugs = E3.cockpit_lower(yaw)
    finally:
        E3.MAG_ANGLES, E3.cam_bosses = saved, saved_cb
    return m + lower_lands(), lugs

def cockpit_upper_v4():
    saved = E3.MAG_ANGLES
    E3.MAG_ANGLES = []
    try:
        m = E3.cockpit_upper()
    finally:
        E3.MAG_ANGLES = saved
    m += upper_lands()
    m -= mic_screw_clearance()
    return m

# ======================= 板架卡扣版 board_bridge_v4（2026-11-12：用户没有 M2/M2.5 螺丝） =======================
# Waveshare Bus Servo Adapter (A) V1.1 官方尺寸图：板 42×33，孔距 37×28，孔 Ø2.5（离边 2.5）
#   https://docs.waveshare.com/Bus_Servo_Adapter_A （Dimensions 图）
# 元件位置按官方尺寸图量（板相对坐标：原点 = 正面看左下角，x 沿 42 边，y 沿 33 边；“下边”= DC/端子/USB 那条长边）
WS_PCB_T = 1.6
WS_PARTS_TOP = {          # 名称: (x0, x1, y0, y1, 高出板面)，y<0 = 伸出板边
    "dc_jack": (4.9, 14.1, -2.1, 13.2, 11.0),
    "terminal": (17.0, 25.1, -1.7, 4.9, 10.0),
    "usb_c": (27.8, 36.7, -1.7, 5.4, 3.3),
    "servo_1": (5.2, 15.9, 27.0, 32.0, 7.0),
    "servo_2": (17.1, 27.9, 27.0, 32.0, 7.0),
    "uart_hdr": (29.2, 37.1, 27.8, 32.2, 8.5),
    "jumpers": (33.0, 38.8, 15.5, 23.5, 8.0),
}
WS_PARTS_BOT = [(5.5, 13.5, 1.0, 12.5), (18.0, 24.0, 0.5, 3.5), (6.0, 27.0, 28.0, 31.0), (29.5, 37.0, 28.5, 31.5)]   # 板底焊脚（2mm）
SNAP_CLR = 0.3            # 板边到槽壁
SNAP_LIP = 0.7            # 卡扣压住板面的宽度
SNAP_T = 1.2              # 卡扣臂厚
SNAP_W = 8.0              # 卡扣臂宽
SNAP_SLOT = 0.6           # 卡扣臂两边的缝
SNAP_ROOT_Z = 98.5        # 卡扣臂根部（越低越软）
RIM_TOP = V2.WS_Z0 + WS_PCB_T + 0.1 + 1.2      # 槽口顶 = 板面 + 0.1 + 卡扣 1.2 → 114.4
CONN_EDGE_RIM = 1.6       # 接口那条长边：槽壁外缘只到板边外 1.6（USB-C 插头的外壳从 +1.7 开始）

def ws_rel_to_local(x, y):
    cx, cy = V2.ws_xy_local()
    return cx - V2.C.WS_L / 2 + x, cy - V2.C.WS_W / 2 + y

def ws_ref_v4(yaw):
    """按官方尺寸图摆的驱动板参考模型（DC 口朝 UNO 的 USB 那一端，接口长边朝 UNO 局部 -y）"""
    f, _ = V2.board_T(yaw)
    z = V2.WS_Z0
    def bx(x0, x1, y0, y1, z0, z1):
        a0, b0 = ws_rel_to_local(x0, y0); a1, b1 = ws_rel_to_local(x1, y1)
        return box(a0, a1, b0, b1, z0, z1)
    m = bx(0, 42, 0, 33, z, z + WS_PCB_T)
    for (hx, hy) in [(2.5, 2.5), (39.5, 2.5), (2.5, 30.5), (39.5, 30.5)]:
        a, b = ws_rel_to_local(hx, hy); m -= cyl_z(2.5, 5, a, b, z - 1)
    for (x0, x1, y0, y1, h) in WS_PARTS_TOP.values():
        m += bx(x0, x1, y0, y1, z + WS_PCB_T, z + WS_PCB_T + h)
    for (x0, x1, y0, y1) in WS_PARTS_BOT:
        m += bx(x0, x1, y0, y1, z - 2.0, z)
    return f(m)

def board_bridge_v4(yaw):
    """板架卡扣版：板子直接按进去，不用螺丝。
    - 板子落在一个 42.6×33.6 的浅槽里（四角 + 两条短边 + 舵机那条长边托住），槽深 = 板厚 + 卡扣
    - 两条短边中间各一个卡扣臂（长 ~16、厚 1.2，向外弯 1mm 让板子按下去，卡住板面 0.7）
    - DC/端子/USB 那条长边：只在板面以上开缺口，插头能直插
    - 仍是平台面朝下打印（槽口顶贴床），卡扣斜面 45°，不用支撑；底部 2 颗 M3 不变"""
    f, _ = V2.board_T(yaw)
    zt, zb, z0 = RIM_TOP, V2.CARRIER_TOP - V2.CARRIER_T, V2.DECK_TOP
    PX, PY = V2.PLATE_X, V2.PLATE_Y
    cx, cy = V2.ws_xy_local()
    L, W = V2.C.WS_L, V2.C.WS_W
    bx0, bx1, by0, by1 = cx - L / 2, cx + L / 2, cy - W / 2, cy + W / 2
    py0 = by0 - CONN_EDGE_RIM                      # 接口长边（-y）收窄
    parts = [box(PX[0], PX[1], py0, PY[1], zb, zt)]
    for (y0, y1) in V2.FAR_SEGS:
        parts.append(box(PX[1] - 6, V2.FAR_WALL_X1, y0, y1, zb, zt))
        parts.append(box(V2.FAR_WALL_X0, V2.FAR_WALL_X1, y0, y1, z0, zt))
        parts.append(_hull(box(V2.FAR_WALL_X0 - 0.01, V2.FAR_WALL_X0, y0, y1, zb - 9, zb) + box(V2.FAR_WALL_X0 - 9, V2.FAR_WALL_X0, y0, y1, zb - 0.01, zb)))
        parts.append(_hull(box(V2.FAR_WALL_X1 - 0.01, V2.FAR_WALL_X1, y0, y1, z0, z0 + 4 + V2.FAR_FOOT_X1 - V2.FAR_WALL_X1) + box(V2.FAR_WALL_X0, V2.FAR_FOOT_X1, y0, y1, z0, z0 + 4)))
    parts.append(box(V2.FAR_WALL_X0, V2.FAR_FOOT_X1, V2.FAR_SEGS[0][0], V2.FAR_SEGS[1][1], z0, z0 + 4))
    PXp, PYp, PS = V2.POST_X, V2.POST_Y, V2.POST_SCREW
    parts.append(box(PXp[0], PXp[1], PYp[0], PYp[1], z0, zt))
    parts.append(box(PXp[0], PX[0] + 6, PYp[0], PYp[1], zb, zt))
    parts.append(_hull(box(PXp[0], PXp[1], PS[1] - 4, PYp[1], z0, z0 + 4) +
                       box(PXp[0], PXp[1], PYp[0], PYp[0] + 0.01, z0, z0 + 4 + PYp[0] - (PS[1] - 4))))
    m = union(parts)
    for (x, y) in (V2.FAR_SCREW, V2.POST_SCREW):
        m -= cyl_z(C.M3_CLR, 40, x, y, z0 - 1)
        m -= cyl_z(V2.HEAD_D + 0.8, 40, x, y, z0 + 4)
    # 中间镂空（板底焊点/走线），四边各留 1mm 托边
    m -= box(bx0 + 1, bx1 - 1, by0 + 1, by1 - 1, zb - 1, zt + 1)
    # 浅槽：板子外形 + 0.3，从板底面（111.5）到顶
    m -= box(bx0 - SNAP_CLR, bx1 + SNAP_CLR, by0 - SNAP_CLR, by1 + SNAP_CLR, V2.WS_Z0, zt + 1)
    # 接口长边：中段托边去掉（DC 口/端子焊脚），只留四角托住
    a0, _ = ws_rel_to_local(4.1, 0); a1, _ = ws_rel_to_local(37.5, 0)
    m -= box(a0, a1, by0 - 0.01, by0 + 1.01, zb - 1, V2.WS_Z0 + 0.01)
    # 接口长边：板面以上开缺口（DC 口 / 端子 / USB-C 伸出板边），中间留两根细柱帮打印架桥
    for (u0, u1) in [(4.1, 15.0), (16.1, 25.9), (27.0, 37.5)]:
        a0, _ = ws_rel_to_local(u0, 0); a1, _ = ws_rel_to_local(u1, 0)
        m -= box(a0, a1, py0 - 1, by0 + 0.5, V2.WS_Z0 + WS_PCB_T, zt + 1)
    # 四角托：角上 4.5×4.5 范围托边加宽到 2.5（压在安装孔焊盘上）
    for sx in (-1, 1):
        for sy in (-1, 1):
            xa = bx0 if sx < 0 else bx1 - 4.5; ya = by0 if sy < 0 else by1 - 4.5
            m += box(xa, xa + 4.5, ya, ya + 4.5, zb, V2.WS_Z0) - cyl_z(2.6, 20, cx + sx * 18.5, cy + sy * 14.0, zb - 1)
    # 卡扣臂：两条短边中间
    for sx in (-1, 1):
        xe = bx1 if sx > 0 else bx0                                     # 板边
        xi = xe + sx * SNAP_CLR; xo = xi + sx * SNAP_T                 # 臂内/外表面
        lo, hi = min(xi, xo), max(xi, xo)
        cut_lo = min(xe - sx * 1.2, xo + sx * 1.0); cut_hi = max(xe - sx * 1.2, xo + sx * 1.0)
        m -= box(cut_lo, cut_hi, cy - SNAP_W / 2 - SNAP_SLOT, cy + SNAP_W / 2 + SNAP_SLOT, zb - 1, zt + 1)
        arm = box(lo, hi, cy - SNAP_W / 2, cy + SNAP_W / 2, SNAP_ROOT_Z, zt)
        # 卡扣钩：下面平（压板面），上面 45° 导入斜面
        zl = V2.WS_Z0 + WS_PCB_T + 0.1
        tip = xe - sx * SNAP_LIP
        lip = _hull(box(min(xi, tip), max(xi, tip), cy - SNAP_W / 2, cy + SNAP_W / 2, zl, zl + 0.2) +
                    box(min(xi, xi - sx * 0.01), max(xi, xi - sx * 0.01), cy - SNAP_W / 2, cy + SNAP_W / 2, zl, zt))
        lip = lip ^ box(-1e3, 1e3, -1e3, 1e3, zl, zt)
        bar = box(lo, hi, cy - SNAP_W / 2 - SNAP_SLOT - 2.0, cy + SNAP_W / 2 + SNAP_SLOT + 2.0, SNAP_ROOT_Z, SNAP_ROOT_Z + 1.5)
        stubs = [box(lo, hi, y0, y1, SNAP_ROOT_Z, zb + 0.5)                      # 两边小柱：卡扣臂根部 → 平台底面
                 for (y0, y1) in [(cy - SNAP_W / 2 - SNAP_SLOT - 2.0, cy - SNAP_W / 2 - SNAP_SLOT), (cy + SNAP_W / 2 + SNAP_SLOT, cy + SNAP_W / 2 + SNAP_SLOT + 2.0)]]
        m += arm + lip + bar + union(stubs)
    return (f(m) ^ cyl_z(2 * (V2.CROWN_R0 - 1.2), 400, z=0)) - E3.clip_sweeps()   # 顺便把擦到卡扣转动范围的 0.12mm³ 小角去掉

def cam_pin_zone():
    """定位柱穿过板子 + 伸到板子背后的那一段（检查时：粗略的相机参考模型背面是一整块“元件层”，柱子穿过它是允许的）"""
    z = []
    for s in (-1, 1):
        for t in (-1, 1):
            z.append(E3.cam_cyl_u(3.2, E3.CAM_PCB_FRONT - E3.CAM_PCB_T - CAM_PIN_OUT - 1, E3.CAM_PCB_FRONT + 0.01, s * E3.CAM_HOLE_PITCH / 2, t * E3.CAM_HOLE_PITCH / 2))
    return union(z)

def snap_strain():
    """卡扣臂按进去时要往外弯的量和最大应变（悬臂梁 ε = 1.5·t·δ / L²，PLA 一般 < 2% 可以反复按）"""
    return SNAP_CLR + SNAP_LIP, 1.5 * SNAP_T * (SNAP_CLR + SNAP_LIP) / (RIM_TOP - SNAP_ROOT_Z - 1.5) ** 2

# ======================= 摄像头：4 根定位柱（2026-11-12：没有合适的螺丝） =======================
CAM_PIN_D = 2.4            # 穿过 B0196 的 Ø2.8 孔（内圈 28×28）
CAM_PIN_OUT = 4.0          # 穿出板子背面多少（够贴胶带）
CAM_SHOULDER_D = 5.0       # 台阶（板子正面靠在这上面）

def _teardrop(r, clip=None, n=48):
    """泪滴截面（尖朝 2D +x = 相机 -w = 朝下），水平打印不用支撑；clip：尖端削平到 r 处"""
    c = CrossSection.circle(r, n)
    t = CrossSection.batch_hull([c, CrossSection.square([0.01, 0.01], True).translate([r * math.sqrt(2), 0])])
    if clip is not None:
        t = t ^ CrossSection.square([2 * clip, 4 * r], True)
    return t

def cam_pins(osol):
    out = []
    u_front = E3.CAM_PCB_FRONT
    for s in (-1, 1):
        for t in (-1, 1):
            v, w = s * E3.CAM_HOLE_PITCH / 2, t * E3.CAM_HOLE_PITCH / 2
            sh = Manifold.extrude(_teardrop(CAM_SHOULDER_D / 2), 16).rotate([0, 90, 0]).translate([u_front, v, w])
            pin_len = E3.CAM_PCB_T + CAM_PIN_OUT + 0.5
            pin = Manifold.extrude(_teardrop(CAM_PIN_D / 2, clip=CAM_PIN_D / 2 + 0.05), pin_len).rotate([0, 90, 0]).translate([u_front - pin_len + 0.5, v, w])
            out.append((E3.cam_place(sh) ^ osol) + E3.cam_place(pin))
    return union(out)

# ======================= 总装 + 检查 =======================
def build():
    yaw, lugs, parts, refs = V2.build()
    parts.pop("crown_ring"); parts.pop("top_deck_v2"); parts.pop("pinion_m1.5_z24"); parts.pop("motor_tower")
    parts.pop("board_bridge")
    parts["board_bridge_v4"] = board_bridge_v4(yaw)
    refs["board_Waveshare_BusServoAdapterA"] = ws_ref_v4(yaw)
    parts["motor_tower_v4"] = motor_tower_v4()
    parts["top_deck_v4"] = top_deck_v4(yaw, lugs)
    parts["pinion_v4"] = pinion_v4()
    parts["wave_ring_v4"] = wave_ring_v4()
    parts["wave_ring_v4b"] = wave_ring_v4(WR_OUT_BOT + WR_B_GROW_D / 2)      # 新环：底部竖直外壁 Ø+1.5，其余完全一样
    low, lugs4 = cockpit_lower_v4(yaw); assert lugs4 == lugs
    parts["cockpit_lower_crown_v4"] = low
    parts["cockpit_upper_v4"] = cockpit_upper_v4()
    parts["lamp_holder"] = E3.lamp_holder()
    for i, c in enumerate(E3.stage_clips_world()): parts[f"stage_clip_{i + 1}"] = c
    refs["motor_JS30"] = js30_motor_v4()
    refs["camera_B0196"] = E3.cam_ref()
    refs["led_5mm"] = E3.led_ref()
    refs["slide"] = E3.slide_ref()
    refs["microscope_platform"] = E3.load_ref("microscope_camera_platform_arducam_b0196")
    refs["microscope_spacer"] = E3.load_ref("microscope_lens_spacer_arducam_b0196")
    refs["microscope_board"] = E3.microscope_board_ref()
    refs["mic_screws"] = union([cyl_z(2.4, 30, x, y, 196) + cyl_z(4.6, 2.2, x, y, 226 - 2.4) for (x, y) in mic_screw_holes()])  # 示意：M2.5 螺丝穿出平台
    return yaw, lugs, parts, refs

def gear_mesh_check(pin, wave):
    sx, sy = V2.SHAFT_xy(); worst = 0
    for i in range(8):
        dp = 360 / V2.Z_PINION * i / 8; dr = dp * V2.Z_PINION / V2.Z_RING
        p = pin.translate([-sx, -sy, 0]).rotate([0, 0, dp]).translate([sx, sy, 0])
        worst = max(worst, (p ^ wave.rotate([0, 0, dr])).volume())
    return worst

def check4(yaw, lugs, parts, refs):
    hits = []
    allp = dict(parts); allp.update(refs)
    old = C.assembly_parts()
    for k, v in old.items():
        if k.startswith(("mount", "servo", "hub", "wheel")): allp["chassis_" + k] = v
    allp["leg_1"] = C.place(C.leg().translate([C.LEG_R, 0, C.PLATE_Z1]), C.LEG_PHI[0])
    allp["leg_3"] = C.place(C.leg().translate([C.LEG_R, 0, C.PLATE_Z1]), C.LEG_PHI[2])
    allow = {frozenset(("pinion_v4", "motor_JS30")), frozenset(("motor_tower_v4", "motor_JS30")),
             frozenset(("microscope_platform", "microscope_board")), frozenset(("microscope_spacer", "microscope_board")),
             frozenset(("microscope_platform", "microscope_spacer")), frozenset(("wave_ring_v4", "pinion_v4")),
             frozenset(("mic_screws", "microscope_platform")), frozenset(("mic_screws", "microscope_spacer")),
             frozenset(("mic_screws", "microscope_board"))}
    ring_b = allp.pop("wave_ring_v4b", None)
    names = list(allp)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            if a.startswith("chassis_") and b.startswith("chassis_"): continue
            if frozenset((a, b)) in allow: continue
            if frozenset((a, b)) == frozenset(("cockpit_lower_crown_v4", "camera_B0196")):
                v = ((allp[a] - cam_pin_zone()) ^ allp[b]).volume()
            else:
                v = (allp[a] ^ allp[b]).volume()
            if v > 0.05: hits.append((a, b, round(v, 2)))
    # 小齿轮套在轴上：只允许“轴在孔里”，孔外不许碰
    v = (allp["pinion_v4"] ^ allp["motor_JS30"]).volume()
    if v > 0.05: hits.append(("pinion_v4", "motor_JS30 (轴孔)", round(v, 2)))
    v = (allp["motor_tower_v4"] ^ allp["motor_JS30"]).volume()
    if v > 0.05: hits.append(("motor_tower_v4", "motor_JS30（含线）", round(v, 2)))
    ks = V2.keepouts(yaw, lugs)
    ks.pop("ws_plugs_above_ring", None); ks.pop("pinion_sweep", None)
    sx, sy = V2.SHAFT_xy()
    ks["pinion_sweep_v4"] = cyl_z(V2.GEAR_M * V2.Z_PINION + 2 * V2.GEAR_M + 1.0, PIN_TOP + 2.6 - (PIN_Z0 - 0.5), sx, sy, PIN_Z0 - 0.5)
    ks["clip_sweep"] = E3.clip_sweeps()
    ks["camera_fov"] = E3.cam_fov()
    ks["camera_cable"] = E3.cam_cable_keepout() - cam_pin_zone()
    # 定位柱：不许碰 PCB（孔 Ø2.8）和背面插座/插头
    h = E3.CAM_BOARD / 2; v0, v1, w0, w1 = E3.CAM_CONN
    pcb = E3.cam_box(E3.CAM_PCB_FRONT - E3.CAM_PCB_T, E3.CAM_PCB_FRONT, -h, h, -h, h)
    for s in (-1, 1):
        for t in (-1, 1):
            pcb -= E3.cam_cyl_u(2.8, -5, 5, s * E3.CAM_HOLE_PITCH / 2, t * E3.CAM_HOLE_PITCH / 2)
    plug = E3.cam_box(E3.CAM_PCB_FRONT - E3.CAM_PCB_T - 14, E3.CAM_PCB_FRONT - E3.CAM_PCB_T, v0 - 1.5, v1 + 1.5, -h - 3, w1 + 1.5)
    for kn, k in (("camera_pcb", pcb), ("camera_plug", plug)):
        v = (parts["cockpit_lower_crown_v4"] ^ k).volume()
        if v > 0.05: hits.append(("cockpit_lower_crown_v4(定位柱)", kn, round(v, 2)))
    # 板架卡扣：驱动板往上抬 0.5 一定被卡扣挡住；板子往左右/前后平移 0.2 不碰（不会夹死）
    wsb = refs["board_Waveshare_BusServoAdapterA"]; br = parts["board_bridge_v4"]
    if (wsb.translate([0, 0, 0.5]) ^ br).volume() < 0.05: hits.append(("板架卡扣", "挡不住板子"))
    for dx, dy in ((0.2, 0), (-0.2, 0), (0, 0.2), (0, -0.2)):
        if (wsb.translate([dx, dy, 0]) ^ br).volume() > 0.05: hits.append(("板架槽", "太紧", dx, dy))
    d, eps = snap_strain()
    print(f"  板架卡扣：按进去要往外弯 {d:.1f}mm，最大应变 {eps * 100:.1f}%")
    for kn, k in ks.items():
        for a in names:
            if kn == "pinion_sweep_v4" and a in ("pinion_v4", "motor_JS30", "wave_ring_v4"): continue
            if kn.startswith("camera") and a == "camera_B0196": continue
            v = (allp[a] ^ k).volume()
            if v > 0.05: hits.append((a, "keepout:" + kn, round(v, 2)))
    # 波浪环转一圈（波形周期 60°）：除了和小齿轮啮合，不碰任何东西
    others = union([allp[n] for n in names if n not in ("wave_ring_v4", "pinion_v4")])
    worst = max((parts["wave_ring_v4"].rotate([0, 0, d]) ^ others).volume() for d in range(0, 60, 6))
    if worst > 0.05: hits.append(("wave_ring_v4(转动)", "其他零件", round(worst, 2)))
    # 环往任意方向平移 HOOK_CLR-0.1 都不碰爪钩（有余量）；平移 HOOK_CLR+0.3 一定被钩挡住（不会滑脱）
    for ang in range(0, 360, 15):
        dx, dy = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        w = parts["wave_ring_v4"].translate([dx * (HOOK_CLR - 0.1), dy * (HOOK_CLR - 0.1), 0.02])
        if (w ^ parts["top_deck_v4"]).volume() > 0.05: hits.append(("爪钩余量不足", ang)); break
        w = parts["wave_ring_v4"].translate([dx * (HOOK_CLR + 0.3), dy * (HOOK_CLR + 0.3), 0.02])
        if (w ^ parts["top_deck_v4"]).volume() < 0.05: hits.append(("爪钩挡不住", ang)); break
    if ring_b is not None:
        others_b = union([allp[n] for n in names if n not in ("wave_ring_v4", "pinion_v4", "top_deck_v4")])
        wb = max((ring_b.rotate([0, 0, d]) ^ others_b).volume() for d in range(0, 60, 6))
        if wb > 0.05: hits.append(("wave_ring_v4b(转动)", "其他零件（不含爪）", round(wb, 2)))
        print(f"  v4b 环：竖直外壁 R{WR_OUT_BOT + WR_B_GROW_D / 2:.2f}，爪钩内侧 R{HOOK_RIN:.2f} → 图纸径向余量 {HOOK_RIN - WR_OUT_BOT - WR_B_GROW_D / 2:+.2f}"
              f"（实测打印后径向约 1.0 → 实际约 {1.0 - WR_B_GROW_D / 2:.2f}，总晃动约 {2 - WR_B_GROW_D:.1f}mm）；和爪的图纸重叠 {(ring_b ^ allp['top_deck_v4']).volume():.1f}mm³")
        gb = gear_mesh_check(parts["pinion_v4"], ring_b)
        if gb > 0.05: hits.append(("pinion_v4", "wave_ring_v4b 啮合", round(gb, 3)))
    gm = gear_mesh_check(parts["pinion_v4"], parts["wave_ring_v4"])
    if gm > 0.05: hits.append(("pinion_v4", "wave_ring_v4 啮合", round(gm, 3)))
    # 上半拿起来
    moving = union([parts["cockpit_upper_v4"], refs["microscope_platform"], refs["microscope_spacer"], refs["microscope_board"], refs["mic_screws"]])
    staying = union([parts["cockpit_lower_crown_v4"], parts["lamp_holder"], refs["slide"], refs["led_5mm"], refs["camera_B0196"]] +
                    [parts[k] for k in parts if k.startswith("stage_clip")])
    worst = 0
    for d in list(np.arange(0.5, 10, 0.5)) + list(np.arange(10, 72, 2)):
        worst = max(worst, (moving.translate([0, 0, d]) ^ staying).volume())
    if worst > 0.05: hits.append(("cockpit_upper_v4(抬起)", "下半/灯座/玻片", round(worst, 2)))
    return hits

def export4(yaw, lugs, parts, refs):
    import trimesh
    os.makedirs(STL_DIR, exist_ok=True); os.makedirs(PARTS_DIR, exist_ok=True)
    def clean(m):
        ps = [q for q in m.decompose() if q.volume() > 1.0]
        return union(ps)
    def tm(m):
        mesh = m.to_mesh()
        return trimesh.Trimesh(vertices=np.array(mesh.vert_properties)[:, :3], faces=np.array(mesh.tri_verts), process=False)
    sx, sy = V2.SHAFT_xy()
    orient = {
        "top_deck_v4": lambda m: m,
        "board_bridge_v4": lambda m: m.rotate([180, 0, 0]),                     # 槽口顶面贴床（卡扣斜面 45°）
        "motor_tower_v4": lambda m: m.translate([-V2.M_xy()[0], -V2.M_xy()[1], 0]),        # 底脚贴床
        "pinion_v4": lambda m: m.translate([-sx, -sy, 0]).rotate([180, 0, 0]),    # 顶面贴床
        "wave_ring_v4": lambda m: m,                                              # 环底面贴床
        "wave_ring_v4b": lambda m: m,
        "cockpit_lower_crown_v4": lambda m: m,
        "cockpit_upper_v4": lambda m: m,
        "lamp_holder": lambda m: m,
        "stage_clip_1": lambda m: E3.stage_clip_local(),
        "bore_test": lambda m: m,
    }
    parts = dict(parts); parts["bore_test"] = bore_test()
    rep = []
    for n, m in parts.items():
        m = clean(m)
        if n != "bore_test": tm(m).export(os.path.join(PARTS_DIR, n + ".stl"))
        if n in orient:
            pm = orient[n](m)
            bb = pm.bounding_box(); pm = pm.translate([-(bb[0] + bb[3]) / 2, -(bb[1] + bb[4]) / 2, -bb[2]])
            t = tm(pm)
            fn = "stage_clip_x2" if n == "stage_clip_1" else n
            t.export(os.path.join(STL_DIR, fn + ".stl"))
            rep.append((fn, [round(float(e), 1) for e in t.extents], round(m.volume() / 1000, 1), "cm³", "bodies", len(m.decompose()), "watertight", t.is_watertight))
    for n, m in refs.items():
        tm(m).export(os.path.join(PARTS_DIR, n + ".stl"))
    man = {"yaw": yaw, "lugs": lugs, "printed": [n for n in parts if n != "bore_test"], "refs": list(refs),
           "dims": {"wave_ring": {"z0": WR_Z0, "r_out": WR_R_OUT, "r_out_bottom": WR_OUT_BOT, "r_in_top": WR_R_IN_TOP,
                                  "band_h": WR_BAND_H, "teeth": "m1.5 x 90 internal"},
                    "claws": {"n": CLAW_N, "angles": claw_angles(), "tip_r": CLAW_TIP_R},
                    "shaft": {"d": SHAFT_D, "af": SHAFT_AF, "bore_clearance": [BORE_CLR_D, BORE_CLR_AF]},
                    "magnet_gap": MAG_GAP, "mic_screw_holes": mic_screw_holes()}}
    json.dump(man, open(os.path.join(PARTS_DIR, "manifest.json"), "w"), indent=2, ensure_ascii=False)
    return rep

if __name__ == "__main__":
    import time
    t0 = time.time()
    yaw, lugs, parts, refs = build()
    print("build", round(time.time() - t0, 1), "s;  显微镜螺丝孔", [tuple(round(v, 1) for v in p) for p in mic_screw_holes()])
    print(f"爪钩内侧 R≈{HOOK_RIN:.2f}，环底竖直外壁 R{WR_OUT_BOT:.2f}（z {WR_Z0}–{WR_Z0 + WR_BAND_H}），钩顶 z{HOOK_TOP}")
    hits = check4(yaw, lugs, parts, refs)
    print("==== 检查 ====")
    for h in hits: print("  干涉:", h)
    if not hits: print("  零干涉")
    print("check", round(time.time() - t0, 1), "s")
    if "--no-export" not in sys.argv:
        for r in export4(yaw, lugs, parts, refs): print("  ", r)
