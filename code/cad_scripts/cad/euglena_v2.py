"""
眼虫小机器人 v2 —— 上层结构改版（在 lekiwi_cad.py 底盘基础上）
运行：<venv>/bin/python cad/euglena_v2.py  → stl/v2/*.stl、blender/parts_v2/*.stl + manifest.json，并做碰撞检查

改了什么（对应用户 5 个需求）：
 1. 电机 NFP-JS30 + 小齿轮(m1.5, 24 齿) → 波浪环内齿(m1.5, 90 齿)，传动比 3.75:1
 2. 中心圆环轴：环中线半径放大到目标 50.38，截面（管 Ø4.26、分隔片 Ø6.5×1.23）保持原尺寸，24 片分隔片角度不变
 3. 圆环轴支撑：整圈 3.2mm 筒壁 + 底法兰（6 颗 M3 螺丝 + 上层板背面埋螺母），只在齿轮和 USB 处开拱窗
 4. 电路板叠放：UNO 用 3 个锥形支柱固定；Waveshare 放在“板架”（独立打印件）上，居中压在 UNO 正上方
 5. 电机塔：取代 leg_2，下半是粗管柱、上半是电机杯，顶部 3 颗螺丝连上层板、底部 3 颗螺丝连底板

坐标：x 前、y 左、z 上（mm），和 lekiwi_cad.py 一致。
标注：[规格]=厂家图纸；[用户]=来自用户 Blender 文件；[估计]=需要实测
"""
import math, os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lekiwi_cad as C
from manifold3d import Manifold, CrossSection

box, cyl_z, place = C.box, C.cyl_z, C.place
STL_DIR = os.path.join(C.ROOT, "stl", "v2")
PARTS_DIR = os.path.join(C.ROOT, "blender", "parts_v2")

def _hull(m): return m.hull()
def pol(r, deg): return (r * math.cos(math.radians(deg)), r * math.sin(math.radians(deg)))
def cyl_at(d, z0, z1, r, deg): x, y = pol(r, deg); return cyl_z(d, z1 - z0, x, y, z0)
def union(ms):
    ms = [m for m in ms if m is not None]
    return Manifold.batch_boolean(ms, manifold3d.OpType.Add) if len(ms) > 1 else ms[0]
import manifold3d
def cone_z(d0, d1, h, x=0, y=0, z=0, n=64):
    return Manifold.cylinder(h, d0 / 2, d1 / 2, n).translate([x, y, z])

# ======================= 参数 =======================
# --- 上层板 v2 ---
DECK_T = 5.0                     # 3 → 5：要埋 M3 螺母，同时更硬（以后还要伸出去放波浪环）
DECK_Z0 = C.DECK_Z0              # 72.6，和支柱/电机塔对齐（用户文件里板子被下移了 2.7mm，支柱没动，这里恢复对齐）
DECK_TOP = DECK_Z0 + DECK_T      # 77.6
NUT_AF, NUT_H = 5.7, 2.6         # M3 螺母六角孔（对边 5.5 + 间隙）
HEAD_D, HEAD_H = 6.0, 2.6        # M3 盘头（留空间用）

# --- 电机 NFP-JS30 [规格: nfpshop JS30 外形图] ---
JS_BOX_D, JS_BOX_H = 32.5, 11.9  # 白色齿轮箱
JS_BOSS_D, JS_BOSS_H = 26.5, 2.5 # 齿轮箱和电机之间的台阶
JS_CAN_D, JS_CAN_H = 24.0, 10.3  # 银色电机
JS_EAR_SPAN, JS_EAR_W, JS_EAR_HOLE = 38.0, 8.2, 3.0   # 耳朵孔距 38，总宽 46.5
JS_EAR_T = 2.5                   # 耳朵厚度 [估计] TODO MEASURE
JS_SHAFT_D, JS_SHAFT_FLAT = 5.0, 4.0     # D 轴 Ø5，削平后 4
JS_SHAFT_L, JS_BUSH_D, JS_BUSH_H = 7.5, 7.8, 2.0
JS_SHAFT_OFF = 8.2               # 输出轴偏离齿轮箱中心 [图纸量取]
JS_FACE_SCREWS = [(-14.5, 0.0), (12.9, 6.5), (12.9, -6.5)]  # 齿轮箱面 3 颗小螺丝（径向, 切向）
JS_LEN = JS_BOX_H + JS_BOSS_H + JS_CAN_H                    # 24.7

# --- 齿轮 ---
GEAR_M = 1.5
Z_PINION, Z_RING = 24, 90
PA = math.radians(20)
BACKLASH = 0.20                  # 总侧隙，两边各分一半
MOTOR_PHI = 120.0                # 电机方向（= 原 leg_2 方向，两只舵机正中间）
GEAR_A = GEAR_M * (Z_RING - Z_PINION) / 2       # 49.5 中心距 = 电机轴到中心
MOTOR_R = GEAR_A - JS_SHAFT_OFF                 # 41.3 齿轮箱中心半径
RING_PITCH_R = GEAR_M * Z_RING / 2              # 67.5
PIN_Z0 = DECK_TOP + 0.5                         # 小齿轮齿底面 78.1
PIN_FACE = 6.5                                  # 齿宽
PIN_HUB_D = 11.0
SHAFT_TOP = DECK_Z0 + JS_BUSH_H + JS_SHAFT_L    # 82.1

# --- 波浪环（用户模型）---
WAVE_IN_R = 67.12                               # [用户] 内壁半径
WAVE_GEAR_Z0, WAVE_GEAR_Z1 = PIN_Z0 - 1.0, PIN_Z0 + PIN_FACE + 1.0

# --- 中心圆环轴 [用户：原中心圆环轴 → 目标大小] ---
RING_R = 39.901 * 1.2625753      # 50.38 环中线半径（目标大小）
RING_Z = 109.49                  # [用户] 目标高度
TUBE_D = 4.26                    # 原管径（不放大）
SEP_D, SEP_T = 6.5, 1.233        # 原分隔片（不放大）
SEP_ANGLES_LOCAL = [-175.676, -155.262, -145.677, -125.265, -115.680, -95.268, -85.684, -65.273, -55.688,
                    -35.276, -25.691, -5.278, 4.308, 24.722, 34.309, 54.724, 64.312, 84.728, 94.316, 114.732,
                    124.320, 144.736, 154.323, 174.738]
RING_ROT = -14.0608              # [用户] 目标物体的 z 旋转
SEP_ANGLES = [a + RING_ROT for a in SEP_ANGLES_LOCAL]
# 旋转件卡扣槽：每对靠得近的分隔片（间隔 9.6°）中间，筒壁上开一个向下的半椭圆 U 形槽，让卡在圆环上的零件能绕环转
NOTCH_W = 6.0                    # 槽宽（分隔片净间距约 7.2，略小一点）
NOTCH_DEPTH = 9.0                # 从圆环中心往下 9mm：宽 5mm、半径 4.5mm 的卡扣转一圈也碰不到槽边
def notch_angles():
    a = sorted(SEP_ANGLES)
    out = []
    for i in range(len(a)):
        b = a[(i + 1) % len(a)] + (360 if i == len(a) - 1 else 0)
        if b - a[i] < 15: out.append((a[i] + b) / 2)
    return out

# --- 圆环轴支撑筒（crown）---
CROWN_T = 3.2
CROWN_R0, CROWN_R1 = RING_R - CROWN_T / 2, RING_R + CROWN_T / 2   # 48.78 / 51.98
FLANGE_H = 4.0
FLANGE_R1 = 55.0                 # 连续裙边外径
LUG_R1, LUG_SCREW_R, LUG_W = 60.0, 56.8, 11.0
N_LUGS = 6
SHELL_R, SHELL_PHI = C.DECK_R - 4.5, [45, 135, 225, 315]   # 原外壳孔，保留

# --- 电路板叠放 ---
PED_H = 8.0                      # UNO 支柱高（板下留 8mm 给焊脚和舵机线）
PED_D0, PED_D1 = 12.0, 7.0       # 锥形支柱：底 Ø12 → 顶 Ø7
UNO_Z0 = DECK_TOP + PED_H        # 85.6
UNO_USED_HOLES = [0, 2, 3]       # (15.24,50.8) 那个孔紧贴排母焊脚，放不下支柱 → 不用
CARRIER_TOP = 111.5              # 板架顶面 = Waveshare 板底：保证板上的插头高过圆环（环顶 112.7）
CARRIER_T = 6.5                  # 平台做成 6.5mm 厚的“框”，中间镂空给板底焊点，四角垫块托住板子（倒过来打印无悬空）
WS_Z0 = CARRIER_TOP
BOARD_YAW = None                 # 由 choose_yaw() 自动求（在用户的 29.85° 附近找不撞的角度）
USER_YAW = 29.85

# --- 电机塔（取代 leg_2）---
TOWER_CUP_R = 19.0               # 电机杯外半径
TOWER_COL_R = 14.0               # 下面管柱外半径
TOWER_COL_IN_R = 10.0
TOWER_FOOT_H = 8.0
TOWER_Z0, TOWER_Z1 = C.PLATE_Z1, DECK_Z0        # 14.4 → 72.6
CUP_Z0 = DECK_Z0 - JS_LEN - 3.0                 # 电机杯底（托住电机尾部）
LUG_IN_R = 21.0                  # 电机杯内侧的螺丝耳（离电机中心）

# ======================= 几何工具 =======================
def M_xy():  return pol(MOTOR_R, MOTOR_PHI)
def SHAFT_xy(): return pol(GEAR_A, MOTOR_PHI)
def motor_local(m):
    """电机局部坐标（原点=齿轮箱中心，x=径向朝外=输出轴方向，y=切向=耳朵方向）→ 世界"""
    x, y = M_xy()
    return m.rotate([0, 0, MOTOR_PHI]).translate([x, y, 0])

def involute_gear(z, m, s, ra, rf, n_inv=10):
    """外齿轮轮廓（多边形点，CCW）。s = 分度圆齿厚。"""
    rp = m * z / 2; rb = rp * math.cos(PA)
    inv = lambda a: math.tan(a) - a
    psi_p = s / (2 * rp)
    def psi(r):
        r = max(r, rb); a = math.acos(min(1, rb / r)); return psi_p + inv(PA) - inv(a)
    r_start = max(rb, rf)
    pts = []
    for k in range(z):
        th = 2 * math.pi * k / z
        flank = [r_start + (ra - r_start) * (i / n_inv) for i in range(n_inv + 1)]
        right = [(r, th - psi(r)) for r in flank]
        if rf < r_start: right = [(rf, th - psi(rb))] + right
        tip_a0, tip_a1 = th - psi(ra), th + psi(ra)
        tip = [(ra, tip_a0 + (tip_a1 - tip_a0) * i / 3) for i in range(1, 3)]
        left = [(r, th + psi(r)) for r in reversed(flank)]
        if rf < r_start: left = left + [(rf, th + psi(rb))]
        pts += right + tip + left
        a0 = th + psi(rb); a1 = th + 2 * math.pi / z - psi(rb)
        pts += [(rf, a0 + (a1 - a0) * i / 4) for i in range(1, 4)]
    return [(r * math.cos(a), r * math.sin(a)) for r, a in pts]

def xsec(pts): return CrossSection([pts])

def ring_xy(r0, r1, n=180):
    return CrossSection.circle(r1, n) - CrossSection.circle(r0, n)

# ======================= 零件 =======================
def js30_motor():
    """电机参考模型（世界坐标）。齿轮箱输出面贴上层板底面 z=DECK_Z0。"""
    z1 = DECK_Z0
    m = cyl_z(JS_BOX_D, JS_BOX_H, z=z1 - JS_BOX_H)
    m += cyl_z(JS_BOSS_D, JS_BOSS_H, z=z1 - JS_BOX_H - JS_BOSS_H)
    m += cyl_z(JS_CAN_D, JS_CAN_H, z=z1 - JS_LEN)
    ear = (CrossSection.circle(JS_EAR_W / 2, 32).translate([0, JS_EAR_SPAN / 2]) + CrossSection.circle(JS_EAR_W / 2, 32).translate([0, -JS_EAR_SPAN / 2])).hull()
    m += Manifold.extrude(ear, JS_EAR_T).translate([0, 0, z1 - JS_EAR_T])
    for s in (-1, 1): m -= cyl_z(JS_EAR_HOLE, 10, 0, s * JS_EAR_SPAN / 2, z1 - 8)
    m += cyl_z(JS_BUSH_D, JS_BUSH_H, JS_SHAFT_OFF, 0, z1)
    shaft = cyl_z(JS_SHAFT_D, JS_SHAFT_L, JS_SHAFT_OFF, 0, z1 + JS_BUSH_H)
    shaft -= box(JS_SHAFT_OFF + JS_SHAFT_FLAT - JS_SHAFT_D / 2, JS_SHAFT_OFF + 5, -5, 5, z1, z1 + 20)
    m += shaft
    return motor_local(m)

def pinion():
    """小齿轮：m1.5 × 24 齿，D 孔套电机轴，顶部 M3×10 拧进电机轴的 M3 螺纹孔（深 8）。"""
    s = math.pi * GEAR_M / 2 - BACKLASH / 2
    rp = GEAR_M * Z_PINION / 2
    prof = involute_gear(Z_PINION, GEAR_M, s, rp + GEAR_M, rp - 1.25 * GEAR_M)
    top = SHAFT_TOP + 2.5
    m = Manifold.extrude(xsec(prof), top - PIN_Z0).translate([0, 0, PIN_Z0])
    m += cyl_z(PIN_HUB_D, PIN_Z0 - (DECK_Z0 + JS_BUSH_H + 0.5) + 0.01, z=DECK_Z0 + JS_BUSH_H + 0.5)
    bore = cyl_z(JS_SHAFT_D + 0.25, SHAFT_TOP + 0.2 - DECK_Z0, z=DECK_Z0)
    flat_x = JS_SHAFT_FLAT - JS_SHAFT_D / 2 + 0.12
    bore -= box(flat_x, 5, -5, 5, DECK_Z0 - 1, SHAFT_TOP + 1)
    m -= bore
    m -= cyl_z(3.4, 20, z=SHAFT_TOP - 1)
    m -= cyl_z(5.0, 3, z=top - 0.6) - cyl_z(4.0, 3, z=top - 0.6)  # 顶面一圈浅槽作“这一面朝下打印”标记
    m = m.rotate([0, 0, 180.0 / Z_PINION * 0])                   # 齿对准径向
    x, y = SHAFT_xy()
    return m.rotate([0, 0, MOTOR_PHI]).translate([x, y, 0])

def ring_gear_band():
    """波浪环内齿圈（世界坐标，绕原点）：内壁上切出 90 齿内齿，上方 45° 倒角，打印不用支撑。"""
    s_space = math.pi * GEAR_M / 2 + BACKLASH / 2
    rr = RING_PITCH_R
    cutter = involute_gear(Z_RING, GEAR_M, s_space, rr + 1.25 * GEAR_M, rr - GEAR_M - 0.8)
    h = WAVE_GEAR_Z1 - WAVE_GEAR_Z0
    band = Manifold.extrude(ring_xy(rr - GEAR_M, WAVE_IN_R + 4.0, 360) - xsec(cutter), h)
    return band.translate([0, 0, WAVE_GEAR_Z0])

def wave_ring_with_gear(wave):
    rr = RING_PITCH_R
    r_root = rr + 1.25 * GEAR_M + 0.3
    h = WAVE_GEAR_Z1 - WAVE_GEAR_Z0
    void = cyl_z(2 * r_root, h, z=WAVE_GEAR_Z0)
    void += Manifold.cylinder(r_root - WAVE_IN_R + 0.5, r_root, WAVE_IN_R - 0.5, 180).translate([0, 0, WAVE_GEAR_Z1 - 0.01])  # 45° 倒角屋顶
    w = wave - void
    w += ring_gear_band() ^ Manifold.cylinder(h, r_root, r_root, 360).translate([0, 0, WAVE_GEAR_Z0])
    return w

def motor_tower():
    """电机塔（取代 leg_2）。底：3 颗 M3 从底板下面拧上来；顶：2 颗穿过电机耳朵 + 1 颗内侧耳，从上层板上面拧下来。
    电机从上面放进杯子，线从杯底孔往下走，从管柱内侧的槽出来。整个零件脚朝下打印，不用支撑。"""
    z0, z1 = TOWER_Z0, TOWER_Z1
    cup_z0 = CUP_Z0
    m = cyl_z(2 * TOWER_COL_R, cup_z0 - 6 - z0 + 0.01, z=z0)                          # 管柱
    m += cone_z(2 * TOWER_COL_R, 2 * TOWER_CUP_R, 6, z=cup_z0 - 6)                       # 45°过渡
    m += cyl_z(2 * TOWER_CUP_R, z1 - cup_z0, z=cup_z0)                                   # 电机杯
    for s in (-1, 1):                                                                    # 耳朵下的螺丝座
        y = s * JS_EAR_SPAN / 2
        m += cyl_z(10.0, z1 - JS_EAR_T - (cup_z0 + 4), 0, y, cup_z0 + 4)
        m += cone_z(2.0, 10.0, 4.0, 0, y, cup_z0)
        m += box(-5.0, 5.0, min(0, y), max(0, y), cup_z0, z1 - JS_EAR_T)
    m += cyl_z(9.0, z1 - (z1 - 9), -LUG_IN_R, 0, z1 - 9)                                 # 内侧螺丝耳
    m += cone_z(2.0, 9.0, 4.5, -LUG_IN_R, 0, z1 - 13.5)
    m += box(-LUG_IN_R, -TOWER_CUP_R + 1, -4.5, 4.5, z1 - 13.5, z1)
    # --- 挖空 ---
    m -= cyl_z(TOWER_COL_IN_R * 2, cup_z0 - 2 - (z0 + TOWER_FOOT_H), z=z0 + TOWER_FOOT_H)  # 管柱内腔
    m -= cone_z(TOWER_COL_IN_R * 2, 2.0, TOWER_COL_IN_R - 1, z=cup_z0 - 2.01)            # 内腔顶 45°
    m -= cyl_z(14.0, 10, z=cup_z0 - 5)                                                   # 杯底走线孔
    zc = z1 - JS_LEN
    m -= cyl_z(JS_CAN_D + 0.6, JS_CAN_H + 1, z=zc - 0.3)
    m -= cyl_z(JS_BOSS_D + 0.6, JS_BOSS_H + 0.5, z=zc + JS_CAN_H - 0.1)
    m -= cyl_z(JS_BOX_D + 0.6, JS_BOX_H + 1, z=z1 - JS_BOX_H)
    ear = (CrossSection.circle(JS_EAR_W / 2 + 0.4, 32).translate([0, JS_EAR_SPAN / 2]) + CrossSection.circle(JS_EAR_W / 2 + 0.4, 32).translate([0, -JS_EAR_SPAN / 2])).hull()
    m -= Manifold.extrude(ear, JS_EAR_T + 1).translate([0, 0, z1 - JS_EAR_T - 0.1])
    for s in (-1, 1):
        m -= cyl_z(C.M3_PILOT, 14, 0, s * JS_EAR_SPAN / 2, z1 - 13)
    m -= cyl_z(C.M3_PILOT, 12, -LUG_IN_R, 0, z1 - 11)
    m -= box(-TOWER_COL_R - 1, -TOWER_COL_IN_R + 1, -3.5, 3.5, z0 + 22, z0 + 34)          # 走线槽（朝中心）
    for (x, y) in TOWER_FOOT_SCREWS_LOCAL:                                               # 底部 3 颗
        m -= cyl_z(C.M3_PILOT, 9, x, y, z0 - 1)
    m = motor_local(m)
    m -= wing_keepout()
    return m

def tower_foot_screws_local():
    # 一颗正好用原 leg_2 的孔 (r=36, 120°)，另两颗在切向 ±8 —— 旧底板也能用（补钻 2 个孔即可）
    old = 36.0 - MOTOR_R
    return [(old, 0.0), (0.0, 8.0), (0.0, -8.0)]
TOWER_FOOT_SCREWS_LOCAL = tower_foot_screws_local()
def tower_foot_screws_world():
    out = []
    for (x, y) in TOWER_FOOT_SCREWS_LOCAL:
        a = math.radians(MOTOR_PHI); mx, my = M_xy()
        out.append((mx + x * math.cos(a) - y * math.sin(a), my + x * math.sin(a) + y * math.cos(a)))
    return out

def wing_keepout():
    """电机座安装耳 + 螺母的空间（电机塔底部要让开）"""
    ks = []
    for phi in C.WHEEL_PHI:
        for s in (-1, 1):
            w = box(C.WING_X - 6, C.WING_X + 6, min(s * C.MOUNT_HW, s * (C.WING_Y + 4.5)), max(s * C.MOUNT_HW, s * (C.WING_Y + 4.5)),
                    C.MOUNT_FLOOR_Z0 - 1, C.MOUNT_FLOOR_Z1 + 0.6)
            w += cyl_z(8.0, 4, C.WING_X, s * C.WING_Y, C.MOUNT_FLOOR_Z1 - 0.1)
            ks.append(place(w, phi))
    return union(ks)

# ---------- 电路板位置 ----------
def board_T(yaw):
    """UNO 局部坐标（左下角为原点，x 沿 68.6 长边，USB/DC 在 x=0 那条短边）→ 世界：UNO 居中放在原点"""
    def f(m): return m.translate([-C.UNO_L / 2, -C.UNO_W / 2, 0]).rotate([0, 0, yaw])
    def p(x, y):
        a = math.radians(yaw); x, y = x - C.UNO_L / 2, y - C.UNO_W / 2
        return (x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a))
    return f, p

def uno_ref(yaw):
    f, _ = board_T(yaw)
    z = UNO_Z0
    m = box(0, C.UNO_L, 0, C.UNO_W, z, z + 1.6)
    for (hx, hy) in C.UNO_HOLES: m -= cyl_z(3.2, 5, hx, hy, z - 1)
    m += box(-1.5, 8, 21.65, 31.65, z + 1.6, z + 4.8)                      # USB-C（位置沿用旧参考模型）[估计]
    m += box(-1.5, 12, 3, 12, z + 1.6, z + 12.5)                            # DC 口
    m += box(26, 66, 0.5, 3, z + 1.6, z + 10)                               # 排母
    m += box(18, 66, C.UNO_W - 3, C.UNO_W - 0.5, z + 1.6, z + 10)
    m += box(-0.2, 0.2, 0, 0.2, z - 2, z)                                   # 占位
    m += box(26, 66, 0.6, 2.9, z - 2.2, z)                                  # 排母焊脚（板底）
    m += box(18, 66, C.UNO_W - 2.9, C.UNO_W - 0.6, z - 2.2, z)
    return f(m)

def ws_xy_local():
    """Waveshare 中心（UNO 局部坐标）= UNO 中心；长边 42 沿 UNO 的 x"""
    return C.UNO_L / 2, C.UNO_W / 2

def ws_ref(yaw):
    f, _ = board_T(yaw)
    cx, cy = ws_xy_local()
    z = WS_Z0
    L, W = C.WS_L, C.WS_W
    m = box(cx - L / 2, cx + L / 2, cy - W / 2, cy + W / 2, z, z + 1.6)
    m += box(cx - L / 2 + 2, cx - L / 2 + 11, cy + W / 2 - 14, cy + W / 2 + 1, z + 1.6, z + 12)   # DC 口（朝 UNO 的 USB 那一侧）
    m += box(cx - 2, cx + 14, cy - W / 2 + 3, cy - W / 2 + 12, z + 1.6, z + 7)                    # 舵机接口
    return f(m)

def ws_holes_local():
    cx, cy = ws_xy_local()
    return [(cx + sx * C.WS_HOLE_DX / 2, cy + sy * C.WS_HOLE_DY / 2) for sx in (-1, 1) for sy in (-1, 1)]

# 板架（UNO 局部坐标）
FAR_WALL_X0, FAR_WALL_X1 = 73.0, 76.5
FAR_SEGS = [(8.0, 17.0), (36.3, 45.3)]   # 远端两片墙，中间留空给螺丝刀
FAR_FOOT_X1 = 79.5
FAR_SCREW = (76.0, C.UNO_W / 2)
POST_X = (-9.5, -2.0)
POST_Y = (13.5, 19.5)            # DC 口（y 3–12.3）和 USB（y ≥ 20.6）之间的缝 [估计 USB 位置] TODO MEASURE
POST_SCREW = (-5.0, 7.0)
PLATE_X = (C.UNO_L / 2 - 23, C.UNO_L / 2 + 23)
PLATE_Y = (C.UNO_W / 2 - 18.5, C.UNO_W / 2 + 18.5)

def board_bridge(yaw):
    """板架：Waveshare 平台 + 远端两片墙 + USB 端立柱。平台面朝下打印（不用支撑，脚部是短桥接），
    两处各 1 颗 M3×10 拧进上层板背面的螺母。"""
    f, _ = board_T(yaw)
    zt, zb = CARRIER_TOP, CARRIER_TOP - CARRIER_T
    z0 = DECK_TOP
    parts = [box(PLATE_X[0], PLATE_X[1], PLATE_Y[0], PLATE_Y[1], zb, zt)]                 # 平台
    for (y0, y1) in FAR_SEGS:
        parts.append(box(PLATE_X[1] - 6, FAR_WALL_X1, max(y0, PLATE_Y[0]) if y0 > PLATE_Y[0] else y0, y1, zb, zt))  # 臂
        parts.append(box(FAR_WALL_X0, FAR_WALL_X1, y0, y1, z0, zt))                       # 墙
        parts.append(_hull(box(FAR_WALL_X0 - 0.01, FAR_WALL_X0, y0, y1, zb - 9, zb) + box(FAR_WALL_X0 - 9, FAR_WALL_X0, y0, y1, zb - 0.01, zb)))  # 内斜撑
        parts.append(_hull(box(FAR_WALL_X1 - 0.01, FAR_WALL_X1, y0, y1, z0, z0 + 4 + FAR_FOOT_X1 - FAR_WALL_X1) + box(FAR_WALL_X0, FAR_FOOT_X1, y0, y1, z0, z0 + 4)))  # 脚 + 外斜撑
    parts.append(box(FAR_WALL_X0, FAR_FOOT_X1, FAR_SEGS[0][0], FAR_SEGS[1][1], z0, z0 + 4))  # 两片墙之间的脚（短桥接）
    # USB 端立柱
    parts.append(box(POST_X[0], POST_X[1], POST_Y[0], POST_Y[1], z0, zt))
    parts.append(box(POST_X[0], PLATE_X[0] + 6, POST_Y[0], POST_Y[1], zb, zt))
    parts.append(_hull(box(POST_X[0], POST_X[1], POST_SCREW[1] - 4, POST_Y[1], z0, z0 + 4) +
                       box(POST_X[0], POST_X[1], POST_Y[0], POST_Y[0] + 0.01, z0, z0 + 4 + POST_Y[0] - (POST_SCREW[1] - 4))))
    m = union(parts)
    for (x, y) in (FAR_SCREW, POST_SCREW):
        m -= cyl_z(C.M3_CLR, 30, x, y, z0 - 1)
        m -= cyl_z(HEAD_D + 0.8, 40, x, y, z0 + 4)                                         # 螺丝头 + 螺丝刀通道
    cx, cy = ws_xy_local()
    m -= box(cx - C.WS_L / 2 + 1, cx + C.WS_L / 2 - 1, cy - C.WS_W / 2 + 1, cy + C.WS_W / 2 - 1, zb - 1, zt + 1)   # 镂空（板底焊点/走线）
    for (x, y) in ws_holes_local():                                                       # 四角垫块 + M2.5 自攻孔
        m += cyl_z(7.0, CARRIER_T, x, y, zb) + _hull(cyl_z(7.0, CARRIER_T, x, y, zb) + cyl_z(7.0, CARRIER_T, x + (3 if x > cx else -3), y + (3 if y > cy else -3), zb))
        m -= cyl_z(2.2, 20, x, y, zb - 1.0)                                             # 通孔，M2.5×6/×8 都能用
    return f(m) ^ cyl_z(2 * (CROWN_R0 - 1.2), 200, z=0)     # 修掉碰到支撑筒的角

def bridge_screws_world(yaw):
    _, p = board_T(yaw)
    return [p(*FAR_SCREW), p(*POST_SCREW)]

def uno_pedestals_world(yaw):
    _, p = board_T(yaw)
    return [p(*C.UNO_HOLES[i]) for i in UNO_USED_HOLES]

# ---------- 圆环轴 + 支撑筒 ----------
def window_cutter(phi, width, z0, z_rect, z_cap, r0=38.0, r1=72.0):
    """尖拱窗（45° 屋顶，顶部截平），从 r0 到 r1 径向贯穿"""
    hw = width / 2
    top_hw = max(hw - (z_cap - z_rect), 1.0)
    poly = [(-hw, z0), (hw, z0), (hw, z_rect), (top_hw, z_cap), (-top_hw, z_cap), (-hw, z_rect)]
    cs = CrossSection([poly])
    m = Manifold.extrude(cs, r1 - r0).rotate([90, 0, 0])          # 在 x-z 平面，沿 -y 拉伸
    m = m.rotate([0, 0, 90]).translate([0, 0, 0])                   # 拉伸方向 → +x（径向）
    m = m.translate([r0, 0, 0])
    return m.rotate([0, 0, phi])

def crown_windows(yaw):
    pin_hw = math.degrees(2 * math.asin((GEAR_M * Z_PINION / 2 + GEAR_M + 2.5) / (2 * RING_R)))
    w_pin = 2 * RING_R * math.sin(math.radians(pin_hw)) + 4
    usb_phi = yaw + 180 + math.degrees(math.atan2(-(26.65 - 17), 50))  # USB+DC 中间偏一点
    wins = [
        ("pinion", MOTOR_PHI, w_pin, DECK_TOP - 1, 89.0, 103.0),
        ("usb", yaw + 180 - 6.0, 38.0, DECK_TOP - 1, 95.0, 104.0),
    ]
    return wins

def choose_lug_angles(yaw):
    wins = crown_windows(yaw)
    def bad(a):
        for _, phi, w, *_ in wins:
            hw = math.degrees(w / 2 / RING_R) + 7
            if abs((a - phi + 180) % 360 - 180) < hw: return True
        for s in SHELL_PHI:
            if abs((a - s + 180) % 360 - 180) < 9: return True
        return False
    best = None
    for off in range(0, 60):
        angs = [off + 60 * i for i in range(N_LUGS)]
        nb = sum(bad(a) for a in angs)
        if best is None or nb < best[0]: best = (nb, angs)
    angs = [a for a in best[1] if not bad(a)]
    # 被窗占掉的耳，在旁边空档里补
    while len(angs) < N_LUGS:
        cand = [a for a in range(0, 360, 2) if not bad(a) and all(abs((a - b + 180) % 360 - 180) > 30 for b in angs)]
        if not cand: break
        gaps = [(min(abs((a - b + 180) % 360 - 180) for b in angs), a) for a in cand]
        angs.append(max(gaps)[1])
    return sorted(a % 360 for a in angs)

def central_ring():
    """中心圆环轴（只有环 + 分隔片，单独看用）"""
    t = Manifold.revolve(CrossSection.circle(TUBE_D / 2, 40).translate([RING_R, 0]), 240).translate([0, 0, RING_Z])
    for a in SEP_ANGLES:
        d = Manifold.cylinder(SEP_T, SEP_D / 2, SEP_D / 2, 48).translate([0, 0, -SEP_T / 2]).rotate([90, 0, 0])
        t += d.translate([RING_R, 0, RING_Z]).rotate([0, 0, a])
    return t

def crown(yaw):
    """圆环轴 + 支撑筒 + 底法兰 一体件。法兰朝下打印，环在最上面，不用支撑。"""
    z0 = DECK_TOP
    m = Manifold.extrude(ring_xy(CROWN_R0, CROWN_R1, 240), RING_Z + 0.37 - z0).translate([0, 0, z0]).rotate([0, 0, 0.75])   # 错开半格，避免和圆环网格边重合
    for a in notch_angles():     # 12 个半椭圆 U 形槽（只切筒壁，不切圆环管）
        ell = CrossSection.circle(1.0, 64).scale([NOTCH_DEPTH, NOTCH_W / 2])   # 转 90° 后：深度→z，宽度→切向 y
        cut = Manifold.extrude(ell, 16).translate([0, 0, -8]).rotate([0, 90, 0])     # 拉伸方向 → 径向 x；椭圆在 y-z 平面
        m -= cut.translate([RING_R, 0, RING_Z + 0.013]).rotate([0, 0, a])
    m += central_ring()
    for a in SEP_ANGLES:   # 分隔片下面加 45° 小三角撑（打印不塌）
        d = Manifold.cylinder(SEP_T, SEP_D / 2, SEP_D / 2, 48).translate([0, 0, -SEP_T / 2]).rotate([90, 0, 0]).translate([RING_R, 0, RING_Z])
        foot = box(RING_R - CROWN_T / 2 + 0.2, RING_R + CROWN_T / 2 - 0.2, -SEP_T / 2, SEP_T / 2, RING_Z - SEP_D / 2 - 2.2, RING_Z - SEP_D / 2 - 2.0)
        m += _hull(d + foot).rotate([0, 0, a])
    # 法兰：连续裙边 + 6 个螺丝耳 + 45° 过渡
    m += Manifold.extrude(ring_xy(CROWN_R0, FLANGE_R1, 240), FLANGE_H).translate([0, 0, z0])
    m += Manifold.cylinder(FLANGE_R1 - CROWN_R1, FLANGE_R1 - 0.3, CROWN_R1 - 0.3, 240).translate([0, 0, z0 + FLANGE_H - 0.3]).rotate([0, 0, 0.37]) - Manifold.extrude(CrossSection.circle(CROWN_R0 + 0.05, 240), 20).translate([0, 0, z0])
    lugs = choose_lug_angles(yaw)
    for a in lugs:
        lug = _hull(cyl_z(LUG_W, FLANGE_H, LUG_SCREW_R, 0, z0) + box(CROWN_R1 - 1, CROWN_R1, -LUG_W / 2, LUG_W / 2, z0, z0 + FLANGE_H))
        lug += _hull(box(CROWN_R1 - 1, CROWN_R1, -2, 2, z0, z0 + FLANGE_H + 8) + box(LUG_SCREW_R - 4.2, LUG_SCREW_R - 4, -2, 2, z0, z0 + FLANGE_H))  # 筋
        lug -= cyl_z(C.M3_CLR, 20, LUG_SCREW_R, 0, z0 - 5)
        lug -= cyl_z(HEAD_D + 0.6, 20, LUG_SCREW_R, 0, z0 + FLANGE_H)
        m += lug.rotate([0, 0, a])
    for a in lugs:
        m -= cyl_z(C.M3_CLR, 20, *pol(LUG_SCREW_R, a), z0 - 5)
        m -= cyl_z(HEAD_D + 0.6, 30, *pol(LUG_SCREW_R, a), z0 + FLANGE_H)
    for name, phi, w, za, zr, zc in crown_windows(yaw):
        m -= window_cutter(phi, w, za, zr, zc)
    return m, lugs

# ---------- 上层板 v2 ----------
def deck_screws(yaw, lugs):
    """所有“从上层板上面往下拧”的 M3 位置 → (x, y, 类型)"""
    out = []
    for phi in (C.LEG_PHI[0], C.LEG_PHI[2]):
        out.append((*pol(C.LEG_R, phi), "leg"))
    mx, my = M_xy(); a = math.radians(MOTOR_PHI)
    for (x, y) in [(0, JS_EAR_SPAN / 2), (0, -JS_EAR_SPAN / 2), (-LUG_IN_R, 0)]:
        out.append((mx + x * math.cos(a) - y * math.sin(a), my + x * math.sin(a) + y * math.cos(a), "tower"))
    for (x, y) in bridge_screws_world(yaw): out.append((x, y, "nut"))
    for a in lugs: out.append((*pol(LUG_SCREW_R, a), "nut"))
    return out

def top_deck_v2(yaw, lugs):
    z0 = DECK_Z0
    m = cyl_z(2 * C.DECK_R, DECK_T, z=z0)
    m -= cyl_z(20, 20, z=z0 - 5)                                          # 中心走线孔
    for (x, y, kind) in deck_screws(yaw, lugs):
        m -= cyl_z(C.M3_CLR, 20, x, y, z0 - 5)
        if kind == "nut":                                                 # 背面六角螺母孔
            m -= C.hex_prism(NUT_AF, NUT_H + 0.01, 0, x, y, z0 - 0.01)
        if kind == "tower":                                               # 沉头孔：螺丝头埋进板里，小齿轮从上面扫过
            m -= cyl_z(HEAD_D + 0.6, HEAD_H + 1, x, y, DECK_TOP - HEAD_H - 0.2)
    sx, sy = SHAFT_xy()
    m -= cyl_z(PIN_HUB_D + 3, 20, sx, sy, z0 - 5)                         # 电机轴 + 小齿轮轮毂
    for (rx, ty) in JS_FACE_SCREWS:                                        # 齿轮箱面上 3 颗螺丝头的让位
        a = math.radians(MOTOR_PHI); mx, my = M_xy()
        m -= cyl_z(6.5, 1.5, mx + rx * math.cos(a) - ty * math.sin(a), my + rx * math.sin(a) + ty * math.cos(a), z0 - 0.01)
    for i, (x, y) in enumerate(uno_pedestals_world(yaw)):                 # UNO 锥形支柱（M3×12 自攻）
        m += cone_z(PED_D0, PED_D1, PED_H, x, y, DECK_TOP - 0.01)
        m -= cyl_z(C.M3_PILOT, PED_H + DECK_T - 1.0, x, y, z0 + 1.0)
    for phi in SHELL_PHI:
        m -= cyl_z(C.M3_CLR, 20, *pol(SHELL_R, phi), z0 - 5)
    return m

# ---------- 底板 v2 ----------
def base_plate_v2():
    """原底板 + 电机塔下面加一块“耳朵”，并加电机塔的 3 个孔（第 1 个就是原 leg_2 孔）"""
    m = C.base_plate()
    mx, my = M_xy()
    lobe = cyl_z(2 * (TOWER_COL_R + 2), C.PLATE_T, mx, my, C.PLATE_Z0)
    lobe = _hull(lobe + cyl_z(30, C.PLATE_T, *pol(30, MOTOR_PHI), C.PLATE_Z0))
    m += lobe
    m -= cyl_z(22, 20, z=C.PLATE_Z0 - 5)
    for phi in C.WHEEL_PHI:
        for s in (-1, 1):
            m -= place(cyl_z(C.M3_CLR, 20, C.WING_X, s * C.WING_Y, C.PLATE_Z0 - 5), phi)
    for (x, y) in tower_foot_screws_world():
        m -= cyl_z(C.M3_CLR, 20, x, y, C.PLATE_Z0 - 5)
        m -= cyl_z(C.M3_HEAD_D, 2.0, x, y, C.PLATE_Z0 - 0.01)            # 底面沉头，离地间隙不受影响
    return m

# ======================= 布局选择 =======================
def keepouts(yaw, lugs):
    """不能有实体的空间：螺丝头、USB 插头、转动件扫过的空间"""
    ks = {}
    heads = []
    for (x, y, kind) in deck_screws(yaw, lugs):
        if kind == "tower": continue                                      # 埋在沉头孔里
        heads.append(cyl_z(HEAD_D, HEAD_H, x, y, DECK_TOP + (FLANGE_H if (kind == "nut" and (x * x + y * y) > 52 ** 2) else 0) + (4 if kind == "nut" and (x * x + y * y) <= 52 ** 2 else 0)))
    ks["screw_heads"] = union(heads)
    f, _ = board_T(yaw)
    # USB-C 插头（建议用 90° 朝上弯头线）：插头本体 25mm 水平穿过拱窗，然后线往上走（在圆环外侧、波浪环内侧）
    ks["usb_plug"] = f(box(-26.5, -1.5, 26.65 - 6.5, 26.65 + 6.5, UNO_Z0 + 1.6 - 1.5, UNO_Z0 + 1.6 + 7.5))
    ks["usb_cable_up"] = f(box(-27.5, -20.5, 26.65 - 4, 26.65 + 4, UNO_Z0 + 1.6 - 1.5, 125))
    sx, sy = SHAFT_xy()
    ks["pinion_sweep"] = cyl_z(GEAR_M * Z_PINION + 2 * GEAR_M + 1.0, 3.6 + PIN_FACE + 2.5 + 0.5, sx, sy, PIN_Z0 - 0.5).__sub__(cyl_z(1, 1, sx, sy, -50))
    ks["ws_plugs_above_ring"] = Manifold.extrude(ring_xy(RING_R - 6, RING_R + 6), 1.0).translate([0, 0, RING_Z + SEP_D / 2 + 0.2])
    return ks

def choose_yaw():
    """在用户的 29.85° 附近，找 UNO 支柱/板架螺丝 和 支柱螺丝、电机塔螺丝不打架、且 USB 不朝向齿轮的角度"""
    fixed = [pol(C.LEG_R, C.LEG_PHI[0]), pol(C.LEG_R, C.LEG_PHI[2])]
    mx, my = M_xy(); a = math.radians(MOTOR_PHI)
    for (x, y) in [(0, JS_EAR_SPAN / 2), (0, -JS_EAR_SPAN / 2), (-LUG_IN_R, 0)]:
        fixed.append((mx + x * math.cos(a) - y * math.sin(a), my + x * math.sin(a) + y * math.cos(a)))
    sx, sy = SHAFT_xy()
    best = None
    for k in range(0, 360 * 2):
        yaw = k * 0.5
        peds = uno_pedestals_world(yaw)
        bs = bridge_screws_world(yaw)
        d = min(math.dist(p, q) - PED_D0 / 2 - HEAD_D / 2 for p in peds for q in fixed)
        d = min(d, min(math.dist(p, q) - HEAD_D for p in bs for q in fixed))
        d = min(d, min(math.dist(p, (sx, sy)) - (GEAR_M * Z_PINION / 2 + GEAR_M) - PED_D0 / 2 for p in peds))
        usb_dir = abs(((yaw + 180) - MOTOR_PHI + 180) % 360 - 180)
        far_dir = abs((yaw - MOTOR_PHI + 180) % 360 - 180)
        # 板架两只脚不能压在支柱/电机塔的螺丝上
        a = math.radians(-yaw)
        def loc(q):
            x, y = q; return (x * math.cos(a) - y * math.sin(a) + C.UNO_L / 2, x * math.sin(a) + y * math.cos(a) + C.UNO_W / 2)
        def rect_d(pt, X, Y):
            dx = max(X[0] - pt[0], 0, pt[0] - X[1]); dy = max(Y[0] - pt[1], 0, pt[1] - Y[1]); return math.hypot(dx, dy)
        for q in fixed:
            lq = loc(q)
            d = min(d, rect_d(lq, POST_X, (POST_SCREW[1] - 4, POST_Y[1])) - HEAD_D / 2 - 1.0,
                    rect_d(lq, (FAR_WALL_X0, FAR_FOOT_X1), (FAR_SEGS[0][0], FAR_SEGS[1][1])) - HEAD_D / 2 - 1.0)
        ls = loc((sx, sy))                                                  # UNO（含 USB/DC 突出）不能压到小齿轮上方
        d = min(d, rect_d(ls, (-1.5, C.UNO_L), (0, C.UNO_W)) - (GEAR_M * Z_PINION / 2 + GEAR_M) - 1.5)
        ok = d > 1.5 and usb_dir > 70 and far_dir > 45
        score = abs((yaw - USER_YAW + 180) % 360 - 180)
        if ok and (best is None or score < best[0]): best = (score, yaw, d)
    return best[1]

# ======================= 总装 + 检查 =======================
def load_wave():
    import trimesh
    p = os.environ.get("WAVE_STL")
    t = trimesh.load(p)
    from manifold3d import Mesh
    mesh = Mesh(vert_properties=np.asarray(t.vertices, dtype=np.float32), tri_verts=np.asarray(t.faces, dtype=np.uint32))
    return Manifold(mesh)

def build(yaw=None):
    yaw = choose_yaw() if yaw is None else yaw
    cr, lugs = crown(yaw)
    parts = {
        "top_deck_v2": top_deck_v2(yaw, lugs),
        "base_plate_v2": base_plate_v2(),
        "motor_tower": motor_tower(),
        "pinion_m1.5_z24": pinion(),
        "crown_ring": cr,
        "board_bridge": board_bridge(yaw),
    }
    refs = {"motor_JS30": js30_motor(), "board_UNO_R4_Minima": uno_ref(yaw), "board_Waveshare_BusServoAdapterA": ws_ref(yaw)}
    return yaw, lugs, parts, refs

def check(yaw, lugs, parts, refs, wave=None):
    allp = dict(parts); allp.update(refs)
    old = C.assembly_parts()
    for k, v in old.items():
        if k.startswith(("mount", "servo", "hub", "wheel")): allp["chassis_" + k] = v
    allp["leg_1"] = C.place(C.leg().translate([C.LEG_R, 0, C.PLATE_Z1]), C.LEG_PHI[0])
    allp["leg_3"] = C.place(C.leg().translate([C.LEG_R, 0, C.PLATE_Z1]), C.LEG_PHI[2])
    if wave is not None:
        allp["wave_ring_gear"] = wave
    ks = keepouts(yaw, lugs)
    names = list(allp)
    hits = []
    allow = {frozenset(("pinion_m1.5_z24", "motor_JS30")), frozenset(("motor_tower", "motor_JS30")) }
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            if a.startswith("chassis_") and b.startswith("chassis_"): continue
            v = (allp[a] ^ allp[b]).volume()
            if v > 0.05 and frozenset((a, b)) not in allow: hits.append((a, b, round(v, 2)))
    # 两个“允许”的接触也要检查真实间隙：小齿轮 vs 电机（D 轴插进孔里 → 只允许在孔里）
    v = (allp["pinion_m1.5_z24"] ^ allp["motor_JS30"]).volume();
    if v > 0.05: hits.append(("pinion_m1.5_z24", "motor_JS30", round(v, 2)))
    v = (allp["motor_tower"] ^ allp["motor_JS30"]).volume()
    if v > 0.05: hits.append(("motor_tower", "motor_JS30", round(v, 2)))
    for kn, k in ks.items():
        for a in names:
            if kn == "pinion_sweep" and a in ("pinion_m1.5_z24", "motor_JS30"): continue
            if kn == "pinion_sweep" and a == "wave_ring_gear": continue
            if kn == "ws_plugs_above_ring": continue
            if kn == "screw_heads" and a in ("crown_ring",):
                pass
            v = (allp[a] ^ k).volume()
            if v > 0.05: hits.append((a, "keepout:" + kn, round(v, 2)))
    return hits

def gear_mesh_check(wave):
    """小齿轮 vs 波浪环：在 0~1 个齿距内转 8 个相位，都不能干涉"""
    pin = pinion(); sx, sy = SHAFT_xy()
    worst = 0
    for i in range(8):
        t = i / 8
        dp = 360 / Z_PINION * t
        dr = dp * Z_PINION / Z_RING      # 内啮合：同向转
        p = pin.translate([-sx, -sy, 0]).rotate([0, 0, dp]).translate([sx, sy, 0])
        w = wave.rotate([0, 0, dr])
        worst = max(worst, (p ^ w).volume())
    return worst

def export_all(yaw, lugs, parts, refs, wave):
    os.makedirs(STL_DIR, exist_ok=True); os.makedirs(PARTS_DIR, exist_ok=True)
    rep = []
    # 打印件：按打印姿态放到 z=0
    orient = {
        "top_deck_v2": lambda m: m.translate([0, 0, -DECK_Z0]),
        "base_plate_v2": lambda m: m.translate([0, 0, -C.PLATE_Z0]),
        "motor_tower": lambda m: m.translate([-M_xy()[0], -M_xy()[1], -TOWER_Z0]),
        "pinion_m1.5_z24": lambda m: m.translate([-SHAFT_xy()[0], -SHAFT_xy()[1], 0]).rotate([180, 0, 0]),
        "crown_ring": lambda m: m.translate([0, 0, -DECK_TOP]),
        "board_bridge": lambda m: m.rotate([180, 0, 0]),
        "wave_ring_gear": lambda m: m,
    }
    allp = dict(parts); allp["wave_ring_gear"] = wave
    def clean(m):   # 去掉布尔运算留下的 < 1mm³ 碎片
        ps = [q for q in m.decompose() if q.volume() > 1.0]
        return union(ps)
    def tm(m):
        mesh = m.to_mesh()
        import trimesh
        return trimesh.Trimesh(vertices=np.array(mesh.vert_properties)[:, :3], faces=np.array(mesh.tri_verts), process=False)
    allp = {k: clean(v) for k, v in allp.items()}
    for n, m in allp.items():
        pm = orient[n](m)
        bb = pm.bounding_box(); pm = pm.translate([-(bb[0] + bb[3]) / 2, -(bb[1] + bb[4]) / 2, -bb[2]])
        t = tm(pm); t.export(os.path.join(STL_DIR, n + ".stl"))
        rep.append((n, [round(float(e), 1) for e in t.extents], round(m.volume() / 1000, 1), 'bodies', len(m.decompose()), 'watertight', t.is_watertight))
    for n, m in list(allp.items()) + list(refs.items()):
        tm(m).export(os.path.join(PARTS_DIR, n + ".stl"))
    man = {"yaw": yaw, "lugs": lugs, "printed": list(allp), "refs": list(refs),
           "dims": {"deck_top": DECK_TOP, "uno_z0": UNO_Z0, "ws_z0": WS_Z0, "carrier_top": CARRIER_TOP,
                    "gear_center_distance": GEAR_A, "motor_r": MOTOR_R, "ring_R": RING_R}}
    json.dump(man, open(os.path.join(PARTS_DIR, "manifest.json"), "w"), indent=2, ensure_ascii=False)
    return rep

if __name__ == "__main__":
    yaw, lugs, parts, refs = build()
    print(f"板子朝向 yaw = {yaw}°（用户原来 {USER_YAW}°）  法兰螺丝角度 {lugs}")
    print(f"齿轮中心距 {GEAR_A}  电机齿轮箱中心半径 {MOTOR_R:.1f}  传动比 {Z_RING/Z_PINION:.2f}")
    wave = wave_ring_with_gear(load_wave())
    hits = check(yaw, lugs, parts, refs, wave)
    print("==== 碰撞检查 ====")
    for h in hits: print("  干涉:", h)
    if not hits: print("  零干涉")
    print("齿轮啮合最坏干涉体积:", round(gear_mesh_check(wave), 3), "mm³")
    if "--no-export" not in sys.argv:
        for r in export_all(yaw, lugs, parts, refs, wave): print("  ", r)
