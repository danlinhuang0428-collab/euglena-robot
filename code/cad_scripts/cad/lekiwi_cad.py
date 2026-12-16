"""
LeKiwi Mini — 参数化 CAD（唯一数据源）
运行：python3 cad/lekiwi_cad.py   → 导出 stl/*.stl、docs/*.png，打印关键尺寸和碰撞检查
依赖：pip install numpy trimesh manifold3d matplotlib

坐标系：x 向前，y 向左，z 向上，z=0 为地面。
单个轮子的“局部坐标”：x = 沿舵机输出轴径向朝外，y = 切向，z = 上。
标注：[原版] = 从 LeKiwi 原版 STL 反推；[规格] = 规格书；[估计] = 需实测（见 docs/MEASURE.md）
"""
import math, os, sys
import numpy as np
from manifold3d import Manifold, set_circular_segments
import trimesh

set_circular_segments(96)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# ======================= 参数 =======================
FIT_TOL = 0.2          # 通用配合间隙
M3_CLR = 3.4           # M3 通孔
M3_PILOT = 2.8         # M3 自攻进 PLA 的底孔
M3_HEAD_D = 6.4        # M3 内六角头沉孔直径
M3_HEAD_H = 3.2        # 沉孔深度

# --- STS3215 舵机 ---
SERVO_L = 45.2         # 竖直方向长度 [规格]
SERVO_W = 24.7         # 切向宽度 [规格]
SERVO_H = 35.0         # 沿输出轴方向（径向）厚度 [规格]
SHAFT_OFFSET = 11.6    # 输出轴中心到较近端面 [估计] TODO MEASURE
HORN_H = 6.0           # 舵机壳端面 → 舵盘外表面 [估计] TODO MEASURE
HORN_D = 22.0          # 舵盘外径（只用于碰撞检查）[估计] TODO MEASURE
HORN_PCD = 14.0        # 舵盘 4 个螺丝孔的孔位圆 [原版 servo_wheel_hub.stl: 4×Ø3.5 @ r=7.0]
HORN_HOLE = 3.5        # [原版]
CENTER_HOLE = 7.0      # 中心通孔，螺丝刀穿过去拧舵盘中心螺丝 [原版 Ø7.0]

# --- MiJunHD 58mm 塑料全向轮，带 ID 6mm 夹紧六角联轴器（Amazon）---
# 原理：hub 里埋一颗 M6 外六角螺栓当“钢轴”，轮子自带的 Ø6 夹紧联轴器夹住它。
WHEEL_R = 29.0         # 58mm [商品图]
WHEEL_W = 27.5         # 轮体宽 [商品图 27.5mm] TODO MEASURE
COUPLING_OUT = 8.5     # 联轴器伸出轮体内侧面的长度 [商品图 36−27.5=8.5] TODO MEASURE
COUPLING_D = 20.0      # 联轴器外径 OD [商品图 ID6 → Ø20]
COUPLING_DEPTH = 11.8  # 联轴器轴孔深 h2 [商品图]
COUPLING_TORQUE = 5.1  # 联轴器最大夹紧扭矩 N·m [商品图]；STS3215 堵转 ≈ 2.9 N·m

# --- hub ---
HUB_T = 11.0           # hub 总厚
HUB_D = 28.0
M6_HEX_AF = 10.0       # M6 外六角螺栓头对边 [ISO 4017]
M6_HEAD_H = 4.0        # 螺栓头高
M6_CLR = 6.4
HEX_ROT = 15.0         # 六角孔旋转 15°，刚好避开 4 颗舵盘螺丝（间隙 ≈0.26mm）
HORN_SCREW_RECESS = 2.5  # 舵盘中心螺丝头的让位深度（Ø7）

# --- 布局 ---
RB = 9.0               # 舵机内端面到底盘中心
WALL = 2.5             # 电机座侧壁厚
FLOOR_T = 3.0          # 电机座底厚
PLATE_T = 3.0          # 底板 / 上层板厚
DECK_GAP = 10.0        # 舵机顶部到上层板底面的空隙（舵机线插头在顶部时要留空间）
WHEEL_PHI = [60.0, 180.0, -60.0]   # 左前 ID7, 后 ID8, 右前 ID9
SHELL_HOLES = 4        # 外壳固定孔数量（每块板）
BED = 220.0

# --- 电子（上层板）---
UNO_L, UNO_W = 68.6, 53.3
UNO_HOLES = [(13.97, 2.54), (15.24, 50.8), (66.04, 7.62), (66.04, 35.56)]   # UNO R3/R4 标准孔位
WS_L, WS_W = 42.0, 33.0            # Waveshare Bus Servo Adapter (A) [规格]
WS_HOLE_DX, WS_HOLE_DY = 37.0, 28.0  # 孔距 [估计，wiki 没写] TODO MEASURE
BOSS_STANDOFF_H = 5.0

# ======================= 推导量 =======================
SHAFT_Z = WHEEL_R
SERVO_Z0 = SHAFT_Z - SHAFT_OFFSET          # 舵机底面高度
SERVO_Z1 = SERVO_Z0 + SERVO_L
SERVO_X0 = RB
SERVO_X1 = RB + SERVO_H                    # 舵机输出面
HORN_X1 = SERVO_X1 + HORN_H
HUB_X1 = HORN_X1 + HUB_T                   # hub 外表面 = 联轴器端面
FLANGE_X1 = HUB_X1 + COUPLING_OUT          # = 轮体内侧面
R_WHEEL = FLANGE_X1 + WHEEL_W / 2          # 中心 → 轮子中线
OUTER_D = 2 * math.hypot(R_WHEEL + WHEEL_W / 2, WHEEL_R)
SLOT_HW = SERVO_W / 2 + FIT_TOL + 0.05     # 舵机槽半宽
MOUNT_HW = SLOT_HW + WALL
MOUNT_FLOOR_Z1 = SERVO_Z0
MOUNT_FLOOR_Z0 = SERVO_Z0 - FLOOR_T
PLATE_Z1 = MOUNT_FLOOR_Z0
PLATE_Z0 = PLATE_Z1 - PLATE_T
CLEARANCE = PLATE_Z0
WALL_X0 = RB + 3.0                         # 侧壁从这里开始（避免三个电机座在中心相撞）
WALL_X1 = SERVO_X1 + 1.5                   # 侧壁伸到舵机输出面外 1.5mm，做前挡
WING_X = RB + 24.0
WING_Y = MOUNT_HW + 4.5
LEG_R = 36.0
LEG_D = 10.0
LEG_PHI = [0.0, 120.0, -120.0]
DECK_Z0 = SERVO_Z1 + DECK_GAP
LEG_LEN = DECK_Z0 - PLATE_Z1
DECK_R = 62.0
HEX_Z0 = HORN_SCREW_RECESS                 # 六角孔从这里开始（hub 局部，0 = 贴舵盘面）
HEX_Z1 = HEX_Z0 + M6_HEAD_H + 0.3
M6_SHANK_NEEDED = (HUB_T - HEX_Z1) + COUPLING_DEPTH - 0.5   # 伸进联轴器的螺杆长度
HORN_SCREW_FLOOR = HUB_T - M3_HEAD_H                         # 舵盘螺丝头下面的料厚

def corner_r(x, y): return math.hypot(x, y)
PLATE_R = max(corner_r(WALL_X1, MOUNT_HW), corner_r(WING_X + 5, WING_Y + 3.5)) + 0.5

# ======================= 工具函数 =======================
def box(x0, x1, y0, y1, z0, z1):
    return Manifold.cube([x1 - x0, y1 - y0, z1 - z0]).translate([x0, y0, z0])

def cyl_z(d, h, x=0, y=0, z=0):
    return Manifold.cylinder(h, d / 2).translate([x, y, z])

def to_x(m):   # 把沿 +z 建的回转体转成沿 +x
    return m.rotate([0, 90, 0])

def rotz(m, deg): return m.rotate([0, 0, deg])

def to_trimesh(m):
    mesh = m.to_mesh()
    return trimesh.Trimesh(vertices=np.array(mesh.vert_properties)[:, :3], faces=np.array(mesh.tri_verts), process=True)

# ======================= 零件 =======================
def hex_prism(af, h, rot_deg, x=0, y=0, z=0):
    r = af / 2 / math.cos(math.pi / 6)
    return Manifold.cylinder(h, r, r, 6).rotate([0, 0, rot_deg - 30]).translate([x, y, z])

def hub58():
    """一体 hub：z=0 贴舵盘（打印时朝下），z=HUB_T 顶住轮子联轴器。
    内部：六角孔从底面开口，M6 螺栓头放进去（下方留 2.5mm 给舵盘中心螺丝头）→ M6 螺杆从顶面伸出插进联轴器。
    4 颗 M3 从顶面沉孔拧进舵盘，同时把螺栓头关在里面。"""
    m = cyl_z(HUB_D, HUB_T)
    m -= hex_prism(M6_HEX_AF + 2 * 0.1, HEX_Z1 + 1, HEX_ROT, z=-1)                     # M6 头六角孔：从贴舵盘面开口，螺栓从这里放进去；下面 2.5mm 给舵盘中心螺丝头让位
    m -= cyl_z(M6_CLR, HUB_T + 2, z=-1)                                               # M6 螺杆
    for i in range(4):
        a = math.radians(i * 90)
        x, y = HORN_PCD / 2 * math.cos(a), HORN_PCD / 2 * math.sin(a)
        m -= cyl_z(3.3, HUB_T + 2, x, y, -1)
        m -= cyl_z(M3_HEAD_D, M3_HEAD_H + 1, x, y, HUB_T - M3_HEAD_H)
    return m

def motor_mount():
    """U 形电机座（轮子局部坐标，世界高度）。舵机从上方放进去，后挡 + 前挡卡住，2 根扎带勒紧。"""
    m = box(WALL_X0, WALL_X1, -MOUNT_HW, MOUNT_HW, MOUNT_FLOOR_Z0, MOUNT_FLOOR_Z1)          # 底
    m += box(RB - 2.5, WALL_X0 + 0.01, -6, 6, MOUNT_FLOOR_Z0, MOUNT_FLOOR_Z1)                # 窄底（延伸到后挡）
    m += box(RB - 2.5, RB - FIT_TOL, -6, 6, MOUNT_FLOOR_Z0, SERVO_Z0 + 6)                   # 后挡（窄，避开相邻电机座）
    top = SERVO_Z1 - 2.0
    for s in (-1, 1):
        y0, y1 = sorted([s * SLOT_HW, s * MOUNT_HW])
        m += box(WALL_X0, WALL_X1, y0, y1, MOUNT_FLOOR_Z0, top)                              # 侧壁
        ly0, ly1 = sorted([s * (SERVO_W / 2 - 2.5), s * SLOT_HW])
        m += box(SERVO_X1 + FIT_TOL, WALL_X1, ly0, ly1, SHAFT_Z + HORN_D / 2 + 2, top)        # 前挡（在舵盘上方）
        m += box(WING_X - 5, WING_X + 5, s * MOUNT_HW if s > 0 else -(WING_Y + 3.5),
                 (WING_Y + 3.5) if s > 0 else -MOUNT_HW, MOUNT_FLOOR_Z0, MOUNT_FLOOR_Z1)     # 安装耳
        m -= cyl_z(M3_CLR, 20, WING_X, s * WING_Y, MOUNT_FLOOR_Z0 - 5)
        for zc in (SERVO_Z0 + 22, SERVO_Z0 + 38):                                            # 扎带槽（外侧浅槽）
            gy0, gy1 = sorted([s * (MOUNT_HW - 0.8), s * (MOUNT_HW + 1)])
            m -= box(WALL_X0 - 1, WALL_X1 + 1, gy0, gy1, zc - 2.5, zc + 2.5)
    return m

def place(m, phi):
    return rotz(m, phi)

def base_plate():
    m = cyl_z(2 * PLATE_R, PLATE_T, z=PLATE_Z0)
    m -= cyl_z(22, 20, z=PLATE_Z0 - 5)                       # 中心走线孔
    for phi in WHEEL_PHI:
        for s in (-1, 1):
            m -= place(cyl_z(M3_CLR, 20, WING_X, s * WING_Y, PLATE_Z0 - 5), phi)
    for phi in LEG_PHI:
        m -= place(cyl_z(M3_CLR, 20, LEG_R, 0, PLATE_Z0 - 5), phi)
    for phi in LEG_PHI:                                      # 外壳孔 ×3：在支柱外侧（两个电机座之间）
        m -= place(cyl_z(M3_CLR, 20, PLATE_R - 4.0, 0, PLATE_Z0 - 5), phi)
    return m

def leg():
    m = cyl_z(LEG_D, LEG_LEN)
    m -= cyl_z(M3_PILOT, 12, z=-1)
    m -= cyl_z(M3_PILOT, 12, z=LEG_LEN - 11)
    return m

def uno_xy():  # UNO 板在上层板上的位置（USB/DC 口朝后，板边齐上层板后缘内）
    return -50.0, -UNO_W / 2

def ws_xy():   # Waveshare 板（长边沿 y）
    return 22.0, -WS_L / 2

def top_deck():
    z0 = DECK_Z0
    m = cyl_z(2 * DECK_R, PLATE_T, z=z0)
    m -= cyl_z(20, 20, z=z0 - 5)                             # 中心走线孔（舵机线）
    for phi in LEG_PHI:
        m -= place(cyl_z(M3_CLR, 20, LEG_R, 0, z0 - 5), phi)
    zt = z0 + PLATE_T
    ux, uy = uno_xy()
    for hx, hy in UNO_HOLES:                                 # UNO 支柱（M3 自攻）
        m += cyl_z(6.5, BOSS_STANDOFF_H, ux + hx, uy + hy, zt - 0.01)
        m -= cyl_z(M3_PILOT, 20, ux + hx, uy + hy, zt - 4)
    wx, wy = ws_xy()
    cx, cy = wx + WS_W / 2, wy + WS_L / 2
    for sx in (-1, 1):
        for sy in (-1, 1):                                   # Waveshare 支柱（M2.5 自攻）
            x, y = cx + sx * WS_HOLE_DY / 2, cy + sy * WS_HOLE_DX / 2
            m += cyl_z(5.5, BOSS_STANDOFF_H, x, y, zt - 0.01)
            m -= cyl_z(2.2, 20, x, y, zt - 4)
    for i in range(SHELL_HOLES):
        phi = 45 + i * 360 / SHELL_HOLES
        m -= place(cyl_z(M3_CLR, 20, DECK_R - 4.5, 0, z0 - 5), phi)
    for phi in (90, -90):                                    # 两侧扎带孔（理线 / 绑充电宝）
        for dx in (-6, 6):
            m -= place(box(DECK_R - 14 - 2, DECK_R - 14 + 2, dx - 1.5, dx + 1.5, z0 - 5, z0 + 20), phi)
    return m

# ======================= 简化参考模型（只用于碰撞检查/预览）=======================
def servo_dummy():
    m = box(SERVO_X0, SERVO_X1, -SERVO_W / 2, SERVO_W / 2, SERVO_Z0, SERVO_Z1)
    m += to_x(cyl_z(HORN_D, HORN_H)).translate([SERVO_X1, 0, SHAFT_Z])
    return m

def wheel_dummy():
    m = cyl_z(2 * WHEEL_R, WHEEL_W)                                      # 轮体
    m += cyl_z(COUPLING_D, COUPLING_OUT + 0.01, z=-COUPLING_OUT)          # 伸出的联轴器
    m -= cyl_z(6.0, WHEEL_W + COUPLING_OUT + 2, z=-COUPLING_OUT - 1)      # Ø6 轴孔
    return to_x(m).translate([FLANGE_X1, 0, SHAFT_Z])

def hub_world():
    return to_x(hub58()).translate([HORN_X1, 0, SHAFT_Z])

# ======================= 主程序 =======================
def assembly_parts():
    parts = {}
    for phi, wid in zip(WHEEL_PHI, (7, 8, 9)):
        parts[f"mount_{wid}"] = place(motor_mount(), phi)
        parts[f"servo_{wid}"] = place(servo_dummy(), phi)
        parts[f"hub_{wid}"] = place(hub_world(), phi)
        parts[f"wheel_{wid}"] = place(wheel_dummy(), phi)
    parts["base_plate"] = base_plate()
    for i, phi in enumerate(LEG_PHI):
        parts[f"leg_{i}"] = place(leg().translate([LEG_R, 0, PLATE_Z1]), phi)
    parts["top_deck"] = top_deck()
    return parts

def collision_check(parts, tol=0.05):
    names = list(parts)
    hits = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            v = (parts[names[i]] ^ parts[names[j]]).volume()
            if v > tol:
                hits.append((names[i], names[j], v))
    return hits

def export(m, name):
    p = os.path.join(ROOT, "stl", name + ".stl")
    t = to_trimesh(m)
    t.export(p)
    ext = t.extents
    return p, ext

def render(parts, path, elev, azim, title):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    colors = {"mount": "#4C78A8", "servo": "#333333", "hub": "#F58518",
              "wheel": "#9D9D9D", "base": "#72B7B2", "leg": "#54A24B", "top": "#B279A2"}
    fig = plt.figure(figsize=(7, 7)); ax = fig.add_subplot(111, projection="3d")
    for n, m in parts.items():
        t = to_trimesh(m)
        pc = Poly3DCollection(t.vertices[t.faces], alpha=0.9 if not n.startswith("wheel") else 0.45,
                              facecolor=colors[n.split("_")[0]], edgecolor="none")
        ax.add_collection3d(pc)
    L = 90
    ax.set_xlim(-L, L); ax.set_ylim(-L, L); ax.set_zlim(-10, 2 * L - 10)
    ax.set_box_aspect((1, 1, 1)); ax.view_init(elev=elev, azim=azim); ax.set_title(title)
    ax.set_xlabel("x (front)"); ax.set_ylabel("y (left)")
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close(fig)

def main():
    os.makedirs(os.path.join(ROOT, "stl"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "docs"), exist_ok=True)
    print("==== 关键尺寸 ====")
    print(f"R_WHEEL (中心→轮中线)  = {R_WHEEL:.1f} mm   → 固件 BASE_R = {R_WHEEL/1000:.4f}")
    print(f"整体外轮廓直径          = {OUTER_D:.1f} mm")
    print(f"底板直径                = {2*PLATE_R:.1f} mm")
    print(f"上层板直径              = {2*DECK_R:.1f} mm")
    print(f"离地间隙（底板底面）    = {CLEARANCE:.1f} mm")
    print(f"舵机底/顶高度           = {SERVO_Z0:.1f} / {SERVO_Z1:.1f} mm")
    print(f"上层板底面高度          = {DECK_Z0:.1f} mm，支柱长度 = {LEG_LEN:.1f} mm")
    print(f"M6 螺栓（外六角，全牙/半牙都行）螺杆 ≥ {HUB_T-HEX_Z1:.1f}+伸进联轴器 → 买 M6×16（伸出 hub {16-(HUB_T-HEX_Z1):.1f} mm，联轴器孔深 {COUPLING_DEPTH}）")
    print(f"舵盘 M3 螺丝            = hub 料厚 {HORN_SCREW_FLOOR:.1f} mm + 拧进舵盘 3–4 mm → M3×12")
    print(f"联轴器夹紧扭矩 {COUPLING_TORQUE} N·m ≥ 舵机堵转 ≈2.9 N·m : OK")
    assert CLEARANCE >= 5, "离地间隙不够"
    # 中心处电机座互相碰撞的理论检查
    need = MOUNT_HW * math.tan(math.radians(30))
    print(f"侧壁起点 {WALL_X0:.1f} mm ≥ 防碰撞下限 {need:.1f} mm : {'OK' if WALL_X0 >= need else '撞'}")

    out = {
        "hub58": hub58(),
        "motor_mount": motor_mount().translate([0, 0, -MOUNT_FLOOR_Z0]),
        "base_plate": base_plate().translate([0, 0, -PLATE_Z0]),
        "leg": leg(),
        "top_deck": top_deck().translate([0, 0, -DECK_Z0]),
    }
    print("==== 导出 STL ====")
    for n, m in out.items():
        p, ext = export(m, n)
        fits = ext[0] <= BED and ext[1] <= BED
        print(f"{n:12s} {ext[0]:6.1f} × {ext[1]:6.1f} × {ext[2]:6.1f} mm  {'OK 打印床' if fits else '放不下!'}  genus={m.genus()}")

    print("==== 碰撞检查 ====")
    parts = assembly_parts()
    hits = collision_check(parts)
    if hits:
        for a, b, v in hits: print(f"  干涉: {a} × {b}  {v:.2f} mm³")
    else:
        print("  零干涉")
    # 单独检查：转动的法兰/轮子 与 底板
    if "--no-render" not in sys.argv:
        render(parts, os.path.join(ROOT, "docs", "view_iso.png"), 25, -60, "isometric")
        render(parts, os.path.join(ROOT, "docs", "view_top.png"), 90, -90, "top")
        render(parts, os.path.join(ROOT, "docs", "view_side.png"), 0, -90, "side")
        print("预览图已导出到 docs/")
    return hits

if __name__ == "__main__":
    main()
