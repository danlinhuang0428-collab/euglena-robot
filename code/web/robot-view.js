// robot-view.js — 物理互动：机器人前视摄像头
//   张开手掌（停 1 秒）→ 转向手 + 往前开
//   握拳（停 1 秒）→ 朝「离开拳头」的方向后退，车头仍然对着拳头（2026-11-12 从 robot-fist 测试版合并）
// 只要在动，裙边（波浪环电机）就全速转。
//
// 键盘：空格 / 点 START 开始·暂停 · C 换摄像头 · R 连机器人 · O 把当前位置当作起点
//       V 画面转 180°（摄像头装反时用）· D 显示按键说明 · 方向键 手动开（↑↓ 前后，←→ 转）

import { RobotLink, STATUS_TEXT } from "./robot.js";
import { CamPicker } from "./cams.js";

// ======== 可调参数 ========
const P = {
  HFOV: 62.2,      // 前视摄像头水平视场角（度），Arducam B0196
  VMAX: 0.05,      // 最快前进速度 m/s（硬件上限 0.13；拖着线，慢一点）
  ACCEL: 1.2,      // 前进速度要多少秒才加到最快（慢慢起步，不会猛冲）
  HOLD_MS: 1000,   // 手掌要连续出现 1 秒，车才开始动（转 + 走）；之后转向很快，前进慢
  KW: 3.2,         // 转向灵敏度：手偏 10° → 转速 32°/s
  WMAX: 100,       // 最快转速 deg/s
  NEAR: 0.55,      // 手掌大小（手腕→中指根 / 画面宽）到这么大就停 ≈ 手离镜头 10cm（左下角 PALM xx% 就是这个数）
  SLOW: 0.12,      // 离 NEAR 还差这么多时开始减速（只在最后一小段减速）
  ALIGN: 0.8,      // 手偏得越多，前进越慢（弧度）；最少保留 ALIGN_MIN 的前进速度
  ALIGN_MIN: 0.3,  // 手偏得多时先转过去，再往前走
  LEASH: 0.8,      // 离起点超过 0.8m 就不再往外开（拖着线，别把线拽掉）
  RING: 255,       // 裙边电机：在动 = 全速
  RING_HOLD: 700,  // 停下后裙边再多转 0.7 秒，避免一开一关
  LOSE_MS: 300,    // 手消失 0.3 秒才算真的没了
  MANUAL_V: 0.10, MANUAL_W: 60,
  // ---- 握拳 = 后退 ----
  VBACK: 0.05,     // 后退速度 m/s
  FIST_FAR: 0.10,  // 拳头小到这么小（≈ 离车 60cm 以上）就算「够远了」，停下
};

const MP_VER = "0.10.14";
const MP_URL = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VER}/vision_bundle.mjs`;
const MP_WASM = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VER}/wasm`;
const MP_MODEL = "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task";

const $ = (s) => document.querySelector(s);
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const DEG = 180 / Math.PI;
const video = $("#cam"), canvas = $("#scene"), ctx = canvas.getContext("2d");
const actEl = $("#act"), infoEl = $("#info");

/* ---------- camera ---------- */
const cams = new CamPicker(video, "cam.robotFront", "usb");
let camLive = false, rot180 = false, camFlash = 0;
try { rot180 = localStorage.getItem("cam.robotFront.rot180") === "1"; } catch {}
video.style.transform = rot180 ? "rotate(180deg)" : "";

async function startCamera() {
  try {
    await cams.start();
    camLive = true;
    video.classList.add("live");
    showCam();
  } catch (e) {
    console.warn(e);
    $("#dot").className = "dot off";
    $("#camState").textContent = "NO CAMERA";
  }
}
async function switchCamera() {
  try { await cams.next(); lastVideoTime = -1; } catch (e) { console.warn(e); }
  showCam();
}
// 用的是电脑自带 / iPhone 摄像头 → 橙点 + 提示（机器人会去追你在电脑前的手，而不是车前面的手）
function showCam() {
  const laptop = cams.isBuiltIn();
  $("#dot").className = "dot " + (laptop ? "off" : "live");
  $("#camState").textContent = cams.short() + (laptop ? " · LAPTOP CAM" : "");
}
$("#camBtn").addEventListener("click", switchCamera);

/* ---------- robot ---------- */
const robot = new RobotLink({
  onStatus: (s, r) => {
    $("#robotState").textContent = STATUS_TEXT[s] + (s === "linked" && r.fwVersion ? " · " + r.fwVersion : "");
    $("#robotDot").className = "dot " + (s === "linked" ? "live" : ["idle", "off", "elsewhere"].includes(s) ? "" : "off");
    $("#startBtn").textContent = r.running ? "❚❚  PAUSE" : "▶  START";
    document.body.classList.toggle("running", r.running);
  },
});
$("#robotBtn").addEventListener("click", () => robot.connect());
// 开始 / 暂停：开始 = 这个页面开始检测手 + 接管机器人（另一个网页会自动暂停）
$("#startBtn").addEventListener("click", () => robot.setRunning(!robot.running));

/* ---------- hand model ---------- */
let recognizer = null, lastVideoTime = -1;
async function startVision() {
  try {
    const { FilesetResolver, GestureRecognizer } = await import(MP_URL);
    const files = await FilesetResolver.forVisionTasks(MP_WASM);
    const opts = (delegate) => ({
      baseOptions: { modelAssetPath: MP_MODEL, delegate },
      runningMode: "VIDEO", numHands: 2,
      minHandDetectionConfidence: 0.5, minHandPresenceConfidence: 0.5, minTrackingConfidence: 0.5,
    });
    try { recognizer = await GestureRecognizer.createFromOptions(files, opts("GPU")); }
    catch { recognizer = await GestureRecognizer.createFromOptions(files, opts("CPU")); }
  } catch (e) {
    console.warn(e);
    actEl.textContent = "HAND MODEL UNAVAILABLE";
  }
}

function fingersOpen(lm) {
  const d = (a, b) => Math.hypot(lm[a].x - lm[b].x, lm[a].y - lm[b].y);
  let n = 0;
  for (const [tip, pip] of [[8, 6], [12, 10], [16, 14], [20, 18]]) if (d(tip, 0) > d(pip, 0) * 1.12) n++;
  return n;
}

// 结果：所有手 + 最大的那只张开的手掌（x、y 是 0–1 的画面坐标，已按「机器人的左右」处理）
let hands = [], palm = null, palmSeen = 0, palmFrames = 0;
function detect(now) {
  if (!recognizer || !camLive || video.readyState < 2 || video.currentTime === lastVideoTime) return;
  lastVideoTime = video.currentTime;
  let res;
  try { res = recognizer.recognizeForVideo(video, now); } catch { return; }
  const vw = video.videoWidth || 1280, vh = video.videoHeight || 720;
  hands = [];
  (res.landmarks || []).forEach((lm, i) => {
    const g = res.gestures?.[i]?.[0];
    // kind: "palm" 张开 / "fist" 握拳 / null 别的手势
    let kind = null;
    if (g && g.score > 0.45 && g.categoryName === "Open_Palm") kind = "palm";
    else if (g && g.score > 0.45 && g.categoryName === "Closed_Fist") kind = "fist";
    else if (!g || g.categoryName === "None" || g.score <= 0.45) {
      const n = fingersOpen(lm);
      kind = n >= 4 ? "palm" : n === 0 ? "fist" : null;
    }
    const fx = (x) => (rot180 ? 1 - x : x), fy = (y) => (rot180 ? 1 - y : y);
    const idx = [0, 5, 9, 13, 17];
    const cx = fx(idx.reduce((a, k) => a + lm[k].x, 0) / 5), cy = fy(idx.reduce((a, k) => a + lm[k].y, 0) / 5);
    const xs = lm.map((p) => fx(p.x)), ys = lm.map((p) => fy(p.y));
    // 手掌大小：手腕 → 中指根，按画面宽度归一（比外框稳定，不受手指张合影响）
    const size = Math.hypot((lm[9].x - lm[0].x) * vw, (lm[9].y - lm[0].y) * vh) / vw;
    hands.push({ x: cx, y: cy, size, kind, box: [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)] });
  });
  const best = hands.filter((h) => h.kind).sort((a, b) => b.size - a.size)[0];
  if (best) {
    if (palm && palm.kind !== best.kind) { palm = null; palmFrames = 0; }   // 张开 ↔ 握拳 换了：重新算
    palmFrames++;
    if (palmFrames >= 2) {                 // 连续 2 帧才算，防止误判
      if (palm) { palm.x += (best.x - palm.x) * 0.5; palm.size += (best.size - palm.size) * 0.4; palm.box = best.box; palm.y = best.y; }
      else palm = { ...best };
      palmSeen = now;
    }
  } else palmFrames = 0;
}

/* ---------- input: keys + mouse fallback ---------- */
const held = new Set();
let mouse = null;
addEventListener("keydown", (e) => {
  const k = e.key.toLowerCase();
  if (k.startsWith("arrow")) { e.preventDefault(); held.add(k); if (!robot.linked) robot.claimPort(); }   // 方向键：暂停时也能开，用来检查车能不能动
  if (e.repeat) return;
  if (k === "c") switchCamera();
  if (k === "r") robot.connect();
  if (k === "o") robot.resetPose();
  if (k === "h") document.body.classList.toggle("hud-off");
  if (k === "d") { const on = document.body.classList.toggle("debug"); robot.sim = on && !robot.linked; }
  if (k === "v") {
    rot180 = !rot180;
    video.style.transform = rot180 ? "rotate(180deg)" : "";
    try { localStorage.setItem("cam.robotFront.rot180", rot180 ? "1" : "0"); } catch {}
  }
  if (e.code === "Space") { e.preventDefault(); robot.setRunning(!robot.running); }
});
addEventListener("keyup", (e) => held.delete(e.key.toLowerCase()));
addEventListener("blur", () => held.clear());
// 没有摄像头时的测试：按住鼠标左键 = 假手掌，右键 = 假拳头（按住 Shift = 手很近）
addEventListener("pointerdown", (e) => { if (!e.target.closest?.(".clickable")) mouse = { x: e.clientX, y: e.clientY, near: e.shiftKey, fist: e.button === 2 }; });
addEventListener("contextmenu", (e) => e.preventDefault());
addEventListener("pointermove", (e) => { if (mouse) { mouse.x = e.clientX; mouse.y = e.clientY; mouse.near = e.shiftKey; } });
addEventListener("pointerup", () => { mouse = null; });

/* ---------- layout: where the video sits on screen (object-fit: contain) ---------- */
let W = 0, H = 0, DPR = 1;
function resize() {
  DPR = Math.min(devicePixelRatio || 1, 2);
  W = innerWidth; H = innerHeight;
  canvas.width = Math.round(W * DPR); canvas.height = Math.round(H * DPR);
}
addEventListener("resize", resize);
resize();
function videoRect() {
  const vw = video.videoWidth || 1280, vh = video.videoHeight || 720;
  const s = Math.min(W / vw, H / vh);
  return { x: (W - vw * s) / 2, y: (H - vh * s) / 2, w: vw * s, h: vh * s };
}

/* ---------- decide + drive ---------- */
let ringUntil = 0, palmSince = 0, holdKind = null, spNow = 0, lastCtl = performance.now();
function control(now) {
  const dt = Math.min(0.1, (now - lastCtl) / 1000); lastCtl = now;
  const r = videoRect();
  let target = null;
  if (mouse) target = { x: clamp((mouse.x - r.x) / r.w, 0, 1), y: clamp((mouse.y - r.y) / r.h, 0, 1), size: mouse.near ? 0.6 : 0.2, box: null, fake: true, kind: mouse.fist ? "fist" : "palm" };
  else if (palm && now - palmSeen < P.LOSE_MS) target = palm;
  else palm = null;
  if (!robot.running) target = null;                 // 暂停：不跟手
  if (!target || target.kind !== holdKind) { palmSince = 0; holdKind = target ? target.kind : null; }   // 换手势 = 重新等 1 秒
  if (target && !palmSince) palmSince = now;
  const hold = target ? clamp((now - palmSince) / P.HOLD_MS, 0, 1) : 0;   // 0 → 1：手放够久了

  let vx = 0, vy = 0, wz = 0, state = "SHOW PALM OR FIST", bearing = 0;
  const p = robot.pose;
  const manual = held.size > 0;

  if (manual) {
    vx = (held.has("arrowup") ? P.MANUAL_V : 0) - (held.has("arrowdown") ? P.MANUAL_V : 0);
    wz = (held.has("arrowleft") ? P.MANUAL_W : 0) - (held.has("arrowright") ? P.MANUAL_W : 0);
    state = "MANUAL";
  } else if (target && target.kind === "fist") {
    // ---- 握拳：朝离开拳头的方向退（全向轮可以斜着退），车头继续对着拳头 ----
    const half = Math.tan((P.HFOV / 2) / DEG);
    bearing = -Math.atan((target.x - 0.5) * 2 * half);
    const far = target.size <= P.FIST_FAR;
    wz = hold < 1 ? 0 : clamp(P.KW * bearing * DEG, -P.WMAX, P.WMAX);
    if (hold >= 1 && !far) { vx = -P.VBACK * Math.cos(bearing); vy = -P.VBACK * Math.sin(bearing); }
    if (hold < 1) state = `HOLD YOUR FIST · ${Math.round(hold * 100)}%`;
    else if (far) { state = "FIST · FAR ENOUGH"; if (Math.abs(bearing) < 0.06) wz = 0; }
    else state = "FIST · BACK AWAY ↓";
  } else if (target) {
    // 手在画面里的位置 → 相对车头的角度（左为正）
    const half = Math.tan((P.HFOV / 2) / DEG);
    bearing = -Math.atan((target.x - 0.5) * 2 * half);
    const near = clamp((P.NEAR - target.size) / P.SLOW, 0, 1);       // 1 = 还远，0 = 到了
    const align = clamp(1 - Math.abs(bearing) / P.ALIGN, P.ALIGN_MIN, 1);
    wz = hold < 1 ? 0 : clamp(P.KW * bearing * DEG, -P.WMAX, P.WMAX);   // 手放够 1 秒才动；动起来以后转向很快
    vx = hold < 1 ? 0 : P.VMAX * near * align;
    if (hold < 1) state = `HOLD YOUR PALM · ${Math.round(hold * 100)}%`;
    else if (near === 0) { state = "ARRIVED"; if (Math.abs(bearing) < 0.06) wz = 0; }
    else state = Math.abs(bearing) > 0.15 ? (bearing > 0 ? "← TURN + APPROACH" : "TURN + APPROACH →") : "APPROACH ↑";
  }
  // 拴绳：离起点太远，而且这一步是往更远的地方走（前进或后退都算）→ 不再走，只转
  if (!manual && target) {
    const dist = Math.hypot(p.x, p.y), c = Math.cos(p.th), sn = Math.sin(p.th);
    const wx = c * vx - sn * vy, wy = sn * vx + c * vy;          // 车的速度换成「地面」方向
    if (dist > P.LEASH && wx * p.x + wy * p.y > 0) { vx = 0; vy = 0; state = "TOO FAR · PRESS O AT START"; }
  }

  // 走的速度慢慢加上去、马上能减下来（转向不做平滑，保持灵敏）
  if (!manual) {
    const want = Math.hypot(vx, vy), top = Math.max(P.VMAX, P.VBACK);
    spNow = want > spNow ? Math.min(want, spNow + (top / P.ACCEL) * dt) : want;
    const k = want > 0 ? spNow / want : 0;
    vx *= k; vy *= k;
  }
  const moving = Math.abs(vx) > 0.005 || Math.abs(vy) > 0.005 || Math.abs(wz) > 3;
  if (moving) ringUntil = now + P.RING_HOLD;
  const ring = now < ringUntil ? P.RING : 0;
  robot.drive(vx, vy, wz, ring);

  if (!robot.running && !manual) state = "PAUSED · PRESS START";
  else if (robot.status !== "linked") state += " · ROBOT NOT LINKED";   // 画面在判断，但命令没发到车上
  else if (!recognizer && !manual && !target) state = camLive ? "LOADING HAND MODEL" : "NO CAMERA";
  actEl.textContent = state;
  const s = robot.sent;
  infoEl.textContent = target
    ? `${target.kind === "fist" ? "FIST" : "PALM"} ${(target.size * 100).toFixed(0)}% · ${(bearing * DEG).toFixed(0)}° · ${s.vx.toFixed(2)}/${s.vy.toFixed(2)} M/S · ${s.wz.toFixed(0)}°/S · SKIRT ${s.ring ? "ON" : "OFF"}`
    : `FROM START ${(Math.hypot(p.x, p.y) * 100).toFixed(0)} CM · SKIRT ${s.ring ? "ON" : "OFF"}`;
  return { target, bearing, r };
}

/* ---------- draw ---------- */
function draw({ target, r }) {
  ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
  ctx.clearRect(0, 0, W, H);
  // centre line = straight ahead
  ctx.save();
  ctx.setLineDash([2, 6]); ctx.strokeStyle = "rgba(255,255,255,.45)"; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(r.x + r.w / 2, r.y); ctx.lineTo(r.x + r.w / 2, r.y + r.h); ctx.stroke();
  ctx.restore();
  const X = (x) => r.x + x * r.w, Y = (y) => r.y + y * r.h;
  // every hand: thin white box; the chosen palm: lime corners + tether to the robot's nose
  for (const h of hands) {
    if (target && !target.fake && h.box === target.box) continue;
    const [a, b, c, d] = h.box;
    ctx.strokeStyle = "rgba(255,255,255,.35)"; ctx.lineWidth = 1;
    ctx.strokeRect(X(a), Y(b), X(c) - X(a), Y(d) - Y(b));
  }
  if (target) {
    const half = target.box ? Math.max((X(target.box[2]) - X(target.box[0])) / 2, (Y(target.box[3]) - Y(target.box[1])) / 2) : 26;
    const x = X(target.x), y = Y(target.y);
    ctx.save();
    ctx.setLineDash([2, 5]); ctx.strokeStyle = "rgba(255,255,255,.7)"; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(r.x + r.w / 2, r.y + r.h); ctx.lineTo(x, y); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = "rgba(255,255,255,.1)"; ctx.fillRect(x - half, y - half, half * 2, half * 2);
    ctx.fillStyle = target.kind === "fist" ? "#ff4a3d" : "#d2f53c";   // 拳头 = 红，手掌 = 柠檬绿
    for (const [dx, dy] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) ctx.fillRect(x + dx * half - 2, y + dy * half - 2, 4, 4);
    ctx.restore();
  }
}

function frame(now) {
  if (robot.running) detect(now);
  else { hands = []; palm = null; palmFrames = 0; }
  draw(control(now));
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
startCamera().then(() => { if (camLive) startVision(); });
