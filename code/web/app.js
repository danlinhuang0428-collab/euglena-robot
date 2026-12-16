// Euglena Phototaxis — webcam + hand gesture interactive dish
// Open palm  -> blue light (euglena swims toward it)
// Fist       -> red light  (euglena turns and swims away)
// + robot sync: the real robot (LeKiwi Mini) mirrors the euglena's position in the dish and its heading

import { RobotLink, STATUS_TEXT } from "./robot.js";
import { CamPicker } from "./cams.js";

const TAU = Math.PI * 2;
const MP_VER = "0.10.14";
const MP_URL = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VER}/vision_bundle.mjs`;
const MP_WASM = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VER}/wasm`;
const MP_MODEL = "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task";

const $ = (s) => document.querySelector(s);
const canvas = $("#scene");
const ctx = canvas.getContext("2d");
const video = $("#cam");

const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const lerp = (a, b, t) => a + (b - a) * t;
const angDiff = (a, b) => Math.atan2(Math.sin(b - a), Math.cos(b - a));
function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/* ------------------------------------------------------------------ */
/* layout                                                              */
/* ------------------------------------------------------------------ */
let W = 0, H = 0, DPR = 1, CX = 0, CY = 0, R = 200;
function resize() {
  DPR = Math.min(window.devicePixelRatio || 1, 2);
  W = window.innerWidth; H = window.innerHeight;
  canvas.width = Math.round(W * DPR); canvas.height = Math.round(H * DPR);
  CX = W / 2; CY = H / 2;
  R = Math.min(W, H) * (W < 720 ? 0.4 : 0.34);
  document.documentElement.style.setProperty("--r", R + "px");
  particles.forEach((p) => p.wrap(true));
}

/* ------------------------------------------------------------------ */
/* chloroplast sprites (pre-rendered, mottled, DIC-rimmed)            */
/* ------------------------------------------------------------------ */
function makeChloroplastSprite(seed) {
  const r = mulberry32(seed);
  const w = 168, h = 96;
  const c = document.createElement("canvas"); c.width = w; c.height = h;
  const g = c.getContext("2d");
  const rx = w / 2 - 6, ry = h / 2 - 6;
  g.save();
  g.beginPath(); g.ellipse(w / 2, h / 2, rx, ry, 0, 0, TAU); g.clip();
  const grd = g.createRadialGradient(w * 0.44, h * 0.38, 4, w / 2, h / 2, rx);
  grd.addColorStop(0, "rgb(172,214,80)");
  grd.addColorStop(0.6, "rgb(124,178,42)");
  grd.addColorStop(1, "rgb(86,138,24)");
  g.fillStyle = grd; g.fillRect(0, 0, w, h);
  for (let i = 0; i < 70; i++) {
    const x = r() * w, y = r() * h, s = 3 + r() * 10;
    g.fillStyle = r() < 0.55 ? `rgba(54,100,12,${0.14 + r() * 0.24})` : `rgba(200,238,124,${0.12 + r() * 0.24})`;
    g.beginPath(); g.ellipse(x, y, s, s * (0.45 + r() * 0.6), r() * TAU, 0, TAU); g.fill();
  }
  g.lineCap = "round";
  for (let i = 0; i < 10; i++) {
    g.strokeStyle = `rgba(48,92,10,${0.22 + r() * 0.26})`;
    g.lineWidth = 1.6 + r() * 2.8;
    g.beginPath();
    let x = w * 0.15 + r() * w * 0.7, y = h * 0.15 + r() * h * 0.7;
    g.moveTo(x, y);
    for (let k = 0; k < 3; k++) {
      const nx = x + (r() - 0.5) * 46, ny = y + (r() - 0.5) * 30;
      g.quadraticCurveTo(x + (r() - 0.5) * 34, y + (r() - 0.5) * 34, nx, ny);
      x = nx; y = ny;
    }
    g.stroke();
  }
  g.restore();
  g.lineWidth = 2.4;
  g.strokeStyle = "rgba(228,252,186,0.75)";
  g.beginPath(); g.ellipse(w / 2 - 1, h / 2 - 1.2, rx, ry, 0, Math.PI * 0.85, Math.PI * 1.95); g.stroke();
  g.strokeStyle = "rgba(36,74,8,0.6)";
  g.beginPath(); g.ellipse(w / 2 + 1, h / 2 + 1.2, rx, ry, 0, -Math.PI * 0.15, Math.PI * 0.85); g.stroke();
  return c;
}
const CHLORO = [11, 23, 37, 41, 59, 67].map(makeChloroplastSprite);

/* ------------------------------------------------------------------ */
/* the euglena                                                         */
/* ------------------------------------------------------------------ */
function bodyProfile(u) {
  // u: 0 = anterior (blunt, rounded) ... 1 = posterior (pointed tail)
  // plump spindle: broad rounded front, widest ~40% back, tapering to a
  // narrower but still rounded (blunt) posterior end — exponent < 1 rounds both tips
  const base = Math.pow(Math.max(0, Math.sin(Math.PI * Math.pow(u, 0.85))), 0.5);
  const sm = clamp((u - 0.4) / 0.6, 0, 1);
  const taper = 1 - 0.28 * sm * sm * (3 - 2 * sm);
  return base * taper;
}

class Euglena {
  constructor() {
    const r = mulberry32(2024);
    this.heading = -Math.PI * 0.3;
    this.targetHeading = this.heading;
    this.omega = 0; this.speed = 0.3;
    this.px = 0; this.py = 0;            // offset from dish centre (px)
    this.rot = 0;                         // spin about long axis
    this.t = 0; this.flinch = 0; this.wanderT = 1.5;
    this.metAmp = 0.15; this.bend = 0;
    // flagellum state: beat phase + occasional coiling episodes
    this.fPhase = 0; this.coil = 0; this.coilTarget = 0; this.coilSign = 1; this.coilTimer = 3;
    this.dispHeading = this.heading;
    this.N = 72;
    this.cx = new Float32Array(this.N); this.cy = new Float32Array(this.N);
    this.nx = new Float32Array(this.N); this.ny = new Float32Array(this.N);
    this.hwT = new Float32Array(this.N); this.hwB = new Float32Array(this.N);

    this.chloro = [];
    const nC = 22;
    for (let i = 0; i < nC; i++) {
      this.chloro.push({
        u: 0.14 + (i + r() * 0.9) / nC * 0.74,
        phi: r() * TAU, r: 0.15 + r() * 0.55,
        len: 0.14 + r() * 0.05, ratio: 0.5 + r() * 0.14,
        psi: (r() - 0.5) * 0.9, spr: Math.floor(r() * CHLORO.length),
      });
    }
    this.gran = [];
    for (let i = 0; i < 150; i++) {
      this.gran.push({ u: 0.05 + r() * 0.92, phi: r() * TAU, r: Math.sqrt(r()) * 0.88, s: 0.005 + r() * 0.011, green: r() < 0.35 });
    }
    this.param = [];
    for (let i = 0; i < 5; i++) this.param.push({ u: 0.32 + r() * 0.55, phi: r() * TAU, r: r() * 0.6, s: 0.025 + r() * 0.02, psi: r() * 0.8 });
    this.nucleus = { u: 0.5, phi: 1.2, r: 0.18 };
    this.eye = { u: 0.085, phi: -0.9, r: 0.5 };
  }

  update(dt, steer) {
    this.t += dt;
    const mag = Math.hypot(steer.x, steer.y);
    const has = mag > 0.12;
    if (has) this.targetHeading = Math.atan2(steer.y, steer.x);
    else {
      this.wanderT -= dt;
      if (this.wanderT <= 0) {
        this.targetHeading = this.heading + (Math.random() - 0.5) * 2.4;
        this.wanderT = 1.4 + Math.random() * 2.4;
      }
    }
    if (steer.redOnset) this.flinch = 1;
    this.flinch = Math.max(0, this.flinch - dt * 1.1);

    const diff = angDiff(this.heading, this.targetHeading);
    const k = has ? 11 : 2.6;
    this.omega += (diff * k - this.omega * 4.2) * dt;
    this.omega = clamp(this.omega, -4.2, 4.2);
    this.heading += this.omega * dt;

    const targetSpeed = (has ? 0.85 + 0.65 * Math.min(1, mag) : 0.45) * (1 - 0.8 * this.flinch);
    this.speed += (targetSpeed - this.speed) * Math.min(1, dt * 2.6);

    const vx = Math.cos(this.heading) * this.speed, vy = Math.sin(this.heading) * this.speed;
    const pull = Math.min(1, dt * 0.9);
    this.px += (vx * R * 0.16 - this.px) * pull;
    this.py += (vy * R * 0.16 - this.py) * pull;

    this.rot += dt * (1.2 + this.speed * 2.0);
    // euglenoid "metaboly": stronger when slow / shocked, calmer when cruising
    const targetAmp = 0.15 + 0.13 * (1 - clamp(this.speed, 0, 1)) + 0.32 * this.flinch;
    this.metAmp += (targetAmp - this.metAmp) * Math.min(1, dt * 2);
    this.bend += (clamp(this.omega * 0.18, -0.35, 0.35) - this.bend) * Math.min(1, dt * 4);
    // flagellum: beat faster when swimming hard; every few seconds it curls up
    this.coilTimer -= dt;
    if (this.coilTimer <= 0) {
      if (this.coilTarget === 0) {
        this.coilTarget = 0.7 + Math.random() * 0.3;
        this.coilSign = Math.random() < 0.5 ? -1 : 1;
        this.coilTimer = 1.0 + Math.random() * 1.6;
      } else {
        this.coilTarget = 0;
        this.coilTimer = 2.5 + Math.random() * 4.5;
      }
    }
    if (steer.redOnset) { this.coilTarget = 1; this.coilSign = -this.coilSign; this.coilTimer = 0.9; }
    this.coil += (this.coilTarget - this.coil) * Math.min(1, dt * 3);
    this.fPhase += dt * (1.9 + this.speed * 1.8) * (1 - 0.45 * this.coil);
    // helical swimming wobble
    this.dispHeading = this.heading + 0.09 * Math.sin(this.t * TAU * 1.0) * (0.4 + this.speed);
    return { x: -vx, y: -vy }; // medium flow direction (relative motion)
  }

  shape(L, Wd) {
    const { N, t } = this;
    const A = this.metAmp, ph = t * 0.62;
    const Le = L * (1 - 0.05 * Math.sin(TAU * ph + 1.0) - 0.08 * this.flinch);
    for (let i = 0; i < N; i++) {
      const u = i / (N - 1), s = u - 0.46;
      this.cx[i] = Le * (0.46 - u);
      this.cy[i] = this.bend * Le * s * s * 0.75 +Le * 0.02 * (0.4 + A * 3) * Math.sin(TAU * (u * 0.9 - ph * 0.8));
      const p = bodyProfile(u) * (Wd / 2);
      const breath = 1 + 0.04 * Math.sin(TAU * ph * 0.5);
      const w1 = Math.sin(TAU * (u * 1.15 - ph));
      const w2 = Math.sin(TAU * (u * 0.85 - ph * 1.25) + 2.1);
      const swell = 1 + 0.08 * this.flinch * Math.sin(Math.PI * u);
      this.hwT[i] = p * (1 + A * w1) * breath * swell;
      this.hwB[i] = p * (1 + A * 0.85 * w2) * breath * swell;
    }
    for (let i = 0; i < N; i++) {
      const a = Math.max(0, i - 1), b = Math.min(N - 1, i + 1);
      const tx = this.cx[b] - this.cx[a], ty = this.cy[b] - this.cy[a];
      const l = Math.hypot(tx, ty) || 1;
      this.nx[i] = -ty / l; this.ny[i] = tx / l;
    }
    this.L = Le;
  }

  // body coords -> local px. v in [-1, 1] across the body
  map(u, v) {
    const f = clamp(u, 0, 1) * (this.N - 1);
    const i = Math.min(this.N - 2, Math.floor(f)), k = f - i;
    const hw = v >= 0 ? lerp(this.hwT[i], this.hwT[i + 1], k) : lerp(this.hwB[i], this.hwB[i + 1], k);
    const cx = lerp(this.cx[i], this.cx[i + 1], k), cy = lerp(this.cy[i], this.cy[i + 1], k);
    const nx = lerp(this.nx[i], this.nx[i + 1], k), ny = lerp(this.ny[i], this.ny[i + 1], k);
    const ang = Math.atan2(this.cy[i] - this.cy[i + 1], this.cx[i] - this.cx[i + 1]);
    return [cx + nx * v * hw, cy + ny * v * hw, ang, hw];
  }

  bodyPath(g) {
    const N = this.N;
    const pts = [];
    for (let i = 0; i < N; i++) pts.push([this.cx[i] + this.nx[i] * this.hwT[i], this.cy[i] + this.ny[i] * this.hwT[i]]);
    for (let i = N - 1; i >= 0; i--) pts.push([this.cx[i] - this.nx[i] * this.hwB[i], this.cy[i] - this.ny[i] * this.hwB[i]]);
    g.beginPath();
    g.moveTo((pts[0][0] + pts[1][0]) / 2, (pts[0][1] + pts[1][1]) / 2);
    for (let i = 1; i < pts.length; i++) {
      const p = pts[i], q = pts[(i + 1) % pts.length];
      g.quadraticCurveTo(p[0], p[1], (p[0] + q[0]) / 2, (p[1] + q[1]) / 2);
    }
    g.closePath();
  }

  draw(g, x, y, L) {
    const Wd = L * 0.4;
    this.shape(L, Wd);
    const h = this.dispHeading;
    g.save();
    g.translate(x, y);
    g.rotate(h);
    // fixed DIC light direction in screen space -> local
    const lx = -1 * Math.cos(-h) + 1.2 * Math.sin(-h);
    const ly = -1 * Math.sin(-h) - 1.2 * Math.cos(-h);
    const sc = L / 220;

    this.drawFlagellum(g, L, lx, ly, sc);

    // soft halo + translucent body
    this.bodyPath(g);
    g.save();
    g.shadowColor = "rgba(244,255,236,0.45)"; g.shadowBlur = 18 * sc;
    g.fillStyle = "rgba(226,240,214,0.12)"; g.fill();
    g.restore();
    const bg = g.createLinearGradient(0, -Wd / 2, 0, Wd / 2);
    bg.addColorStop(0, "rgba(150,196,118,0.42)");
    bg.addColorStop(0.5, "rgba(214,234,190,0.24)");
    bg.addColorStop(1, "rgba(138,184,108,0.46)");
    g.fillStyle = bg; g.fill();

    // interior (clipped to body)
    g.save();
    g.clip();
    const items = [];
    for (const c of this.chloro) { const a = c.phi + this.rot; items.push({ z: c.r * Math.sin(a), v: c.r * Math.cos(a), o: c, k: 0 }); }
    for (const p of this.param) { const a = p.phi + this.rot; items.push({ z: p.r * Math.sin(a), v: p.r * Math.cos(a), o: p, k: 1 }); }
    { const n = this.nucleus, a = n.phi + this.rot; items.push({ z: n.r * Math.sin(a), v: n.r * Math.cos(a), o: n, k: 2 }); }
    items.sort((a, b) => a.z - b.z);

    this.drawGranules(g, L, sc, true);
    for (const it of items) if (it.z < 0) this.drawItem(g, it, L, sc, 0.5);
    // cytoplasm haze between back and front layers
    g.fillStyle = "rgba(214,234,196,0.14)"; g.fillRect(-L, -L, 2 * L, 2 * L);
    this.drawReservoir(g, L, sc);
    for (const it of items) if (it.z >= 0) this.drawItem(g, it, L, sc, 0.9);
    this.drawGranules(g, L, sc, false);
    this.drawEyespot(g, L, sc);
    this.drawStriations(g, sc);

    // inner volume shading
    this.bodyPath(g);
    g.lineWidth = Wd * 0.16; g.strokeStyle = "rgba(108,150,78,0.16)"; g.stroke();
    g.lineWidth = 3 * sc; g.strokeStyle = "rgba(244,255,236,0.28)"; g.stroke();
    g.restore();

    // DIC relief rim: light on one side, shadow on the other
    g.lineWidth = 1.8 * sc;
    g.save(); g.translate(lx * 1.2 * sc, ly * 1.2 * sc); this.bodyPath(g); g.strokeStyle = "rgba(255,255,255,0.75)"; g.stroke(); g.restore();
    g.save(); g.translate(-lx * 1.2 * sc, -ly * 1.2 * sc); this.bodyPath(g); g.strokeStyle = "rgba(46,66,40,0.5)"; g.stroke(); g.restore();
    this.bodyPath(g); g.lineWidth = 1 * sc; g.strokeStyle = "rgba(96,128,84,0.55)"; g.stroke();
    g.restore();
  }

  drawItem(g, it, L, sc, alpha) {
    const o = it.o;
    const [x, y, ang] = this.map(o.u, it.v);
    const edge = Math.sqrt(Math.max(0, 1 - it.v * it.v));
    g.save();
    g.translate(x, y);
    if (it.k === 0) {
      g.rotate(ang + o.psi * (0.4 + 0.6 * edge));
      g.globalAlpha = alpha;
      const lp = o.len * L, wp = lp * o.ratio * (0.55 + 0.45 * edge);
      g.drawImage(CHLORO[o.spr], -lp / 2, -wp / 2, lp, wp);
    } else if (it.k === 1) {
      g.rotate(ang + o.psi);
      g.globalAlpha = alpha * 0.9;
      const a = o.s * L, b = a * 0.62;
      g.beginPath(); g.ellipse(0, 0, a, b, 0, 0, TAU);
      g.fillStyle = "rgba(246,250,238,0.42)"; g.fill();
      g.lineWidth = 1 * sc; g.strokeStyle = "rgba(96,116,90,0.5)"; g.stroke();
      g.beginPath(); g.ellipse(-a * 0.2, -b * 0.25, a * 0.55, b * 0.4, 0, Math.PI, TAU); g.strokeStyle = "rgba(255,255,255,0.6)"; g.stroke();
    } else {
      g.globalAlpha = alpha;
      const rr = 0.085 * L;
      const ng = g.createRadialGradient(-rr * 0.2, -rr * 0.25, rr * 0.1, 0, 0, rr);
      ng.addColorStop(0, "rgba(246,250,244,0.72)"); ng.addColorStop(1, "rgba(206,222,202,0.5)");
      g.beginPath(); g.arc(0, 0, rr, 0, TAU); g.fillStyle = ng; g.fill();
      g.lineWidth = 1.4 * sc; g.strokeStyle = "rgba(100,116,98,0.6)"; g.stroke();
      g.beginPath(); g.arc(-0.6 * sc, -0.8 * sc, rr, Math.PI * 0.9, Math.PI * 1.8); g.strokeStyle = "rgba(255,255,255,0.8)"; g.stroke();
      g.beginPath(); g.arc(rr * 0.05, rr * 0.05, rr * 0.28, 0, TAU);
      g.fillStyle = "rgba(196,210,196,0.75)"; g.fill(); g.strokeStyle = "rgba(80,94,80,0.65)"; g.stroke();
      g.beginPath(); g.arc(rr * 0.05, rr * 0.05, rr * 0.07, 0, TAU); g.fillStyle = "rgba(120,130,120,0.7)"; g.fill();
    }
    g.restore();
  }

  drawGranules(g, L, sc, back) {
    g.save();
    for (const pass of [0, 1]) {
      g.beginPath();
      for (const q of this.gran) {
        const a = q.phi + this.rot, z = q.r * Math.sin(a);
        if ((z < 0) !== back || (pass === 1) !== q.green) continue;
        const [x, y] = this.map(q.u, q.r * Math.cos(a));
        const s = q.s * L;
        g.moveTo(x + s, y); g.arc(x, y, s, 0, TAU);
      }
      const k = back ? 0.55 : 1;
      g.fillStyle = pass ? `rgba(148,196,86,${0.6 * k})` : `rgba(232,244,218,${0.55 * k})`;
      g.fill();
      g.lineWidth = 0.7 * sc; g.strokeStyle = `rgba(78,104,62,${0.42 * k})`; g.stroke();
    }
    g.restore();
  }

  drawReservoir(g, L, sc) {
    const [x, y, ang] = this.map(0.085, 0.08);
    g.save(); g.translate(x, y); g.rotate(ang);
    g.beginPath(); g.ellipse(0, 0, 0.065 * L, 0.04 * L, 0, 0, TAU);
    g.fillStyle = "rgba(246,252,244,0.38)"; g.fill();
    g.lineWidth = 1 * sc; g.strokeStyle = "rgba(112,134,108,0.5)"; g.stroke();
    // canal to the anterior tip
    g.beginPath(); g.moveTo(0.06 * L, 0); g.quadraticCurveTo(0.085 * L, -0.004 * L, 0.11 * L, 0.0);
    g.strokeStyle = "rgba(112,134,108,0.45)"; g.stroke();
    // contractile vacuole
    g.beginPath(); g.arc(-0.02 * L, 0.03 * L, 0.018 * L, 0, TAU);
    g.fillStyle = "rgba(250,255,250,0.45)"; g.fill(); g.strokeStyle = "rgba(112,134,108,0.4)"; g.stroke();
    g.restore();
  }

  drawEyespot(g, L, sc) {
    const e = this.eye, a = e.phi + this.rot * 0.35;
    const z = Math.sin(a);
    const [x, y, ang] = this.map(e.u, e.r * Math.cos(a));
    const rr = 0.03 * L;
    g.save(); g.translate(x, y); g.rotate(ang); g.scale(1.15, 1);
    g.globalAlpha = z < 0 ? 0.75 : 1;
    const eg = g.createRadialGradient(-rr * 0.35, -rr * 0.4, rr * 0.05, 0, 0, rr);
    eg.addColorStop(0, "rgb(255,176,160)");
    eg.addColorStop(0.35, "rgb(226,52,40)");
    eg.addColorStop(1, "rgb(140,14,12)");
    g.beginPath(); g.arc(0, 0, rr, 0, TAU); g.fillStyle = eg; g.fill();
    g.lineWidth = 0.8 * sc; g.strokeStyle = "rgba(90,10,10,0.5)"; g.stroke();
    g.beginPath(); g.arc(-rr * 0.38, -rr * 0.38, rr * 0.22, 0, TAU); g.fillStyle = "rgba(255,240,236,0.85)"; g.fill();
    g.restore();
  }

  drawStriations(g, sc) {
    const n = 52, frac = ((this.rot * 0.25) % 1 + 1) % 1;
    g.beginPath();
    for (let k = -2; k < n + 2; k++) {
      const u0 = (k + frac) / n;
      const [x1, y1] = this.map(u0 - 0.03, -1.08);
      const [xm, ym] = this.map(u0, 0);
      const [x2, y2] = this.map(u0 + 0.03, 1.08);
      g.moveTo(x1, y1);
      g.quadraticCurveTo(2 * xm - (x1 + x2) / 2, 2 * ym - (y1 + y2) / 2, x2, y2);
    }
    g.lineWidth = 0.7 * sc; g.strokeStyle = "rgba(60,92,48,0.11)"; g.stroke();
  }

  drawFlagellum(g, L, lx, ly, sc) {
    const [bx, by] = this.map(0.09, 0.05);
    const [tx, ty] = this.map(0.0, 0);
    // Built by integrating curvature along the flagellum's length, so it can
    // whip widely, curl back alongside the body, and occasionally coil into loops.
    const t = this.t, M = 52, ds = 1 / M;
    const Lf = L * (0.66 + 0.06 * Math.sin(t * 0.37));
    const pts = [[bx, by], [lerp(bx, tx, 0.5), lerp(by, ty, 0.5) + 0.004 * L], [tx, ty]];
    let ang = 0.6 * Math.sin(t * 1.35) + 0.35 * Math.sin(t * 0.53 + 1.7) + 0.4 * Math.sin(this.rot);
    const bias = 2.2 * Math.sin(t * 0.8 + 0.5) + 1.2 * Math.sin(t * 2.1 + 0.3);
    let x = tx, y = ty;
    for (let i = 1; i <= M; i++) {
      const s = i / M;
      const wave = 5.4 * Math.sin(TAU * (1.5 * s - this.fPhase)) * (0.35 + 0.9 * s);
      const coil = this.coil * this.coilSign * 16 * Math.pow(s, 1.6);
      ang += (wave + bias * (1 - 0.6 * this.coil) + coil) * ds;
      x += Math.cos(ang) * Lf * ds; y += Math.sin(ang) * Lf * ds;
      pts.push([x, y]);
    }
    g.save();
    g.lineCap = "round";
    const passes = [
      [lx * 1.1 * sc, ly * 1.1 * sc, "rgba(255,255,255,0.7)", 1.0],
      [-lx * 1.1 * sc, -ly * 1.1 * sc, "rgba(50,70,44,0.45)", 1.0],
      [0, 0, "rgba(176,206,148,0.92)", 0.8],
    ];
    for (const [ox, oy, col, wk] of passes) {
      g.strokeStyle = col;
      for (let i = 1; i < pts.length; i++) {
        const s = i / pts.length;
        g.lineWidth = (4.4 - 3.0 * s) * sc * wk;
        g.beginPath(); g.moveTo(pts[i - 1][0] + ox, pts[i - 1][1] + oy); g.lineTo(pts[i][0] + ox, pts[i][1] + oy); g.stroke();
      }
    }
    g.restore();
  }
}

/* ------------------------------------------------------------------ */
/* culture medium: debris + distant euglena as tiny dots               */
/* ------------------------------------------------------------------ */
class Particle {
  constructor(kind) {
    this.kind = kind;
    this.d = 0.25 + Math.random() * 0.75;
    this.x = Math.random() * (W || innerWidth); this.y = Math.random() * (H || innerHeight);
    this.s = kind === "eug" ? 1.4 + Math.random() * 1.6 : 0.6 + Math.random() * 2.2;
    this.h = Math.random() * TAU; this.v = 6 + Math.random() * 10; this.ph = Math.random() * TAU;
  }
  wrap(force) {
    const m = 20;
    if (force) { this.x = Math.random() * W; this.y = Math.random() * H; return; }
    if (this.x < -m) this.x += W + 2 * m; else if (this.x > W + m) this.x -= W + 2 * m;
    if (this.y < -m) this.y += H + 2 * m; else if (this.y > H + m) this.y -= H + 2 * m;
  }
  update(dt, flow, lights) {
    const f = R * 0.85 * this.d;
    this.x += flow.x * f * dt; this.y += flow.y * f * dt;
    this.ph += dt;
    if (this.kind === "eug") {
      let sx = 0, sy = 0;
      for (const L of lights) {
        const dx = L.px - this.x, dy = L.py - this.y, dl = Math.hypot(dx, dy) || 1;
        const w = L.blue - L.red;
        sx += (dx / dl) * w; sy += (dy / dl) * w;
      }
      if (Math.hypot(sx, sy) > 0.1) this.h += angDiff(this.h, Math.atan2(sy, sx)) * Math.min(1, dt * 1.8);
      else this.h += (Math.random() - 0.5) * dt * 1.5;
      const sp = this.v * (Math.hypot(sx, sy) > 0.1 ? 2.2 : 1) * this.d;
      this.x += Math.cos(this.h) * sp * dt; this.y += Math.sin(this.h) * sp * dt;
    } else {
      this.x += Math.sin(this.ph * 0.7) * 2 * dt; this.y += Math.cos(this.ph * 0.5) * 2 * dt;
    }
    this.wrap(false);
  }
  draw(g) {
    const s = this.s * (0.6 + this.d * 0.8);
    if (this.kind === "eug") {
      g.save(); g.translate(this.x, this.y); g.rotate(this.h);
      g.globalAlpha = 0.35 + this.d * 0.5;
      g.beginPath(); g.ellipse(0, 0, s * 1.8, s * (1 + 0.15 * Math.sin(this.ph * 3)), 0, 0, TAU);
      g.fillStyle = "rgb(122,174,64)"; g.fill();
      g.lineWidth = 0.6; g.strokeStyle = "rgba(240,255,230,0.8)"; g.stroke();
      g.restore();
    } else {
      g.globalAlpha = 0.25 + this.d * 0.45;
      g.beginPath(); g.arc(this.x, this.y, s, 0, TAU);
      g.fillStyle = "rgba(240,246,236,0.7)"; g.fill();
      g.lineWidth = 0.6; g.strokeStyle = "rgba(70,86,70,0.45)"; g.stroke();
      g.globalAlpha = 1;
    }
  }
}

const particles = [];
function seedParticles() {
  particles.length = 0;
  const area = (W * H) / (1280 * 800);
  const nDebris = Math.round(170 * area), nEug = Math.round(34 * area);
  for (let i = 0; i < nDebris; i++) particles.push(new Particle("debris"));
  for (let i = 0; i < nEug; i++) particles.push(new Particle("eug"));
}

/* ------------------------------------------------------------------ */
/* light sources: hand slots (+ mouse fallback)                       */
/* ------------------------------------------------------------------ */
function makeSlot(id) {
  const el = document.createElement("div");
  el.className = "light";
  el.innerHTML = `<svg viewBox="0 0 24 24"><use href="#i-palm"/></svg>`;
  $("#icons").appendChild(el);
  return {
    id, el, use: el.querySelector("use"),
    present: false, lastSeen: 0, x: 0, y: 0, hx: 0, hy: 0,
    type: null, pend: null, pendN: 0, shownType: "blue",
    ang: 0, blue: 0, red: 0, px: 0, py: 0, gesture: "",
  };
}
const slots = [makeSlot(0), makeSlot(1)];
const mouseSlot = makeSlot("m");
const allSlots = [...slots, mouseSlot];

function feedSlot(s, x, y, type, label, now) {
  if (!s.present) { s.hx = x; s.hy = y; s.ang = Math.atan2(y - CY, x - CX); s.type = type; s.pend = type; s.pendN = 0; }
  s.present = true; s.lastSeen = now; s.x = x; s.y = y; s.gesture = label;
  if (type !== s.type) {
    if (type === s.pend) s.pendN++; else { s.pend = type; s.pendN = 1; }
    // switch after 2 consistent frames (~60ms); going to/from "no gesture" is instant
    if (s.pendN >= 2 || type === null || s.type === null) s.type = type;
  } else s.pendN = 0;
}

/* ---------- mouse fallback ---------- */
let mouse = { down: false, red: false, x: 0, y: 0 };
addEventListener("pointerdown", (e) => { if (e.target.closest?.(".clickable")) return; mouse ={ down: true, red: e.button === 2 || e.shiftKey, x: e.clientX, y: e.clientY }; });
addEventListener("pointermove", (e) => { mouse.x = e.clientX; mouse.y = e.clientY; if (mouse.down) mouse.red = mouse.red || e.shiftKey; });
addEventListener("pointerup", () => { mouse.down = false; });
addEventListener("contextmenu", (e) => e.preventDefault());

/* ---------- keys ---------- */
const frostLevels = [[3, 0], [12, 3], [22, 6], [0, 0]];
let frostIdx = 0;
addEventListener("keydown", (e) => {
  if (e.key === "f" || e.key === "F") {
    frostIdx = (frostIdx + 1) % frostLevels.length;
    const [o, i] = frostLevels[frostIdx];
    document.documentElement.style.setProperty("--frost-out", o + "px");
    document.documentElement.style.setProperty("--frost-in", i + "px");
  }
  if (e.key === "h" || e.key === "H") document.body.classList.toggle("hud-off");
  // arrows: drive the robot by hand (works even when paused — for checking the robot)
  if (e.key.startsWith("Arrow")) { e.preventDefault(); heldKeys.add(e.key); if (!robot.linked) robot.claimPort(); }
  if (e.repeat) return;
  const k = e.key.toLowerCase();
  if (k === "c") switchCamera();
  if (k === "r") robot.connect();
  if (k === "o") robot.resetPose();                       // robot is back on the mark → zero
  if (k === "d") { debug = !debug; robot.sim = debug && !robot.linked; }
  if (e.code === "Space") { e.preventDefault(); robot.setRunning(!robot.running); }
});
const heldKeys = new Set();
addEventListener("keyup", (e) => heldKeys.delete(e.key));
addEventListener("blur", () => heldKeys.clear());

/* ------------------------------------------------------------------ */
/* camera + MediaPipe gesture recognizer                               */
/* ------------------------------------------------------------------ */
let recognizer = null, lastVideoTime = -1, camLive = false;
const camState = $("#camState"), dot = $("#dot"), loader = $("#loader");

// laptop webcam by default; press C (or click the camera label) to cycle, choice is remembered
const cams = new CamPicker(video, "cam.screen", "builtin");
async function startCamera() {
  try {
    await cams.start();
    video.classList.add("live");
    camLive = true;
    camState.textContent = "LIVE"; dot.className = "dot live";
    camState.title = cams.short();
  } catch (err) {
    console.warn("camera unavailable", err);
    camState.textContent = "NO CAMERA"; dot.className = "dot off";
    loader.classList.add("done");
  }
}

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
    loader.textContent = "SHOW YOUR HAND";
    setTimeout(() => loader.classList.add("done"), 2200);
  } catch (err) {
    console.warn("gesture model failed", err);
    loader.textContent = "HAND MODEL UNAVAILABLE";
    setTimeout(() => loader.classList.add("done"), 3500);
  }
}

let camFlash = 0;
async function switchCamera() {
  if (!camLive) return;
  try { await cams.next(); lastVideoTime = -1; } catch (e) { console.warn(e); }
  camState.textContent = cams.short(); camFlash = performance.now() + 2500;
}
$("#camBtn").addEventListener("click", switchCamera);

function heuristicGesture(lm) {
  const d = (a, b) => Math.hypot(lm[a].x - lm[b].x, lm[a].y - lm[b].y);
  let ext = 0;
  for (const [tip, pip] of [[8, 6], [12, 10], [16, 14], [20, 18]]) if (d(tip, 0) > d(pip, 0) * 1.12) ext++;
  if (ext >= 4) return "blue";
  if (ext === 0) return "red";
  return null;
}

function toScreen(nx, ny) {
  const vw = video.videoWidth || 1280, vh = video.videoHeight || 720;
  const s = Math.max(W / vw, H / vh);
  const dw = vw * s, dh = vh * s;
  const ox = (W - dw) / 2, oy = (H - dh) / 2;
  return [ox + (1 - nx) * dw, oy + ny * dh]; // mirrored
}

function detect(now) {
  if (!recognizer || !camLive || video.readyState < 2) return;
  if (video.currentTime === lastVideoTime) return;
  lastVideoTime = video.currentTime;
  let res;
  try { res = recognizer.recognizeForVideo(video, now); } catch { return; }
  const dets = [];
  (res.landmarks || []).forEach((lm, i) => {
    const g = res.gestures?.[i]?.[0];
    let type = null, label = g?.categoryName || "";
    if (g && g.score > 0.45) {
      if (g.categoryName === "Open_Palm") type = "blue";
      else if (g.categoryName === "Closed_Fist") type = "red";
    }
    if (!type && (!g || g.categoryName === "None" || g.score <= 0.45)) type = heuristicGesture(lm);
    const idx = [0, 5, 9, 13, 17];
    let nx = 0, ny = 0;
    for (const k of idx) { nx += lm[k].x; ny += lm[k].y; }
    const [x, y] = toScreen(nx / idx.length, ny / idx.length);
    dets.push({ x, y, type, label: type === "blue" ? "OPEN_PALM" : type === "red" ? "CLOSED_FIST" : (label || "HAND").toUpperCase() });
  });
  // assign detections to persistent slots by proximity
  const used = new Set();
  for (const d of dets) {
    let best = null, bd = Infinity;
    for (const s of slots) {
      if (used.has(s)) continue;
      const dist = s.present ? Math.hypot(s.x - d.x, s.y - d.y) : 1e6;
      if (dist < bd) { bd = dist; best = s; }
    }
    if (best) { used.add(best); feedSlot(best, d.x, d.y, d.type, d.label, now); }
  }

}

/* ------------------------------------------------------------------ */
/* drawing helpers                                                     */
/* ------------------------------------------------------------------ */
const COL = { blue: [79, 155, 255], red: [255, 74, 61] };

function drawLight(g, s) {
  for (const key of ["blue", "red"]) {
    const I = s[key];
    if (I < 0.01) continue;
    const [r, gg, b] = COL[key];
    const big = g.createRadialGradient(s.px, s.py, 0, s.px, s.py, R * 1.3);
    big.addColorStop(0, `rgba(${r},${gg},${b},${0.3 * I})`);
    big.addColorStop(0.45, `rgba(${r},${gg},${b},${0.09 * I})`);
    big.addColorStop(1, `rgba(${r},${gg},${b},0)`);
    g.fillStyle = big; g.fillRect(0, 0, W, H);
    // lit arc of the ring
    g.save();
    g.lineWidth = 2; g.lineCap = "round";
    for (let k = 0; k < 6; k++) {
      const span = 0.06 + k * 0.06;
      g.strokeStyle = `rgba(${r},${gg},${b},${(0.55 - k * 0.08) * I})`;
      g.beginPath(); g.arc(CX, CY, R, s.ang - span, s.ang + span); g.stroke();
    }
    g.restore();
  }
}

function drawRing(g, eu) {
  g.save();
  g.strokeStyle = "rgba(255,255,255,0.78)"; g.lineWidth = 1.1;
  g.beginPath(); g.arc(CX, CY, R, 0, TAU); g.stroke();
  g.strokeStyle = "rgba(30,44,30,0.16)"; g.lineWidth = 1;
  g.beginPath(); g.arc(CX, CY, R + 1.2, 0, TAU); g.stroke();
  // ticks
  g.beginPath();
  for (let d = 0; d < 360; d += 5) {
    const a = (d - 90) * Math.PI / 180, major = d % 30 === 0;
    const r1 = R + 5, r2 = R + (major ? 13 : 8);
    g.moveTo(CX + Math.cos(a) * r1, CY + Math.sin(a) * r1);
    g.lineTo(CX + Math.cos(a) * r2, CY + Math.sin(a) * r2);
  }
  g.strokeStyle = "rgba(255,255,255,0.32)"; g.lineWidth = 1; g.stroke();
  // heading marker (lime chevron just inside the ring)
  const a = eu.dispHeading, rr = R - 10;
  g.save(); g.translate(CX + Math.cos(a) * rr, CY + Math.sin(a) * rr); g.rotate(a);
  g.beginPath(); g.moveTo(5, 0); g.lineTo(-4, -5); g.lineTo(-1.5, 0); g.lineTo(-4, 5); g.closePath();
  g.fillStyle = "#d2f53c"; g.shadowColor = "rgba(210,245,60,0.9)"; g.shadowBlur = 8; g.fill();
  g.restore();
  g.restore();
}

function drawHandMarker(g, s) {
  const I = Math.max(s.blue, s.red);
  if (I < 0.02 && !s.present) return;
  const a = Math.max(I, s.present ? 0.6 : 0);
  const x = s.hx, y = s.hy, half = 22;
  g.save();
  g.globalAlpha = a;
  // dotted tether to the ring icon
  g.setLineDash([2, 5]); g.strokeStyle = "rgba(255,255,255,0.6)"; g.lineWidth = 1;
  g.beginPath(); g.moveTo(x, y); g.lineTo(s.px, s.py); g.stroke(); g.setLineDash([]);
  g.fillStyle = "rgba(255,255,255,0.12)"; g.fillRect(x - half, y - half, half * 2, half * 2);
  g.fillStyle = "#d2f53c";
  for (const [dx, dy] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) g.fillRect(x + dx * half - 1.5, y + dy * half - 1.5, 3, 3);
  g.restore();
}

/* ------------------------------------------------------------------ */
/* robot sync (LeKiwi Mini over Web Serial)                            */
/* ------------------------------------------------------------------ */
// The real robot copies the euglena's *position inside the dish* and its *heading*.
// Dish edge = SYNC.ARENA metres from the start mark.
// Start convention: robot on the mark, facing "screen up" = the direction you face when looking at the screen.
const SYNC = {
  ARENA: 0.30,   // m — how far the robot may go from the mark (dish edge)
  KP: 1.5,       // position follow gain (1/s)
  VMAX: 0.12,    // m/s (hardware max ≈ 0.13)
  KW: 2.5,       // heading follow gain (1/s)
  WMAX: 90,      // deg/s
  RING: 255,     // skirt motor always full speed in this mode
};
let debug = false;
const robotEl = $("#robotState"), robotDot = $("#robotDot");
const robot = new RobotLink({
  onStatus: (s, r) => {
    robotEl.textContent = STATUS_TEXT[s] + (s === "linked" && r.fwVersion ? " · " + r.fwVersion : "");
    robotDot.className = "dot " + (s === "linked" ? "live" : ["idle", "off", "elsewhere"].includes(s) ? "" : "off");
    $("#startBtn").textContent = r.running ? "❚❚  PAUSE" : "▶  START";
  },
});
$("#robotBtn").addEventListener("click", () => robot.connect());
// START = this page starts detecting hands + takes over the robot (the other page pauses itself)
$("#startBtn").addEventListener("click", () => robot.setRunning(!robot.running));

// screen (x right, y down) → robot world (x = forward at start, y = left at start)
const screenToWorld = (sx, sy) => [-sy, -sx];

function robotTarget() {
  const norm = R * 0.16 * 1.5;            // largest offset the euglena reaches in the dish
  let nx = eu.px / norm, ny = eu.py / norm;
  const m = Math.hypot(nx, ny);
  if (m > 1) { nx /= m; ny /= m; }
  const [gx, gy] = screenToWorld(nx * SYNC.ARENA, ny * SYNC.ARENA);
  const [hx, hy] = screenToWorld(Math.cos(eu.heading), Math.sin(eu.heading));
  return { x: gx, y: gy, th: Math.atan2(hy, hx) };
}

const MANUAL = { V: 0.10, W: 60 };
function syncRobot() {
  if (heldKeys.size) {                     // arrows: ↑↓ forward/back, ←→ turn (robot's own frame)
    const vx = (heldKeys.has("ArrowUp") ? MANUAL.V : 0) - (heldKeys.has("ArrowDown") ? MANUAL.V : 0);
    const wz = (heldKeys.has("ArrowLeft") ? MANUAL.W : 0) - (heldKeys.has("ArrowRight") ? MANUAL.W : 0);
    robot.drive(vx, 0, wz, vx || wz ? SYNC.RING : 0);
    return;
  }
  if (!robot.running || (!robot.linked && !robot.sim)) { robot.drive(0, 0, 0, 0); return; }
  const g = robotTarget(), p = robot.pose;
  let wx = (g.x - p.x) * SYNC.KP, wy = (g.y - p.y) * SYNC.KP;
  const m = Math.hypot(wx, wy);
  if (m > SYNC.VMAX) { wx *= SYNC.VMAX / m; wy *= SYNC.VMAX / m; }
  const c = Math.cos(p.th), s = Math.sin(p.th);
  const bx = c * wx + s * wy, by = -s * wx + c * wy;     // world → robot body frame
  const wz = clamp(angDiff(p.th, g.th) * SYNC.KW * 180 / Math.PI, -SYNC.WMAX, SYNC.WMAX);
  robot.drive(bx, by, wz, SYNC.RING);
}

// D key: tiny top-down map of where the page thinks the robot is (works without a robot = SIM)
function drawDebug(g) {
  if (!debug) return;
  const sc = 64 / SYNC.ARENA, ox = W - 100, oy = H - 220;   // above the START button
  const toS = (x, y) => [ox - y * sc, oy - x * sc];
  g.save();
  g.strokeStyle = "rgba(255,255,255,.55)"; g.lineWidth = 1;
  g.beginPath(); g.arc(ox, oy, SYNC.ARENA * sc, 0, TAU); g.stroke();
  g.beginPath(); g.moveTo(ox - 4, oy); g.lineTo(ox + 4, oy); g.moveTo(ox, oy - 4); g.lineTo(ox, oy + 4); g.stroke();
  const t = robotTarget(), p = robot.pose;
  const [tx, ty] = toS(t.x, t.y);
  g.strokeStyle = "#d2f53c"; g.lineWidth = 1.5; g.beginPath(); g.arc(tx, ty, 5, 0, TAU); g.stroke();
  const [rx, ry] = toS(p.x, p.y);
  g.translate(rx, ry); g.rotate(Math.atan2(-Math.cos(p.th), -Math.sin(p.th)));
  g.beginPath(); g.moveTo(10, 0); g.lineTo(-6, -6); g.lineTo(-6, 6); g.closePath();
  g.fillStyle = robot.linked ? "#fff" : "rgba(255,255,255,.6)"; g.fill();
  g.restore();
  g.save();
  g.font = "10px 'JetBrains Mono', monospace"; g.fillStyle = "#fff"; g.textAlign = "right";
  g.shadowColor = "rgba(20,40,20,.5)"; g.shadowBlur = 6;
  const d = robot.sent;
  [
    robot.linked ? "LINKED" : "SIM · NOT CONNECTED",
    `POS ${(p.x * 100).toFixed(0)} / ${(p.y * 100).toFixed(0)} CM   HDG ${(p.th * 180 / Math.PI).toFixed(0)}°`,
    `CMD ${d.vx.toFixed(2)} ${d.vy.toFixed(2)} ${d.wz.toFixed(0)}°/S  RING ${d.ring}`,
  ].forEach((l, i) => g.fillText(l, W - 28, H - 128 + i * 14));
  g.restore();
}

/* ------------------------------------------------------------------ */
/* main loop                                                           */
/* ------------------------------------------------------------------ */
const eu = new Euglena();
let last = performance.now(), redWas = 0;

function frame(now) {
  const dt = Math.min(0.05, (now - last) / 1000);
  last = now;

  if (robot.running) detect(now);          // paused: no hand detection, the euglena just wanders
  if (mouse.down && robot.running) feedSlot(mouseSlot, mouse.x, mouse.y, mouse.red ? "red" : "blue", mouse.red ? "RED" : "BLUE", now);
  else mouseSlot.present = false;

  // update slots
  let sx = 0, sy = 0, blueSum = 0, redSum = 0;
  const ex = CX + eu.px, ey = CY + eu.py;
  const active = [];
  for (const s of allSlots) {
    if (s.id !== "m" && s.present && now - s.lastSeen > 220) s.present = false;
    const tb = s.present && s.type === "blue" ? 1 : 0;
    const tr = s.present && s.type === "red" ? 1 : 0;
    // fast attack, slightly softer release
    s.blue += (tb - s.blue) * Math.min(1, dt * (tb > s.blue ? 22 : 12));
    s.red += (tr - s.red) * Math.min(1, dt * (tr > s.red ? 22 : 12));
    if (s.present) {
      s.hx = lerp(s.hx, s.x, Math.min(1, dt * 24)); s.hy = lerp(s.hy, s.y, Math.min(1, dt * 24));
      s.ang += angDiff(s.ang, Math.atan2(s.hy - CY, s.hx - CX)) * Math.min(1, dt * 20);
    }
    s.px = CX + Math.cos(s.ang) * R; s.py = CY + Math.sin(s.ang) * R;
    const I = Math.max(s.blue, s.red);
    if (I > 0.01) {
      const dx = s.px - ex, dy = s.py - ey, dl = Math.hypot(dx, dy) || 1;
      sx += (dx / dl) * (s.blue - s.red); sy += (dy / dl) * (s.blue - s.red);
      blueSum += s.blue; redSum += s.red;
      active.push(s);
    }
    // DOM icon
    if (s.present && s.type) s.shownType = s.type;
    const t = s.shownType;
    s.el.className = "light " + t;
    s.use.setAttribute("href", t === "red" ? "#i-fist" : "#i-palm");
    s.el.style.opacity = I.toFixed(3);
    s.el.style.transform = `translate(${s.px}px, ${s.py}px) scale(${0.8 + 0.2 * I})`;
  }
  const redOnset = redSum > 0.25 && redWas <= 0.25;
  redWas = redSum;

  const flow = eu.update(dt, { x: sx, y: sy, redOnset });
  for (const p of particles) p.update(dt, flow, active);
  syncRobot();
  if (camFlash && now > camFlash) { camFlash = 0; camState.textContent = "LIVE"; }

  // render
  ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
  ctx.clearRect(0, 0, W, H);
  for (const p of particles) p.draw(ctx);
  for (const s of allSlots) drawLight(ctx, s);
  drawRing(ctx, eu);
  eu.draw(ctx, CX + eu.px, CY + eu.py, R * 0.8);
  for (const s of allSlots) drawHandMarker(ctx, s);
  drawDebug(ctx);
  requestAnimationFrame(frame);
}

addEventListener("resize", resize);
resize();
seedParticles();
requestAnimationFrame(frame);
startCamera().then(() => { if (camLive) startVision(); });
