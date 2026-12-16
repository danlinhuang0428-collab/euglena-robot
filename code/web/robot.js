// robot.js — 网页 ↔ 眼虫小机器人（LeKiwi Mini，固件 v3）
// 用 Chrome 的 Web Serial 直接连 Arduino UNO R4。只能在 Chrome + localhost 里用。
//
// 用法：
//   const robot = new RobotLink({ onStatus });
//   robot.setRunning(true)    // 「开始」：这个页面接管机器人（别的页面自动暂停、放手）
//   robot.claimPort()         // 不开始互动，只是要用机器人（方向键手动开时调用）
//   robot.connect()           // 点 ROBOT 文字：连 / 断（必须在点击 / 按键里调用）
//   robot.drive(vx, vy, wzDeg, ring)   // 每帧调用；vx 前进 m/s，vy 向左 m/s，wz 逆时针 deg/s，ring 0–255
//   robot.pose                // 估算的位置 {x 前, y 左, th 弧度}（原点 = 连上 / 按 O 的那一刻）
//
// 舵机「只发不收」，所以位置是按发出去的速度推算的（会慢慢漂），演示时偶尔按 O 归零就好。

export const CFG = {
  // ---- 底盘（和固件一致，不要改）----
  ANG: [150, -90, 30],   // 7、8、9 号轮滚动方向角（度）
  WHEEL_R: 0.029,
  BASE_R: 0.0833,
  MAX_RAW: 3000,         // steps/s
  // ---- 方向修正：装车后如果某个方向反了，在这里改 true（比改固件简单）----
  FLIP_X: false,         // 前进变成后退 → true
  FLIP_Y: false,         // 左移变成右移 → true
  FLIP_W: false,         // 左转变成右转 → true
  // ---- 位置推算 ----
  ODOM_K: 1.0,           // 实际走的距离 / 推算的距离（地面打滑时调小一点）
  TAU: 0.25,             // 加速的反应时间（秒）
  // ---- 通讯 ----
  RATE_MS: 50,           // 每 50ms 发一次命令（固件看门狗 500ms）
  STALE_MS: 300,         // 页面超过 300ms 没给新命令 → 发停
};

const RAD = Math.PI / 180;

// 和固件 sendWheels() 一样的算法：返回「超速时的缩小比例」k（≤1）
export function wheelScale(vx, vy, wzDeg) {
  let m = 0;
  for (const a of CFG.ANG) {
    const v = Math.cos(a * RAD) * vx + Math.sin(a * RAD) * vy + CFG.BASE_R * wzDeg * RAD;
    const raw = Math.abs((v / CFG.WHEEL_R) / RAD * 4096 / 360);
    if (raw > m) m = raw;
  }
  return m > CFG.MAX_RAW ? CFG.MAX_RAW / m : 1;
}

export class RobotLink {
  constructor({ onStatus } = {}) {
    this.onStatus = onStatus || (() => {});
    this.port = null; this.writer = null; this.reader = null;
    this.status = "serial" in navigator ? "idle" : "unsupported";
    this.linked = false;     // 串口已打开
    this.opening = false;    // 正在打开（防止同时开两次）
    this.userOff = false;    // 用户自己点了断开 → 不自动重连
    this.want = false;       // 这个页面想用机器人（点了开始 / 按了方向键 / 点了 ROBOT）→ 才会自动连
    this.running = false;    // 「开始」状态：false = 暂停（不检测、不自动开车，方向键还能用）
    this.fwOk = false;       // 收到了 "LEKIWI V3"
    this.sim = false;        // 没连机器人时也推算位置（调试用）
    this.cmd = { vx: 0, vy: 0, wz: 0, ring: 0, t: 0 };
    this.sent = { vx: 0, vy: 0, wz: 0, ring: 0 };   // 最后一次真正发出去的（已按轮速上限缩小）
    this.vel = { vx: 0, vy: 0, wz: 0 };              // 估算的实际速度
    this.pose = { x: 0, y: 0, th: 0 };
    this.lastTick = performance.now();
    this.writing = false;
    this.log = [];
    setInterval(() => this.tick(), CFG.RATE_MS);
    if (this.status === "unsupported") { this.emit(); return; }

    // ---- 自动恢复 ----
    // 1) 两个网页可以同时开：谁点「开始」（或按方向键）谁用机器人。
    //    要用的页面广播 "claim"，别的页面自动暂停 + 放手，不会抢来抢去。
    this.chan = "BroadcastChannel" in window ? new BroadcastChannel("lekiwi-serial") : null;
    if (this.chan) this.chan.onmessage = (e) => {
      if (e.data !== "claim") return;
      this.running = false; this.want = false;
      if (this.linked || this.opening) this.release("elsewhere"); else this.emit();
    };
    // 2) 标签页切到后台超过 1.5 秒 → 放手（这时画面也停了，车本来就会停）；回到前台 → 自动再连
    document.addEventListener("visibilitychange", () => {
      clearTimeout(this.hideTimer);
      if (document.hidden) this.hideTimer = setTimeout(() => { if (document.hidden && this.linked) this.release("idle"); }, 1500);
      else this.retry();
    });
    // 3) 插拔 USB / 重新上传固件 / 串口监视器关掉 → 每 2 秒自己再试，不用刷新页面
    navigator.serial.addEventListener("disconnect", (e) => { if (e.target === this.port) this.lost(); });
    navigator.serial.addEventListener("connect", () => this.retry());
    setInterval(() => this.retry(), 2000);
    addEventListener("pagehide", () => this.send("X\n"));
    this.emit();
  }

  emit() { this.onStatus(this.status, this); }
  setStatus(s) { this.status = s; this.emit(); }

  async grantedPort() {
    const ports = await navigator.serial.getPorts();
    return ports.find((q) => q.getInfo().usbVendorId === 0x2341) || ports[0] || null;
  }

  // 以前在这个网址授权过的 Arduino → 自动连（不用再点）
  async retry() {
    if (this.status === "unsupported" || !this.want || this.linked || this.opening || this.userOff || document.hidden) return;
    const p = await this.grantedPort();
    if (p) this.open(p);
  }
  autoConnect() { return this.retry(); }

  // 点击 / 按键：连着 → 断开；没连 → 连（授权过就直接连，没授权过才弹 Chrome 的选择框）
  async connect() {
    if (this.status === "unsupported") return this.emit();
    if (this.linked || this.opening) { this.userOff = true; this.want = false; this.running = false; return this.disconnect(); }
    this.userOff = false; this.want = true;
    try {
      const p = (await this.grantedPort()) || (await navigator.serial.requestPort({ filters: [{ usbVendorId: 0x2341 }] }));
      await this.open(p);
    } catch (e) {
      if (e.name !== "NotFoundError") console.warn(e);   // NotFoundError = 用户点了取消
      if (!this.linked) this.setStatus("idle");
    }
  }

  async open(p) {
    if (this.opening || this.linked) return;
    this.opening = true;
    this.setStatus("connecting");
    this.chan?.postMessage("claim");                     // 叫别的标签放手
    await new Promise((r) => setTimeout(r, 300));
    try {
      if (p.readable) { try { await p.close(); } catch {} }   // 上次没关干净
      await p.open({ baudRate: 115200 });
    } catch (e) {
      // 最常见：Arduino IDE 的串口监视器开着 / 正在上传。会每 2 秒自己再试
      this.opening = false;
      return this.setStatus("busy");
    }
    if (!this.opening) { try { await p.close(); } catch {} return; }   // 打开途中被叫停了
    this.opening = false;
    this.port = p; this.linked = true; this.fwOk = false;
    this.writer = p.writable.getWriter();
    this.resetPose();
    this.readLoop();
    this.setStatus("checking");
    // 问固件版本，最多问 3 次
    for (let i = 0; i < 3 && this.linked && !this.fwOk; i++) {
      await this.send("?\n");
      await new Promise((r) => setTimeout(r, 600));
    }
    if (this.linked) this.setStatus(this.fwOk ? "linked" : "oldfw");
  }

  async readLoop() {
    const dec = new TextDecoder();
    let buf = "";
    try {
      this.reader = this.port.readable.getReader();
      while (this.linked) {
        const { value, done } = await this.reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let i;
        while ((i = buf.indexOf("\n")) >= 0) {
          const line = buf.slice(0, i).trim(); buf = buf.slice(i + 1);
          if (!line) continue;
          this.log.push(line); if (this.log.length > 20) this.log.shift();
          if (line.includes("LEKIWI V3") && !this.fwOk) {
            this.fwOk = true;
            this.fwVersion = (line.match(/V3[.\d]*/) || ["V3"])[0];   // 旧的 v3 只回 "V3"，新的回 "V3.2"
            if (this.status === "checking") this.setStatus("linked");
          }
        }
      }
    } catch (e) { /* 拔线时会走到这里 */ }
    finally { try { this.reader.releaseLock(); } catch {} }
  }

  async send(str) {
    if (!this.writer || this.writing) return false;
    this.writing = true;
    try { await this.writer.write(new TextEncoder().encode(str)); return true; }
    catch (e) { this.lost(); return false; }
    finally { this.writing = false; }
  }

  // 关掉串口（发急停），然后显示 status
  async release(status) {
    this.opening = false;
    const port = this.port;
    if (port) {
      for (let i = 0; i < 10 && this.writing; i++) await new Promise((r) => setTimeout(r, 10));
      await this.send("X\n");
    }
    this.linked = false;
    try { await this.reader?.cancel(); } catch {}
    try { this.writer?.releaseLock(); } catch {}
    try { await port?.close(); } catch {}
    this.port = null; this.writer = null; this.reader = null;
    this.setStatus(status);
  }
  disconnect() { return this.release("off"); }

  lost() {
    if (!this.linked) return;
    const port = this.port;
    this.linked = false; this.port = null; this.writer = null;
    try { this.reader?.cancel(); } catch {}
    port?.close().catch(() => {});
    this.setStatus("lost");
  }

  drive(vx, vy, wz, ring = 0) { this.cmd = { vx, vy, wz, ring, t: performance.now() }; }
  stop() { this.drive(0, 0, 0, 0); }
  // 开始 / 暂停。开始 = 这个页面接管机器人
  setRunning(on) {
    this.running = on;
    if (on) { this.chan?.postMessage("claim"); this.claimPort(); } else this.emit();
  }
  // 要用机器人（不一定开始互动）：叫别的页面放手，自己连上
  claimPort() {
    this.userOff = false; this.want = true;
    if (!this.linked && !this.opening) this.pickOrRetry();
    this.emit();
  }
  // 在点击 / 按键里调用：授权过的 Arduino → 直接连；
  // 没授权过（第一次，或者 Arduino 换了 USB 口、Chrome 认不出来）→ 弹出 Chrome 的选择框
  async pickOrRetry() {
    if (this.status === "unsupported") return;
    const p = await this.grantedPort();
    if (p) return this.open(p);
    try {
      const q = await navigator.serial.requestPort({ filters: [{ usbVendorId: 0x2341 }] });
      await this.open(q);
    } catch (e) {
      if (e.name !== "NotFoundError") console.warn(e);   // NotFoundError = 用户点了取消
      if (!this.linked) this.setStatus("idle");
    }
  }
  resetPose() { this.pose = { x: 0, y: 0, th: 0 }; this.vel = { vx: 0, vy: 0, wz: 0 }; }

  tick() {
    const now = performance.now();
    const dt = Math.min(0.2, (now - this.lastTick) / 1000);
    this.lastTick = now;
    const active = this.linked || this.sim;

    let { vx, vy, wz, ring } = this.cmd;
    if (!active || now - this.cmd.t > CFG.STALE_MS) { vx = vy = wz = ring = 0; }
    const k = wheelScale(vx, vy, wz);
    vx *= k; vy *= k; wz *= k;
    this.sent = { vx, vy, wz, ring };

    if (this.linked) {
      const sx = CFG.FLIP_X ? -vx : vx, sy = CFG.FLIP_Y ? -vy : vy, sw = CFG.FLIP_W ? -wz : wz;
      this.send(`M ${sx.toFixed(3)} ${sy.toFixed(3)} ${sw.toFixed(1)} ${Math.round(ring)}\n`);
    }

    // 推算位置（只在机器人真的在动 / 模拟时）
    if (!active) return;
    const a = 1 - Math.exp(-dt / CFG.TAU);
    const v = this.vel;
    v.vx += (vx - v.vx) * a; v.vy += (vy - v.vy) * a; v.wz += (wz - v.wz) * a;
    const p = this.pose, c = Math.cos(p.th), s = Math.sin(p.th);
    p.x += (c * v.vx - s * v.vy) * dt * CFG.ODOM_K;
    p.y += (s * v.vx + c * v.vy) * dt * CFG.ODOM_K;
    p.th += v.wz * RAD * dt;
  }
}

// 状态 → 屏幕上显示的短词
export const STATUS_TEXT = {
  unsupported: "ROBOT · USE CHROME",
  idle: "ROBOT · CLICK TO CONNECT",
  off: "ROBOT · OFF · CLICK TO CONNECT",
  connecting: "ROBOT · CONNECTING",
  checking: "ROBOT · CHECKING",
  linked: "ROBOT · LINKED",
  oldfw: "ROBOT · UPLOAD FIRMWARE V3",
  busy: "ROBOT · PORT BUSY · RETRYING",
  lost: "ROBOT · CABLE LOST · RETRYING",
  elsewhere: "ROBOT · USED BY OTHER PAGE",
};
