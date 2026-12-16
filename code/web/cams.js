// cams.js — 选摄像头 + 记住选择
// 电脑上会同时有 3 个摄像头（自带的 + 机器人前视 + 显微镜），两个 Arducam 名字一样，
// 所以按 C 循环切换，选好的会记在浏览器里（localStorage），下次打开自动用同一个。

const isBuiltIn = (label) => /facetime|built-?in|内建|iphone|continuity/i.test(label || "");

export class CamPicker {
  // key: 存储用的名字；prefer: "builtin" 优先电脑自带摄像头，"usb" 优先外接摄像头
  constructor(video, key, prefer) {
    this.video = video; this.key = key; this.prefer = prefer;
    this.devices = []; this.stream = null; this.label = ""; this.index = 0;
  }

  async list() {
    this.devices = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
    return this.devices;
  }

  async open(deviceId) {
    if (this.stream) this.stream.getTracks().forEach((t) => t.stop());
    const size = { width: { ideal: 1280 }, height: { ideal: 720 } };
    const video = deviceId ? { deviceId: { exact: deviceId }, ...size } : size;
    this.stream = await navigator.mediaDevices.getUserMedia({ video, audio: false });
    this.video.srcObject = this.stream;
    await this.video.play().catch(() => {});
    const id = this.stream.getVideoTracks()[0].getSettings().deviceId;
    await this.list();
    this.index = Math.max(0, this.devices.findIndex((d) => d.deviceId === id));
    this.label = this.devices[this.index]?.label || "CAMERA";
    try { localStorage.setItem(this.key, id); } catch {}
    return this.stream;
  }

  // 第一次打开：用记住的；没记过 → 按 prefer 猜一个
  async start() {
    let saved = null;
    try { saved = localStorage.getItem(this.key); } catch {}
    let ok = false;
    if (saved) { try { await this.open(saved); ok = true; } catch {} }
    if (!ok) await this.open();   // 先拿到权限，才能看到摄像头名字
    // 机器人页：记住的是电脑自带 / iPhone 摄像头，但现在插着 USB 摄像头 → 自动换成 USB 的
    // （以前没插车上摄像头时会记住 FaceTime，之后就一直用错摄像头）
    const cur = this.devices[this.index];
    let manual = false;
    try { manual = localStorage.getItem(this.key + ".manual") === "1"; } catch {}
    // 用户自己按 C 选的摄像头 → 尊重，不自动换
    const wrong = !ok || (!manual && this.prefer === "usb" && isBuiltIn(cur?.label));
    if (wrong) {
      const want = this.devices.find((d) => (this.prefer === "builtin") === isBuiltIn(d.label));
      if (want && want.deviceId !== cur?.deviceId) await this.open(want.deviceId);
    }
    return this.stream;
  }

  // 现在用的是不是电脑自带 / iPhone 摄像头
  isBuiltIn() { return isBuiltIn(this.label); }

  async next() {
    await this.list();
    if (this.devices.length < 2) return;
    const d = this.devices[(this.index + 1) % this.devices.length];
    await this.open(d.deviceId);
    try { localStorage.setItem(this.key + ".manual", "1"); } catch {}
  }

  // 屏幕上显示用：名字 + 第几个
  short() {
    const n = this.devices.length;
    const name = (this.label || "CAMERA").replace(/\s*\([0-9a-f]{4}:[0-9a-f]{4}\)/i, "").slice(0, 22);
    return n > 1 ? `${name} ${this.index + 1}/${n}` : name;
  }
}
