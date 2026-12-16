// LeKiwi Mini — Arduino UNO R4 Minima 直连 3x STS3215 (12V) + MiJunHD 58mm 全向轮
// v3（2026-11-12）：在 v2 上加了「网页控制」用的数值命令 + 看门狗
//   v2 的单字符按键全部保留（串口监视器手动测试用）
//   （本 repo 只放最终版；v1/v2 旧固件不在这里）
//
// 板型：Arduino UNO R4 Minima
// 库  ：SCServo（已装在 文稿/Arduino/libraries/SCServo）
// 接线（没变）：
//   UNO TX→1 → 面包板 i8；面包板 h3↔h8 一根杜邦线；舵机白线 → j3；UNO RX←0 不接
//   舵机板绿色接线柱 DC+ → j22、DC− → j27；舵机红 → i22、黑 → i27；h27 → 面包板下方 − 排（共地）
//   波浪环电机：D5（PWM）→ 晶体管；LED：D3 → 1kΩ → LED
// 舵机：编号 7 / 8 / 9，速度 115200；「只发不收」，所以只用广播 / 同步写
//
// ===== 串口命令（115200）=====
// 网页用（一行一条，以换行结尾）：
//   M <vx> <vy> <wz> <ring>   vx 前进 m/s，vy 向左 m/s，wz 逆时针 deg/s，ring 波浪环 PWM 0–255
//   L <0-255>                 底光亮度
//   X                         急停（轮子 + 波浪环）
//   ?                         回复 "LEKIWI V3.2"（网页用来确认固件版本，右上角会显示）
//   看门狗：收到过 M 以后，超过 500ms 没有新的 M → 自动停车、停波浪环
// 手动测试（单个字符，和 v2 一样）：
//   w/s 前后  a/d 左右平移  q/e 左右转  空格 停
//   j/l 额外舵机 -/+10°   k 回中 90°
//   r 波浪环：跟着车走 / 一直转 / 不转（循环切换）   [ ] 波浪环慢 / 快
//   b 底光 LED 开 / 关

#include <SCServo.h>
#include <Servo.h>
#include <stdlib.h>
SMS_STS st;
Servo extra;

// ===== 底盘参数 =====
uint8_t       IDS[3]  = {7, 8, 9};        // 左前(φ=60°), 后(φ=180°), 右前(φ=-60°)
const float   ANG[3]  = {150, -90, 30};   // 轮子滚动方向角 = φ + 90°，单位度
const float   WHEEL_R = 0.029;            // 58mm 全向轮半径 m
const float   BASE_R  = 0.0833;           // = cad/lekiwi_cad.py 输出的 R_WHEEL / 1000
const float   MAX_RAW = 3000;             // 舵机速度上限 steps/s（58mm 轮 ≈ 0.13 m/s）

float SPEED = 0.10;   // 按键平移速度 m/s
float TURN  = 60;     // 按键转速 deg/s

// ===== 波浪环电机 + LED =====
const int RING_PIN = 5;
const int LED_PIN  = 3;
int  ringPWM  = 160;          // 按键模式的波浪环速度 0–255
int  ringMode = 0;            // 按键模式：0 跟着车走  1 一直转  2 不转
bool moving   = false;
bool ledOn    = true;
int  ledLevel = 255;          // 底光亮度 0–255

// ===== 网页模式 =====
const unsigned long WATCHDOG_MS = 500;
bool webMode = false;         // 收到 M 命令后为 true；按任何按键或看门狗触发后回到 false
unsigned long lastCmdMs = 0;
char lineBuf[64];
uint8_t lineLen = 0;
bool inLine = false;

void updateRing() {   // 只在按键模式用
  bool on = (ringMode == 1) || (ringMode == 0 && moving);
  analogWrite(RING_PIN, on ? ringPWM : 0);
}
void updateLed() { analogWrite(LED_PIN, ledOn ? ledLevel : 0); }

// ===== 额外舵机 =====
const int EXTRA_PIN  = 9;
const int EXTRA_STEP = 10;
int extraAngle = 90;

void bcastByte(uint8_t addr, uint8_t val) { st.writeByte(0xFE, addr, val); delay(5); }

// 让舵机进入「轮子模式」并上力。舵机断电再通电会忘掉这些设置（编号不会忘），
// 所以除了开机，每次「从停变成动」时也重新发一遍（最多 1 秒一次），
// 一直在动的时候每 3 秒也再发一遍（屏幕互动时车一直在动，中途插 12V 也能醒过来）。
// 这样先插 USB、后插 12V 也没关系。
const char* FW_VERSION = "LEKIWI V3.2";
unsigned long lastInitMs = 0;
bool wheelsMoving = false;
void initServos() {
  bcastByte(SMS_STS_TORQUE_ENABLE, 0);  // 卸力
  bcastByte(SMS_STS_MODE, 1);           // 轮子模式（连续转）
  bcastByte(SMS_STS_ACC, 50);           // 加速度
  bcastByte(SMS_STS_TORQUE_ENABLE, 1);  // 上力
  lastInitMs = millis();
}

// 只发轮速，不管波浪环
void sendWheels(float x, float y, float turnDeg) {   // x 前进, y 向左, turn 逆时针
  bool nowMoving = (x != 0 || y != 0 || turnDeg != 0);
  if (nowMoving && !wheelsMoving && millis() - lastInitMs > 1000) initServos();
  else if (nowMoving && millis() - lastInitMs > 3000) initServos();
  wheelsMoving = nowMoving;
  float th = turnDeg * DEG_TO_RAD;
  float raw[3], m = 0;
  for (int i = 0; i < 3; i++) {
    float a = ANG[i] * DEG_TO_RAD;
    float v = cos(a) * x + sin(a) * y + BASE_R * th;      // 轮子线速度 m/s
    raw[i] = (v / WHEEL_R) * RAD_TO_DEG * 4096.0 / 360.0; // → steps/s
    if (fabs(raw[i]) > m) m = fabs(raw[i]);
  }
  float k = (m > MAX_RAW) ? MAX_RAW / m : 1.0;           // 超速时三个轮子等比例缩小
  uint8_t buf[6];
  for (int i = 0; i < 3; i++) {
    int s = (int)(raw[i] * k);
    uint16_t u = (s < 0) ? ((uint16_t)(-s) | 0x8000) : (uint16_t)s;   // STS：第 15 位 = 方向
    buf[i * 2] = u & 0xFF; buf[i * 2 + 1] = u >> 8;
  }
  st.syncWrite(IDS, 3, SMS_STS_GOAL_SPEED_L, buf, 2);   // 一条命令同时发给 3 个舵机，不回话
}

// 按键模式：发轮速 + 按 ringMode 管波浪环
void drive(float x, float y, float turnDeg) {
  webMode = false;
  sendWheels(x, y, turnDeg);
  moving = (x != 0 || y != 0 || turnDeg != 0);
  updateRing();
}

void stopAll() {
  sendWheels(0, 0, 0);
  analogWrite(RING_PIN, 0);
  moving = false;
  webMode = false;
}

void setExtra(int angle) {
  extraAngle = constrain(angle, 0, 180);
  extra.write(extraAngle);
  Serial.print("extra servo = "); Serial.println(extraAngle);
}

// ===== 网页命令 =====
void handleLine(char* s) {
  char cmd = s[0];
  char* p = s + 1;
  if (cmd == 'M') {
    float vx = strtod(p, &p);
    float vy = strtod(p, &p);
    float wz = strtod(p, &p);
    char* q;
    long ring = strtol(p, &q, 10);
    bool hasRing = (q != p);
    vx = constrain(vx, -0.2, 0.2);
    vy = constrain(vy, -0.2, 0.2);
    wz = constrain(wz, -180, 180);
    sendWheels(vx, vy, wz);
    if (hasRing) analogWrite(RING_PIN, constrain(ring, 0, 255));
    webMode = true;
    lastCmdMs = millis();
  } else if (cmd == 'L') {
    ledLevel = constrain(atoi(p), 0, 255);
    ledOn = ledLevel > 0;
    updateLed();
  } else if (cmd == 'X') {
    stopAll();
    Serial.println("stop");
  } else if (cmd == '?') {
    Serial.println(FW_VERSION);
  }
}

// ===== 单字符按键（和 v2 一样）=====
void handleKey(char c) {
  switch (c) {
    case 'w': drive( SPEED, 0, 0); Serial.println("前进"); break;
    case 's': drive(-SPEED, 0, 0); Serial.println("后退"); break;
    case 'a': drive(0,  SPEED, 0); Serial.println("左移"); break;
    case 'd': drive(0, -SPEED, 0); Serial.println("右移"); break;
    case 'q': drive(0, 0,  TURN);  Serial.println("左转"); break;
    case 'e': drive(0, 0, -TURN);  Serial.println("右转"); break;
    case ' ': drive(0, 0, 0);      Serial.println("停");   break;
    case 'j': setExtra(extraAngle - EXTRA_STEP); break;
    case 'l': setExtra(extraAngle + EXTRA_STEP); break;
    case 'k': setExtra(90); break;
    case 'r': ringMode = (ringMode + 1) % 3; webMode = false; updateRing();
              Serial.println(ringMode == 0 ? "波浪环：跟着车走" : ringMode == 1 ? "波浪环：一直转" : "波浪环：不转"); break;
    case '[': ringPWM = max(60, ringPWM - 20);  updateRing(); Serial.print("波浪环速度 "); Serial.println(ringPWM); break;
    case ']': ringPWM = min(255, ringPWM + 20); updateRing(); Serial.print("波浪环速度 "); Serial.println(ringPWM); break;
    case 'b': ledOn = !ledOn; if (ledOn && ledLevel == 0) ledLevel = 255; updateLed(); Serial.println(ledOn ? "底光：开" : "底光：关"); break;
  }
}

void setup() {
  Serial.begin(115200);
  while (!Serial && millis() < 3000);
  Serial1.begin(115200);
  st.pSerial = &Serial1;
  st.Level = 0;                         // 不等舵机回话
  delay(500);

  initServos();
  pinMode(RING_PIN, OUTPUT);
  pinMode(LED_PIN, OUTPUT);
  updateLed();
  drive(0, 0, 0);

  extra.attach(EXTRA_PIN);
  setExtra(90);

  Serial.print(FW_VERSION); Serial.println("（直连，只发不收）");
  Serial.println("w/s 前后  a/d 左右平移  q/e 左右转  空格 停");
  Serial.println("j/l 额外舵机 -/+10°   k 回中 90°");
  Serial.println("r 波浪环模式   [ ] 波浪环慢/快   b 底光开关");
  Serial.println("网页命令：M vx vy wz ring / L 亮度 / X 急停 / ?");
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (inLine) {                                   // 正在收一行网页命令
      if (c == '\n' || c == '\r') {
        lineBuf[lineLen] = 0;
        handleLine(lineBuf);
        inLine = false; lineLen = 0;
      } else if (lineLen < sizeof(lineBuf) - 1) {
        lineBuf[lineLen++] = c;
      }
      continue;
    }
    if (c == 'M' || c == 'L' || c == 'X' || c == '?') {   // 大写字母 / ? = 一行命令的开头
      inLine = true; lineLen = 0; lineBuf[lineLen++] = c;
      continue;
    }
    if (c == '\n' || c == '\r') continue;
    handleKey(c);                                   // 其它 = 单字符按键
  }

  // 看门狗：网页断了 / 卡了 → 停车
  if (webMode && millis() - lastCmdMs > WATCHDOG_MS) {
    stopAll();
    Serial.println("watchdog stop");
  }
}
