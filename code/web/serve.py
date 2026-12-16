#!/usr/bin/env python3
"""眼虫网站的本地服务器

  http://localhost:5178/robot.html   物理互动（机器人前视摄像头）
  http://localhost:5178/             屏幕互动（眼虫网页）

为什么比 `python3 -m http.server` 稳：
  1. 端口被占了不会报错退出，而是每 2 秒再试一次 —— 开几个都没关系，
     只有一个在真正服务，其它的待命；正在服务的那个关掉了，待命的马上接上。
  2. 不让浏览器缓存（改了代码刷新就是新的，不会一半新一半旧）。
  3. 只给本机访问（127.0.0.1 / ::1），同一个 Wi-Fi 的人看不到你的文件夹。

用法：python3 code/web/serve.py
"""
import functools
import os
import socket
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SITES = [
    (5178, HERE, "眼虫网页 / 物理互动"),
]


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store, must-revalidate")
        super().end_headers()

    def log_message(self, fmt, *args):  # 只打印错误，不刷屏
        pass

    def log_error(self, fmt, *args):
        sys.stderr.write("  ! %s\n" % (fmt % args))


class Server4(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class Server6(Server4):
    address_family = socket.AF_INET6


def keep_serving(port, directory, host, cls, label):
    handler = functools.partial(Handler, directory=directory)
    waiting_said = False
    say = host == "127.0.0.1"          # IPv4 / IPv6 各一个，只让一个说话
    while True:
        try:
            httpd = cls((host, port), handler)
        except OSError:
            if not waiting_said and say:
                print(f"  · {port} 已经有服务器在跑，这个窗口待命，它停了我就接上")
                waiting_said = True
            time.sleep(2)
            continue
        if say:
            print(f"  ✓ {label}: http://localhost:{port}/")
        waiting_said = False
        try:
            httpd.serve_forever()
        except Exception as e:  # 理论上不会到这里
            print("  ! 服务器出错，2 秒后重启：", e)
        finally:
            httpd.server_close()
        time.sleep(2)


def main():
    print("眼虫网站服务器（这个窗口别关；关了网站就打不开）\n")
    sites = list(SITES)
    # Claude 的预览工具会用 PORT 环境变量指定一个别的端口：在那个端口上也服务一份
    extra = os.environ.get("PORT", "")
    if extra.isdigit() and int(extra) != 5178:
        pick = sites[0]
        sites.append((int(extra), pick[1], pick[2] + "（预览）"))
    for port, directory, label in sites:
        if not os.path.isdir(directory):
            print(f"  ! 找不到文件夹 {directory}")
            continue
        for host, cls in (("127.0.0.1", Server4), ("::1", Server6)):
            threading.Thread(target=keep_serving, args=(port, directory, host, cls, label), daemon=True).start()
    time.sleep(0.5)
    print("\n  物理互动  http://localhost:5178/robot.html")
    print("  屏幕互动  http://localhost:5178/")
    print("\n  （用 Chrome 打开。按 Ctrl+C 或关掉窗口 = 停止）\n")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        print("\n已停止")


if __name__ == "__main__":
    main()
