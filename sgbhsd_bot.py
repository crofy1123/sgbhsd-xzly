"""
雪筑连营 · 屏幕自动落子（不读画布、不依赖油猴）

原理：
  1. 截取浏览器窗口的客户区像素（PIL.ImageGrab）；
  2. 在像素里定位 8×8 棋盘（舞台分割 + 网格线梯度拟合）；
  3. 识别每格内容（空 / 冰 / 红 / 绿 / 蓝）与托盘方块形状；
  4. 求解最优点（消行数、消掉的彩色格、低位、避免孤立洞）；
  5. 用 SendInput 拖拽落子（按下 → 多点移动 → 抬起），并自动校准落点偏移。

用法：
  python sgbhsd_bot.py --dry             只识别 + 给出建议，不动鼠标
  python sgbhsd_bot.py --dry --save a.png 同上，并把识别结果画到 a.png
  python sgbhsd_bot.py --moves 5          自动落 5 步
  python sgbhsd_bot.py                    一直打到无法落子为止
"""
import ctypes
import ctypes.wintypes as wt
import json
import math
import os
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageGrab

# ─────────────────────────── 常量 ───────────────────────────
GRID = 8
LIFT_CELLS = 2.0        # 拖拽时方块被画在手指上方约 2 格，落点判定用的是画出来的位置
DX_FIX = 0.0            # 列方向微调（格）
EMPTY_V = 0.52
DARKV = 0.45
SAT_MIN = 0.58
VAL_MIN = 0.55
COLOR_RATIO = 0.18
TRAY_GAP = 0.030        # 托盘起点 = 棋盘下沿 + 客户区高 * 该系数
GHOST_LIFT = 1.8        # 旧常量，保留兼容；实际用 ghost_lift() 按方块高度算


FAVOR_COLOR = None      # 本局当前收集得最少的颜色，评分时它的格子按 2 个算


def ghost_lift(piece):
    """手指要比「方块中心」再往下多少格，落点才正好压在目标行上。
       实测：1×1 → 0 格；3 格高的砖 → 1.8 格。与高度近似线性，
       即每多一行 +0.9 格（幽灵是贴着方块的，越高的砖离手指越远）。"""
    # 标定结论（拖到已知落点后回读盘面，误差为 0）：幽灵统一悬在手指上方 1.8 格，
    # 与砖块大小无关——手指放 dr + 方块中心偏移 + 1.8，落点就正好压在 dr。
    # 之前按 0.9×(行数-1) 或 0.47 分段都是被拖拽残影误导，会让 1×1 整体偏 2 行。
    return 1.8


# ---------- 落点偏差自学习 ----------
# 落子失败不一定是「这格不可放」，也可能幽灵比预期偏了半格/一格。
# 失败时依次试 (0,+1)(0,-1)(+1,0)(-1,0) 四个补偿位，把「哪种补偿能成」记进
# offset_learn.json 并跨局保留；样本足够后直接按最可信的补偿落子，
# 把「每次都要重试」变成「一次就对」。
OFFSET_FILE = "offset_learn.json"
OFFSET_STATS = {}


def load_offset_stats():
    global OFFSET_STATS
    try:
        with open(OFFSET_FILE, "r", encoding="utf-8") as f:
            OFFSET_STATS = {k: list(v) for k, v in json.load(f).items()}
        print(f"偏差表载入：{len(OFFSET_STATS)} 组样本")
    except Exception:
        OFFSET_STATS = {}


def save_offset_stats():
    try:
        with open(OFFSET_FILE, "w", encoding="utf-8") as f:
            json.dump(OFFSET_STATS, f, ensure_ascii=False)
    except Exception:
        pass


def record_offset(comp, ok):
    k = f"{comp[0]},{comp[1]}"
    n, s = OFFSET_STATS.get(k, [0, 0])
    OFFSET_STATS[k] = [n + 1, s + (1 if ok else 0)]
    save_offset_stats()
    print(f"   · 偏差样本 {k} → {'有效' if ok else '无效'} "
          f"({OFFSET_STATS[k][1]}/{OFFSET_STATS[k][0]})")


def best_offset(min_n=6, min_rate=0.55):
    """返回最可信的补偿 (dr,dc)；样本不足时返回 (0,0) 继续探索。"""
    best, best_rate, best_n = (0, 0), 0.0, 0
    for k, (n, s) in OFFSET_STATS.items():
        if n < min_n or k == "0,0":
            continue
        rate = s / float(n)
        if rate >= min_rate and rate > best_rate:
            best = tuple(int(x) for x in k.split(","))
            best_rate, best_n = rate, n
    return best, best_rate, best_n


def need_probe():
    """实测结论：上下左右四个补偿位的成功率都低于 55%（19 样本，上下为 0/11），
       说明失败不是幽灵偏移导致的，继续探测只是每次白花 8 秒。直接关闭。"""
    return False


def record_hand(bd_before, cells, colors, dc, dr, bd_after, fx=None, fy=None,
                piece=None, src_img=None):
    """阶段 0 · 模拟器校准取数。
    把每一手「落子前盘面 + 方块形状 + 落点 + 落子后盘面」追加到
    replay/hands.jsonl，之后用 replay.py 离线重放，逐条比对模拟器的预测结果。
    模拟器不一致率必须 <1%，否则后面所有训练都是在错的地基上盖楼。"""
    # 换局瞬间（上一局结束、下一局刚开）盘面会整体刷新，
    # 这种记录完全是脏数据（实测会产出「42 格不同」的假样本）。
    # 新增格数远多于方块本身格数时直接丢弃。
    try:
        _flat0 = [v for row in (bd_before.tolist() if hasattr(bd_before, "tolist")
                                else [list(r) for r in bd_before]) for v in row]
        _flat1 = [v for row in (bd_after.tolist() if hasattr(bd_after, "tolist")
                                else [list(r) for r in bd_after]) for v in row]
        _add_n = sum(1 for a, b in zip(_flat0, _flat1) if a == 0 and b != 0)
        if _add_n > len(cells) + 2:
            return
    except Exception:
        pass
    # 顺手采集「整块方块」模板：形状由真实落格确定（不是猜的），
    # 从落子前那张图的托盘位置裁出整块，存成 templates/<形状>.png。
    try:
        if piece is not None and src_img is not None and len(cells) == len(colors):
            import hashlib
            from PIL import Image as _Img
            _step = float(piece.get("step") or 0)
            _key = "_".join(f"{c}{r}" for c, r in sorted(cells))
            if _step > 4 and _key:
                _w = int(round(_step * (max(c for c, _ in cells) + 1)))
                _h = int(round(_step * (max(r for _, r in cells) + 1)))
                _x = int(round(piece["x"])); _y = int(round(piece["y"]))
                if _w >= 8 and _h >= 8 and 0 <= _x and 0 <= _y \
                        and _y + _h <= src_img.shape[0] and _x + _w <= src_img.shape[1]:
                    os.makedirs("templates", exist_ok=True)
                    _crop = src_img[_y:_y + _h, _x:_x + _w]
                    _path = os.path.join("templates", f"{_key}.png")
                    if not os.path.exists(_path):
                        _Img.fromarray(_crop).save(_path)
    except Exception:
        pass
    try:
        os.makedirs("replay", exist_ok=True)
        # 预算这一手会不会消行：不消行的样本专门用来验证「形状 + 落点」，
        # 消行的样本单独验证消除规则，两件事混在一起永远说不清谁错了。
        _pred = apply_move(bd_before,
                           {"cells": [tuple(c) for c in cells], "colors": list(colors)},
                           int(dc), int(dr))
        # 校准样本的输入必须是真值：托盘识别偶尔会把 4 格 L 形读成 5 格
        # （blob 混进相邻格），用它去校验模拟器就变成「拿错的题考对的答案」。
        # 未消行时，用「落子后实际新增的格子」反推真实形状和颜色。
        if _pred is not None and _pred["lines"] == 0:
            _added = [(r, c) for r in range(GRID) for c in range(GRID)
                      if bd_before[r][c] == 0 and bd_after[r][c] != 0]
            if _added and len(_added) != len(cells):
                cells = [(c - int(dc), r - int(dr)) for r, c in _added]
                colors = [bd_after[r][c] for r, c in _added]
            elif _added and len(_added) == len(cells):
                # 格数对得上，但颜色可能读错（托盘白块判成冰砖或反之）。
                # 落子后盘面上的实际值才是真值，直接用它覆盖。
                _by_pos = {(r, c): bd_after[r][c] for r, c in _added}
                colors = [_by_pos.get((int(dr) + r0, int(dc) + c0), col)
                          for (c0, r0), col in zip(cells, colors)]
        with open(os.path.join("replay", "hands.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "board": bd_before.tolist() if hasattr(bd_before, "tolist")
                else [list(r) for r in bd_before],
                "cells": [list(c) for c in cells],
                "colors": list(colors),
                "dc": int(dc), "dr": int(dr),
                "lines_pred": (_pred or {}).get("lines", -1),
                "fx": None if fx is None else round(float(fx), 1),
                "fy": None if fy is None else round(float(fy), 1),
                "after": bd_after.tolist() if hasattr(bd_after, "tolist")
                else [list(r) for r in bd_after],
            }, ensure_ascii=False) + "\n")
    except Exception:
        pass

WINDOW_TITLE_HINT = "三国冰河时代"


# ─────────────────────────── Win32 ───────────────────────────
user32 = ctypes.windll.user32


def dpi_aware():
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            user32.SetProcessDPIAware()
        except Exception:
            pass


class RECT(ctypes.Structure):
    _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long),
                ("right", ctypes.c_long), ("bottom", ctypes.c_long)]


class POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


def find_window(hint=WINDOW_TITLE_HINT):
    found = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, wt.HWND, wt.LPARAM)
    def cb(hwnd, _):
        if not user32.IsWindowVisible(hwnd):
            return True
        n = user32.GetWindowTextLengthW(hwnd)
        if n <= 0:
            return True
        buf = ctypes.create_unicode_buffer(n + 1)
        user32.GetWindowTextW(hwnd, buf, n + 1)
        cls = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(hwnd, cls, 256)
        if hint in buf.value and cls.value.startswith("Chrome_WidgetWin"):
            found.append((hwnd, buf.value, cls.value))
        return True

    user32.EnumWindows(cb, 0)
    if not found:
        return None
    return found[0][0]


def activate(hwnd):
    """把浏览器提到最前。注意两个坑：
       1) 不要无条件 ShowWindow(SW_RESTORE)，会把已最大化的窗口还原成小窗；
       2) 后台进程直接 SetForegroundWindow 常被系统拒绝（聊天窗会一直盖在上面），
          所以失败时用 TOPMOST/NOTOPMOST 强推一次。"""
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, 9)          # SW_RESTORE
    user32.SetForegroundWindow(hwnd)
    time.sleep(0.2)
    if user32.GetForegroundWindow() != hwnd:
        HWND_TOPMOST, HWND_NOTOPMOST = -1, -2
        SWP_NOSIZE, SWP_NOMOVE, SWP_SHOWWINDOW = 0x0001, 0x0002, 0x0040
        flags = SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW
        user32.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, flags)
        user32.SetWindowPos(hwnd, HWND_NOTOPMOST, 0, 0, 0, 0, flags)
        user32.SetForegroundWindow(hwnd)
    time.sleep(0.3)


def client_box(hwnd):
    """客户区在屏幕上的物理像素矩形 (x, y, w, h)。"""
    rc = RECT()
    user32.GetClientRect(hwnd, ctypes.byref(rc))
    pt = POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(pt))
    return pt.x, pt.y, rc.right - rc.left, rc.bottom - rc.top


# ─────────────────────────── 鼠标 ───────────────────────────
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_ABSOLUTE = 0x8000
MOUSEEVENTF_VIRTUALDESK = 0x4000


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", ctypes.c_long), ("dy", ctypes.c_long),
                ("mouseData", ctypes.c_ulong), ("dwFlags", ctypes.c_ulong),
                ("time", ctypes.c_ulong), ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong))]


class INPUT(ctypes.Structure):
    _fields_ = [("type", ctypes.c_ulong), ("mi", MOUSEINPUT)]


def _send(flags, x=None, y=None):
    mi = MOUSEINPUT()
    mi.dwFlags = flags
    if x is not None:
        vx = user32.GetSystemMetrics(76)
        vy = user32.GetSystemMetrics(77)
        sw = max(1, user32.GetSystemMetrics(78) - 1)
        sh = max(1, user32.GetSystemMetrics(79) - 1)
        mi.dx = int(round((x - vx) * 65535 / sw))
        mi.dy = int(round((y - vy) * 65535 / sh))
        mi.dwFlags |= MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK
    inp = INPUT(type=0, mi=mi)
    user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))


def mouse_to(x, y):
    _send(MOUSEEVENTF_MOVE, x, y)


def drag(p0, p1, steps=18, hold=0.02):
    x0, y0 = p0
    x1, y1 = p1
    mouse_to(x0, y0)
    time.sleep(0.05)
    _send(MOUSEEVENTF_LEFTDOWN)
    time.sleep(0.05)
    for i in range(1, steps + 1):
        t = i / steps
        mouse_to(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t)
        time.sleep(hold)
    for _ in range(3):
        mouse_to(x1, y1)
        time.sleep(0.04)
    _send(MOUSEEVENTF_LEFTUP)
    time.sleep(0.08)


def press_key(vk, hold=0.05):
    user32.keybd_event(vk, 0, 0, 0)
    time.sleep(hold)
    user32.keybd_event(vk, 0, 2, 0)


VK_F11 = 0x7A


# ── 全局热键（轮询 GetAsyncKeyState，不需要独立线程/消息循环）──
VK_F7, VK_F8, VK_F9 = 0x76, 0x77, 0x78


class Hotkeys:
    """F7 强制重开一局 / F8 暂停·继续 / F9 停止脚本。
       边沿触发：按住不会连续响应。"""

    def __init__(self):
        self.paused = False
        self.stop = False
        self.restart = False
        self._down = {}

    def _edge(self, vk):
        down = bool(user32.GetAsyncKeyState(vk) & 0x8000)
        was = self._down.get(vk, False)
        self._down[vk] = down
        return down and not was

    def poll(self, quiet=False):
        if self._edge(VK_F8):
            self.paused = not self.paused
            print("⏸ 已暂停，按 F8 继续" if self.paused
                  else "▶ 继续运行")
        if self._edge(VK_F9):
            self.stop = True
            print("⏹ 收到 F9，停止")
        if self._edge(VK_F7):
            self.restart = True
            print("🔄 收到 F7，本局结束后重开")
        if self.paused and not self.stop and not quiet:
            pass
        return self

    def nap(self, sec):
        """可被热键打断的等待。"""
        end = time.time() + sec
        while time.time() < end:
            self.poll()
            if self.stop:
                return
            time.sleep(0.05)
        while self.paused and not self.stop:
            self.poll()
            time.sleep(0.1)


# ─────────────────────────── 图像 ───────────────────────────
def grab(box):
    x, y, w, h = box
    img = ImageGrab.grab(bbox=(x, y, x + w, y + h), all_screens=True)
    return np.asarray(img.convert("RGB")).astype(np.uint8)


def stage_range(lum):
    col = lum.mean(axis=0)
    bright = col > 26
    best, cur = (0, lum.shape[1] - 1), -1
    bestlen = -1
    for x in range(len(bright)):
        if bright[x] and cur < 0:
            cur = x
        elif not bright[x] and cur >= 0:
            if x - cur > bestlen:
                bestlen, best = x - cur, (cur, x - 1)
            cur = -1
    if cur >= 0 and len(bright) - cur > bestlen:
        best = (cur, len(bright) - 1)
    return best


def fit_axis(prof, lo, hi, g=GRID):
    """在 [lo,hi] 附近拟合 g 条等距线的起点与间距，返回 (能量, 起点, 间距)。"""
    n = len(prof)
    best = None
    guess = (hi - lo) / g
    step = guess * 0.86
    while step <= guess * 1.14:
        o = lo - step * 0.5
        while o <= lo + step * 0.5:
            v = 0.0
            for k in range(g + 1):
                p = int(round(o + k * step))
                if 0 <= p < n:
                    v += prof[p]
            v /= (g + 1)
            if best is None or v > best[0]:
                best = (v, o, step)
            o += 1.0
        step += 0.15
    return best


def longest_run(flags, min_len):
    best, cur = None, -1
    for i, v in enumerate(flags):
        if v and cur < 0:
            cur = i
        elif not v and cur >= 0:
            if i - cur >= min_len and (best is None or i - cur > best[1] - best[0]):
                best = (cur, i - 1)
            cur = -1
    if cur >= 0 and len(flags) - cur >= min_len:
        if best is None or len(flags) - cur > best[1] - best[0]:
            best = (cur, len(flags) - 1)
    return best


CALIB_PATH = "board_calib.json"
CALIB = None
CALIB_REF = [2560.0, 1400.0]      # 标定时的客户区尺寸（自适应缩放用）


def load_calib():
    """读取标定。支持新旧两种格式：
       旧：{x0,y0,cw,ch}（默认按 2560×1400 采集）
       新：额外带 ref_w/ref_h，换分辨率时按比例缩放即可，不用重新标定。"""
    global CALIB, CALIB_REF
    try:
        with open(CALIB_PATH, "r", encoding="utf-8") as f:
            d = json.load(f)
        CALIB = {k: float(d[k]) for k in ("x0", "y0", "cw", "ch")}
        CALIB_REF = [float(d.get("ref_w", 2560.0)), float(d.get("ref_h", 1400.0))]
        return CALIB
    except Exception:
        CALIB = None
        return None


def anchor_grid(lum, g):
    """用棋盘外框重新锚定网格：外框是画面里最强的直线，且左右/上下对称，
       所以取「上边+下边」的中点作为棋盘中心，可消掉外框厚度的偏置。
       格宽格高沿用标定值（很稳），只修正整体平移——实测棋盘会上下漂 0.5~1 行。"""
    H, W = lum.shape
    cw, ch = g["cw"], g["ch"]
    x0, y0 = g["x0"], g["y0"]
    gx = np.abs(np.diff(lum, axis=1))
    gy = np.abs(np.diff(lum, axis=0))
    ya = int(max(0, y0 - 1.4 * ch))
    yb = int(min(H, y0 + 9.4 * ch))
    xa = int(max(0, x0 - 1.4 * cw))
    xb = int(min(W, x0 + 9.4 * cw))
    if yb - ya < 100 or xb - xa < 100:
        return g
    profY = gy[:, xa:xb].sum(axis=1)
    profX = gx[ya:yb, :].sum(axis=0)

    def peak(prof, lo, hi):
        lo = int(max(0, lo)); hi = int(min(len(prof) - 1, hi))
        if hi - lo < 3:
            return None
        seg = prof[lo:hi]
        return lo + int(np.argmax(seg))

    t = peak(profY, y0 - 1.0 * ch, y0 + 0.55 * ch)
    b = peak(profY, y0 + 7.45 * ch, y0 + 9.0 * ch)
    l = peak(profX, x0 - 1.0 * cw, x0 + 0.55 * cw)
    r = peak(profX, x0 + 7.45 * cw, x0 + 9.0 * cw)

    out = dict(g)
    if t is not None and b is not None and b - t > 6 * ch:
        span = (b - t) / GRID
        if 0.94 * ch < span < 1.08 * ch:
            ny = (t + b) / 2.0 - 4.0 * ch
            if abs(ny - y0) < 1.3 * ch:
                out["y0"] = ny
    if l is not None and r is not None and r - l > 6 * cw:
        span = (r - l) / GRID
        if 0.94 * cw < span < 1.08 * cw:
            nx = (l + r) / 2.0 - 4.0 * cw
            if abs(nx - x0) < 1.3 * cw:
                out["x0"] = nx
    out["anchored"] = True
    return out


def _grid_line_score(lum, g):
    """候选网格的可信度：9 条网格线处的梯度能量 ÷ 8 个格心处的梯度能量。
       对齐正确时线在峰上、格心平坦，比值明显 > 1；错位时接近 1。"""
    H, W = lum.shape
    x0, y0 = g["x0"], g["y0"]
    cw, ch = g["cw"], g["ch"]
    x1, y1 = x0 + GRID * cw, y0 + GRID * ch
    if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
        return -1.0
    gx = np.abs(np.diff(lum, axis=1))
    gy = np.abs(np.diff(lum, axis=0))
    profX = gx[int(y0):int(y1), :].sum(axis=0)
    profY = gy[:, int(x0):int(x1)].sum(axis=1)
    on = off = 0.0
    for i in range(GRID + 1):
        px, py = int(round(x0 + i * cw)), int(round(y0 + i * ch))
        if 0 <= px < len(profX):
            on += profX[px]
        if 0 <= py < len(profY):
            on += profY[py]
    for i in range(GRID):
        px, py = int(round(x0 + (i + 0.5) * cw)), int(round(y0 + (i + 0.5) * ch))
        if 0 <= px < len(profX):
            off += profX[px]
        if 0 <= py < len(profY):
            off += profY[py]
    return on / max(1.0, off)


def find_grid(img, force_detect=False):
    """定位 8×8 网格。
       用「梳状滤波」拟合网格线：候选位置在 9 条线上取梯度能量，同时在 8 个格心处
       扣掉梯度能量（格心应当平坦）。比单纯取最大能量稳得多——后者会把格子数错。"""
    lum = img.mean(axis=2)
    H, W = lum.shape
    sx1, sx2 = stage_range(lum)
    sw = sx2 - sx1 + 1
    if sw < 100:
        return None

    if CALIB and not force_detect:
        # 标定是在 CALIB_REF 尺寸下做的。窗口尺寸变了有两种可能：
        #   a) 游戏画布随窗口等比缩放 → 用 min(W/ref_w, H/ref_h) 缩放标定；
        #   b) 游戏画布固定尺寸、只是周围留黑边 → 用原始 k=1。
        # 两者都算一遍「网格线是否真的压在梯度峰上」，取更像的那个。
        k_auto = min(W / CALIB_REF[0], H / CALIB_REF[1])
        cands = []
        for k in sorted({round(k_auto, 4), 1.0}):
            gg = {
                "x0": W / 2.0 - 4.0 * (CALIB["cw"] * k),
                "y0": CALIB["y0"] * k,
                "cw": CALIB["cw"] * k,
                "ch": CALIB["ch"] * k,
                "scale": k,
            }
            cands.append((_grid_line_score(lum, gg), k, gg))
        _, k, g = max(cands, key=lambda t: t[0])
        # 说明：这里曾经尝试逐帧微调起点，但网格线能量容易被计数器和托盘干扰，
        # 反而会漂得更远，所以保持固定标定值（board_calib.json）。
        gx = np.abs(np.diff(lum, axis=1))
        gy = np.abs(np.diff(lum, axis=0))
        ya = int(max(0, g["y0"] - g["ch"]))
        yb = int(min(H, g["y0"] + GRID * g["ch"] + g["ch"]))
        xa = int(max(0, g["x0"] - g["cw"]))
        xb = int(min(W, g["x0"] + GRID * g["cw"] + g["cw"]))
        profX = gx[ya:yb, :].sum(axis=0)
        profY = gy[:, xa:xb].sum(axis=1)

        def best_origin(prof, base, pitch, span=0.7):
            best = None
            o = base - pitch * span
            while o <= base + pitch * span:
                v = 0.0
                for kk in range(GRID + 1):
                    p2 = int(round(o + kk * pitch))
                    if 0 <= p2 < len(prof):
                        v += prof[p2]
                for kk in range(GRID):
                    p2 = int(round(o + (kk + 0.5) * pitch))
                    if 0 <= p2 < len(prof):
                        v -= 0.45 * prof[p2]
                if best is None or v > best[0]:
                    best = (v, o)
                o += 0.5
            return best[1] if best else base

        # g["x0"] = best_origin(profX, g["x0"], g["cw"])
        # g["y0"] = best_origin(profY, g["y0"], g["ch"])
        g = anchor_grid(lum, g)
        g["stage"] = (int(sx1), int(sx2), 0, int(H - 1))
        g["w"] = g["cw"] * GRID
        g["h"] = g["ch"] * GRID
        g["energy"] = (0.0, 0.0)
        g["bbox"] = (int(g["x0"]), int(g["y0"]),
                     int(g["x0"] + g["w"]), int(g["y0"] + g["h"]))
        return g

    # 纵向先粗定位棋盘：深色行
    sub = lum[:, max(0, sx1):min(W, sx2 + 1)]
    dark = sub < 95
    rowfrac = dark.mean(axis=1)
    rr = longest_run(rowfrac > 0.15, max(20, int(H * 0.15)))
    if rr is None:
        return None
    ya, yb = rr

    gx = np.abs(np.diff(lum, axis=1))
    gy = np.abs(np.diff(lum, axis=0))
    profX = gx[max(0, ya):min(H, yb), :].sum(axis=0)
    profY = gy[:, max(0, sx1):min(W, sx2)].sum(axis=1)

    def comb(prof, lo, hi, span):
        """在 [lo,hi] 内拟合 G 条线，返回 (score, origin, pitch)。"""
        best = None
        guess = (hi - lo) / GRID
        pitch = guess * 0.92
        while pitch <= guess * 1.08:
            o = lo - pitch * 0.5
            while o <= lo + pitch * 0.5:
                on = 0.0
                off = 0.0
                for k in range(GRID + 1):
                    p = int(round(o + k * pitch))
                    if 0 <= p < len(prof):
                        on += prof[p]
                for k in range(GRID):
                    p = int(round(o + (k + 0.5) * pitch))
                    if 0 <= p < len(prof):
                        off += prof[p]
                s = on / (GRID + 1) - 0.55 * off / GRID
                if best is None or s > best[0]:
                    best = (s, o, pitch)
                o += 0.5
            pitch += 0.1
        return best

    # 横向：棋盘约等于舞台宽的 87%，居中
    w0 = sw * 0.8746
    cx1 = sx1 + (sw - w0) / 2.0
    bx = comb(profX, cx1, cx1 + w0, w0)
    # 纵向：用深色行范围作为上下界
    by = comb(profY, ya, yb + 1, yb - ya)

    return {
        "stage": (int(sx1), int(sx2), int(ya), int(yb)),
        "x0": bx[1], "y0": by[1],
        "cw": bx[2], "ch": by[2],
        "w": bx[2] * GRID, "h": by[2] * GRID,
        "energy": (bx[0], by[0]),
        "bbox": (int(cx1), int(ya), int(cx1 + w0), int(yb)),
    }


def classify(patch):
    a = patch.astype(np.float32) / 255.0
    mx = a.max(axis=2)
    mn = a.min(axis=2)
    v = mx
    s = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    vmean = float(v.mean())
    dark = float((v < DARKV).mean())
    if dark > 0.55 or vmean < EMPTY_V:
        return 0
    m = (s > SAT_MIN) & (v > VAL_MIN)
    ratio = float(m.mean())
    if ratio > COLOR_RATIO:
        rgb = (patch[m].astype(np.float32)).mean(axis=0)
        r, g, b = rgb
        if b >= r and b >= g:
            return "B"
        if g >= r and g >= b:
            return "G"
        return "R"
    # 同为「非空」的格子其实分两种：浅蓝冰砖 / 带冰晶纹理的冻格（消行时原地不动），
    # 与纯白物资块（消行时被收走）。不区分就会把消行结果整体算错。
    # 实测色差 B-R：冰 76~84，物资 31~44，中间没有样本，取 60 作阈值。
    rgb_all = patch.reshape(-1, 3).astype(np.float32).mean(axis=0)
    if float(rgb_all[2] - rgb_all[0]) >= 60.0:
        return 1     # 冰砖 / 冻格：阻挡但不可收
    return 2         # 物资块：消行时会被收走


def read_board(img, g):
    """每格取 5 个采样点投票。
       单点取样时，盘面很密（空位 <15）的情况下偶尔会把已占格读成空，
       脚本就会反复往同一个不可放的位置拖，失败率能到 50% 以上。"""
    cw, ch = g["cw"], g["ch"]
    bw = max(3, int(cw * 0.30))
    bh = max(3, int(ch * 0.30))
    offs = ((0.0, 0.0), (-0.16, 0.0), (0.16, 0.0), (0.0, -0.16), (0.0, 0.16))
    board = []
    for r in range(GRID):
        row = []
        for c in range(GRID):
            votes = {}
            for (dx, dy) in offs:
                cx = int(g["x0"] + (c + 0.5 + dx) * cw)
                cy = int(g["y0"] + (r + 0.5 + dy) * ch)
                p = img[cy - bh // 2:cy + bh // 2, cx - bw // 2:cx + bw // 2]
                if not p.size:
                    continue
                k = classify(p)
                votes[k] = votes.get(k, 0) + 1
            if not votes:
                row.append(0)
                continue
            colors = {k: v for k, v in votes.items() if k != 0}
            if sum(colors.values()) > 2:          # 5 点里 3 点非空 → 判定已占
                row.append(max(colors, key=colors.get))
            else:
                row.append(0)
        board.append(row)
    return board


def board_confidence(board):
    filled = sum(1 for row in board for v in row if v != 0)
    return filled


def _cell_bright(region_v, cx, cy, step):
    """返回 (格子内部平均亮度, 外圈背景亮度)；用来判断这个半格有没有冰。
       两种画风里冰块都比背景亮（冰雪关 236 vs 200，沙棕关 240 vs 205）。"""
    h = max(3, int(step * 0.30))
    r0 = int(step * 0.38)
    r1 = int(step * 0.54)
    H, W = region_v.shape
    if cy - h < 0 or cx - h < 0 or cy + h >= H or cx + h >= W:
        return None
    y0, y1 = max(0, cy - r1), min(H, cy + r1 + 1)
    x0, x1 = max(0, cx - r1), min(W, cx + r1 + 1)
    sub = region_v[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    rr = np.hypot(yy - cy, xx - cx)
    ring = (rr >= r0) & (rr <= r1)
    if ring.sum() < 12:
        return None
    core = float(region_v[cy - h:cy + h, cx - h:cx + h].mean())
    bg = float(sub[ring].mean())
    # 同时给出“边框强度”：冰块/格子都有明显描边，背景没有
    gy2 = np.abs(np.diff(sub, axis=0)).sum()
    gx2 = np.abs(np.diff(sub, axis=1)).sum()
    edge = (gy2 + gx2) / max(1, sub.size)
    return core, bg, edge


def read_tray_tokens(img, g):
    """以“彩色物资”为锚找托盘方块——这样换画风也能认（冰格颜色会变，物资颜色不变）。"""
    H, W = img.shape[:2]
    top = int(g["y0"] + g["h"] + H * TRAY_GAP)
    if top >= H - 20:
        return []
    region = img[top:, :, :]
    rh, rw = region.shape[:2]
    a = region.astype(np.float32) / 255.0
    mx = a.max(axis=2)
    mn = a.min(axis=2)
    v = mx
    sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    token = (sat > 0.42) & (v > 0.30) & (v < 0.995)

    # token 连通域（粗网格）
    STEP = 4
    hh, ww = rh // STEP, rw // STEP
    small = token[:hh * STEP, :ww * STEP].reshape(hh, STEP, ww, STEP).sum(axis=(1, 3)) >= 6
    seen = np.zeros_like(small, dtype=bool)
    tokens = []
    for sy in range(hh):
        for sx in range(ww):
            if not small[sy, sx] or seen[sy, sx]:
                continue
            stack = [(sy, sx)]
            seen[sy, sx] = True
            minx = maxx = sx; miny = maxy = sy; cnt = 0
            while stack:
                cy, cx = stack.pop(); cnt += 1
                minx = min(minx, cx); maxx = max(maxx, cx)
                miny = min(miny, cy); maxy = max(maxy, cy)
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < hh and 0 <= nx < ww and small[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True
                            stack.append((ny, nx))
            wpx = (maxx - minx + 1) * STEP
            hpx = (maxy - miny + 1) * STEP
            if cnt < 12 or wpx < 14 or hpx < 14 or wpx > 90 or hpx > 90:
                continue
            cx = (minx + maxx + 1) * STEP / 2.0
            cy = (miny + maxy + 1) * STEP / 2.0
            patch = region[max(0, int(cy) - 6):int(cy) + 6, max(0, int(cx) - 6):int(cx) + 6]
            if patch.size == 0:
                continue
            rgb = patch.reshape(-1, 3).astype(np.float32).mean(axis=0)
            b_, g_, r_ = rgb
            col = "B" if (b_ >= r_ and b_ >= g_) else ("G" if g_ >= r_ else "R")
            tokens.append({"cx": cx, "cy": cy, "col": col})
    if not tokens:
        return []

    step = g["cw"] / 2.0
    vv = region.astype(np.float32).mean(axis=2)
    # 以每个 token 为中心，向四周（含自身）扩出所属方块的格子
    pieces = []
    used = set()
    for i, tk in enumerate(tokens):
        if i in used:
            continue
        group = [i]
        used.add(i)
        for j in range(i + 1, len(tokens)):
            if j in used:
                continue
            if (abs(tokens[j]["cx"] - tk["cx"]) < step * 2.2 and
                    abs(tokens[j]["cy"] - tk["cy"]) < step * 2.2):
                group.append(j)
                used.add(j)
        gx = sum(tokens[k]["cx"] for k in group) / len(group)
        gy = sum(tokens[k]["cy"] for k in group) / len(group)
        cells = {}
        for k in group:
            cc = int(round((tokens[k]["cx"] - gx) / step))
            rr = int(round((tokens[k]["cy"] - gy) / step))
            cells[(cc, rr)] = tokens[k]["col"]
        # 从 token 出发做 BFS，只往「相邻且比周围亮」的半格扩张——
        # 整块冰块必然是连通的，这样不会像全窗口扫描那样到处误吃。
        queue = list(cells.keys())
        limit = 6
        while queue and len(cells) < limit:
            cc0, rr0 = queue.pop(0)
            for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                cc, rr = cc0 + dc, rr0 + dr
                if (cc, rr) in cells or abs(cc) > 3 or abs(rr) > 3:
                    continue
                cx = int(gx + cc * step)
                cy = int(gy + rr * step)
                got = _cell_bright(vv, cx, cy, step)
                if got is None:
                    continue
                core, bg, edge = got
                if (core - bg) > 6.0 or edge > 1.6:
                    cells[(cc, rr)] = 1
                    queue.append((cc, rr))
        if not cells:
            continue
        minc = min(c for c, _ in cells); maxc = max(c for c, _ in cells)
        minr = min(r for _, r in cells); maxr = max(r for _, r in cells)
        norm = [((c - minc, r - minr), col) for (c, r), col in cells.items()]
        norm.sort(key=lambda t: (t[0][1], t[0][0]))
        pieces.append({
            "x": int(gx + (minc - 0.5) * step),
            "y": top + int(gy + (minr - 0.5) * step),
            "step": step,
            "cells": [c for c, _ in norm],
            "colors": [col for _, col in norm],
            "pc": maxc - minc + 1,
            "pr": maxr - minr + 1,
        })
    pieces = [p for p in pieces if _piece_is_plausible(p)]
    pieces.sort(key=lambda p: p["x"])
    # 注意：这里曾经在 pieces 为空时递归调用自己，会无限递归，已去掉
    return pieces[:4]



_TPL_CACHE = {}


def _load_templates():
    """载入 templates/ 下的整块模板。文件名就是形状，如 00_01_11 = [(0,0),(0,1),(1,1)]。"""
    global _TPL_CACHE
    if _TPL_CACHE:
        return _TPL_CACHE
    try:
        import cv2
        import glob
        from PIL import Image as _Img
    except Exception:
        return {}
    for f in sorted(glob.glob(os.path.join("templates", "*.png"))):
        try:
            key = os.path.splitext(os.path.basename(f))[0]
            parts = key.split("_")
            cells = [(int(t[0]), int(t[1])) for t in parts if len(t) >= 2]
            if not cells:
                continue
            arr = np.array(_Img.open(f).convert("RGB"))
            _TPL_CACHE[key] = (arr, cells)
        except Exception:
            continue
    return _TPL_CACHE


def read_pieces_template(img, g, thr=0.72):
    """用整块模板在托盘区找手牌。比纹理+连通域稳：形状是强特征，雪地不可能长成 L 形。"""
    tpls = _load_templates()
    if not tpls:
        return []
    try:
        import cv2
    except Exception:
        return []
    step = g["cw"] / 2.0
    # 托盘三个槽位是固定的（左/中/右），位置相对棋盘底边标定。
    # 只在槽位附近 ±2 格搜，噪声（棋盘底部格子、雪地纹理）直接排除掉一大半。
    slots = [(-0.45, 0.85), (2.55, 0.85), (5.95, 0.85)]
    hits = []
    for sx, sy in slots:
        cx = g["x0"] + sx * g["cw"]
        cy = g["y0"] + g["h"] + sy * g["cw"]
        px_lo = int(max(0, cx - step * 2.5))
        px_hi = int(min(img.shape[1] - 1, cx + step * 5.5))
        py_lo = int(max(0, cy - step * 1.2))
        py_hi = int(min(img.shape[0] - 1, cy + step * 3.2))
        if px_hi - px_lo < step * 2 or py_hi - py_lo < step:
            continue
        sub = cv2.cvtColor(img[py_lo:py_hi, px_lo:px_hi], cv2.COLOR_RGB2GRAY)
        for key, (arr, cells) in tpls.items():
            t = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
            if t.shape[0] > sub.shape[0] or t.shape[1] > sub.shape[1]:
                continue
            res = cv2.matchTemplate(sub, t, cv2.TM_CCOEFF_NORMED)
            ys, xs = np.where(res >= thr)
            for yy, xx in zip(ys.tolist(), xs.tolist()):
                hits.append((float(res[yy, xx]), px_lo + int(xx), py_lo + int(yy),
                             t.shape[1], t.shape[0], cells))
    if not hits:
        return []
    # 大块优先，同块区域被占了就不再匹配小块
    hits.sort(key=lambda t: (-t[3] * t[4], -t[0]))
    kept = []
    for sc, x, y, w, hh, cells in hits:
        dup = False
        for _, kx, ky, kw, kh, _ in kept:
            ox = max(0, min(x + w, kx + kw) - max(x, kx))
            oy = max(0, min(y + hh, ky + kh) - max(y, ky))
            if ox * oy > 0.30 * w * hh:
                dup = True
                break
        if not dup:
            kept.append((sc, x, y, w, hh, cells))

    out = []
    for sc, x, y, w, hh, cells in kept:
        out.append({"x": float(x), "y": float(y), "step": step,
                    "cells": list(cells), "colors": [1] * len(cells),
                    "pc": max(c for c, _ in cells) + 1,
                    "pr": max(r for _, r in cells) + 1,
                    "tpl_score": round(sc, 3)})
    out.sort(key=lambda p: p["x"])
    return out


def read_pieces(img, g, board=None):
    """托盘识别的统一入口。已知盘面时做一层校验：
       如果底部横带识别出的块全都放不进去，多半是把背景/插画认成了砖，
       这时改用竖排列队识别（高关卡的托盘在棋盘左下方）。"""
    ps = read_pieces_template(img, g)
    if not ps:
        ps = read_tray(img, g)
    # 实测：托盘识别会同时带出两类假块——
    #   x 贴棋盘左边缘的竖排（雪地纹理，抓取点永远是同一个，怎么拖都不动）、
    #   y 刚过棋盘底边一丁点的（其实是棋盘最底一行的冰砖）。
    # 真手牌实测都满足 x ≥ x0+0.55格、y ≥ 底边+0.75格，按这个筛。
    _fx = g["x0"] - g["cw"] * 2.0
    _fy = g["y0"] + g["h"] - g["cw"] * 3.0
    ps = [p for p in ps if p["x"] >= _fx and p["y"] >= _fy]
    if board is None or not ps:
        return ps
    if all(not _placements(board, ps, i) for i in range(len(ps))):
        for alt, how in ((read_tray_column(img, g), "竖排"),):
            if alt and any(_placements(board, alt, i) for i in range(len(alt))):
                print(f"   (底部托盘无可用落点 → 改用{how}识别)")
                return alt
        # 曾经这里还有一路「彩色锚点」兜底，但它会把棋盘底部的格子当成手牌
        # （实测一次冒出 6 个 1×1，全是假牌），拖过去必然失败并拖慢整局。
        # 现在直接保留 read_tray 的结果：放不进去就是真死局。
        return ps
    return ps


def read_tray(img, g):
    """托盘：冰格和雪地背景颜色几乎一样（实测 V 0.85~0.90 / S 0.15~0.20），
       所以不能靠颜色或边缘，改用「局部纹理强度」——冰格内部有明显的高光与描边，
       窗口内亮度标准差远高于平滑雪地（实测 13~40 vs 3~7）。"""
    from numpy.lib.stride_tricks import sliding_window_view

    H, W = img.shape[:2]
    # 托盘不一定在棋盘下沿之外：实测有的关卡把方队列在棋盘底部左侧，
    # 整块压在棋盘最后一行上（y≈棋盘底边-50），按「下沿+42」当起点就直接漏掉。
    # 这里把起点上提到「底边 - 3 格」，靠后面的形状/位置校验去筛。
    step0 = g["cw"] / 2.0
    top = int(g["y0"] + g["h"] + H * TRAY_GAP - step0 * 3.0)
    top = max(0, top)
    if top >= H - 6:
        return []
    step = g["cw"] / 2.0
    # 托盘只可能出现在棋盘左右各 1.5 格、下方 8.5 格之内。
    # 限定窗口既提速，也能避免大片雪地纹理被连成一个盖住托盘的大 blob
    # （之前全宽扫描时，整条雪地带会把竖排托盘一起吞掉）。
    x_lo = int(max(0, g["x0"] - g["cw"] * 1.5))
    x_hi = int(min(W, g["x0"] + g["w"] + g["cw"] * 1.5))
    y_hi = int(min(H, g["y0"] + g["h"] + step * 10.5))
    if y_hi - top < step or x_hi - x_lo < step:
        return []
    region = img[top:y_hi, x_lo:x_hi, :]
    lum = region.astype(np.float32).mean(axis=2)

    k = 11
    pad = k // 2
    ap = np.pad(lum, pad, mode="edge")
    win = sliding_window_view(ap, (k, k))
    sd = win.std(axis=(2, 3))

    gx = np.abs(np.diff(lum, axis=1))
    gy = np.abs(np.diff(lum, axis=0))
    gx = np.pad(gx, ((0, 0), (0, 1)))
    gy = np.pad(gy, ((0, 1), (0, 0)))
    grad = gx + gy

    mask = (sd > 9.0) | (grad > 20.0)

    # 粗网格连通域（降采样加速）
    STEP = 4
    hh, ww = mask.shape[0] // STEP, mask.shape[1] // STEP
    small = mask[:hh * STEP, :ww * STEP].reshape(hh, STEP, ww, STEP).sum(axis=(1, 3)) >= 3
    seen = np.zeros_like(small, dtype=bool)
    blobs = []
    for sy in range(hh):
        for sx in range(ww):
            if not small[sy, sx] or seen[sy, sx]:
                continue
            stack = [(sy, sx)]
            seen[sy, sx] = True
            minx = maxx = sx
            miny = maxy = sy
            while stack:
                cy, cx = stack.pop()
                minx = min(minx, cx); maxx = max(maxx, cx)
                miny = min(miny, cy); maxy = max(maxy, cy)
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < hh and 0 <= nx < ww and small[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True
                            stack.append((ny, nx))
            blobs.append((minx * STEP, miny * STEP, (maxx + 1) * STEP, (maxy + 1) * STEP))

    # 先丢掉噪点（单个冰格约 step 大小），再合并靠近的块。
    # 合并阈值要小于「独立方块之间的缝」（实测约 0.3 格），否则托盘里
    # 竖排的多个 1×1 会被粘成一根长条，形状全错。
    blobs = [b for b in blobs
             if (b[2] - b[0]) >= step * 0.6 and (b[3] - b[1]) >= step * 0.6]
    padm = step * 0.15
    merged = True
    while merged and len(blobs) > 1:
        merged = False
        for i in range(len(blobs)):
            for j in range(i + 1, len(blobs)):
                a, b = blobs[i], blobs[j]
                if (a[0] - padm < b[2] and b[0] - padm < a[2] and
                        a[1] - padm < b[3] and b[1] - padm < a[3]):
                    nb = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
                    if (nb[2] - nb[0]) > step * 6.5 or (nb[3] - nb[1]) > step * 6.5:
                        continue                     # 不要越并越大
                    blobs[i] = nb
                    blobs.pop(j)
                    merged = True
                    break
            if merged:
                break

    pieces = []
    for (bx1, by1, bx2, by2) in blobs:
        wpx, hpx = bx2 - bx1, by2 - by1
        if wpx < step * 0.7 or hpx < step * 0.7:
            continue
        if wpx > step * 6.5 or hpx > step * 6.5:
            continue
        # 左下「图鉴」/右下「战令」图标：偏下且紧贴区域两侧，排除。
        # 托盘本身可能是底部横排，也可能是棋盘左下角的竖排列队。
        rw = x_hi - x_lo
        if by1 > step * 2.2 and (bx1 < step * 1.0 or bx2 > rw - step * 1.0):
            continue
        pc = max(1, int(round(wpx / step)))
        pr = max(1, int(round(hpx / step)))
        # 手牌用完时，托盘位置会显示「下一批预览」，方块被缩到约 0.6 格大。
        # 那玩意儿拖不动，当成手牌会导致成片的「盘面未变化」。尺寸对不上就丢掉。
        if (wpx / pc) < step * 0.72 or (hpx / pr) < step * 0.72:
            continue
        if (wpx / pc) > step * 1.35 or (hpx / pr) > step * 1.35:
            continue
        # 方块贴图带描边，比 pc*step 略大 → 均分内缩，让格心对齐
        ox = bx1 + (wpx - pc * step) / 2.0
        oy = by1 + (hpx - pr * step) / 2.0
        # 托盘里的方块底下有一层投影，blob 会往下多包近半格，
        # 于是格心整体下沉、抓取点落到方块外面（1×1 最明显：连试 8 个落点全失败）。
        # 多出来的高度从顶部扣掉一半，把格心顶回方块里。
        if hpx > pr * step * 1.12:
            oy -= (hpx - pr * step) * 0.5
            if oy < 0:
                oy = 0.0        # 钳到区域顶端，否则减出来的 y 会跑进棋盘，
                                # 把棋盘底部的格子当成手牌（实测多出 4 个假手牌）
        if wpx > pc * step * 1.12:
            ox -= (wpx - pc * step) * 0.5
            if ox < 0:
                ox = 0.0
        cells, colors = [], []
        for r in range(pr):
            for c in range(pc):
                cx = ox + (c + 0.5) * step
                cy = oy + (r + 0.5) * step
                h = int(step * 0.26)
                y0, y1 = int(cy - h), int(cy + h)
                x0, x1 = int(cx - h), int(cx + h)
                if y0 < 0 or x0 < 0 or y1 >= sd.shape[0] or x1 >= sd.shape[1]:
                    continue
                core_sd = float(sd[y0:y1, x0:x1].mean())
                # 细胞边框：半径 ≈ 0.42*step 的环，边框处的梯度能区分「有格子/没格子」
                rr = step * 0.42
                half = int(rr + step * 0.18) + 1
                gyy, gxx = np.mgrid[-half:half + 1, -half:half + 1]
                dist = np.hypot(gyy, gxx)
                ring = (dist > rr * 0.80) & (dist < rr * 0.98)
                py, px = int(cy), int(cx)
                gp = grad[max(0, py - half):py + half + 1, max(0, px - half):px + half + 1]
                if gp.shape[0] != ring.shape[0] or gp.shape[1] != ring.shape[1]:
                    continue
                ring_grad = float(gp[ring].mean())
                # 阈值 10/3 会让真手牌（托盘中央那个）整个漏掉，比多算一格更致命。
                # 退回 7/2：宁可偶尔多算一格，也不能漏方块。
                if core_sd < 7.0 and ring_grad < 2.0:
                    continue
                patch = img[top + y0:top + y1, x_lo + x0:x_lo + x1]
                col = classify(patch) if patch.size else 0
                cells.append((c, r))
                # 手牌有三种：冰砖(1)、白块(2)、彩色(R/G/B)。
                # 曾经为了修一个「托盘白块被判成 2」的案例，把所有非彩色都归成 1，
                # 结果白块落下去变成 1、真机却是 2，反而让整条样本都错。
                # 现在保留 classify 的真实判定：白块就是 2。
                colors.append(1 if col == 0 else col)
        if len(cells) < 1:
            continue
        # 一个 blob 里可能塞了几个互不相连的 1×1（手牌会斜着一格一格摆开）。
        # 不拆开的话会被当成一整块 L/Z 形砖，抓取点落在两块之间的空隙里 → 拖不动。
        cell_col = {cell: col for cell, col in zip(cells, colors)}
        for comp in _split_components(cell_col):
            mc = min(c for c, _ in comp)
            mr = min(r for _, r in comp)
            norm = sorted(((c - mc, r - mr) for c, r in comp), key=lambda t: (t[1], t[0]))
            pieces.append({
                "x": int(x_lo + ox + mc * step), "y": int(top + oy + mr * step),
                "step": step,
                "cells": norm,
                "colors": [cell_col[(c + mc, r + mr)] for c, r in norm],
                "pc": max(c for c, _ in norm) + 1, "pr": max(r for _, r in norm) + 1,
            })
    pieces = [p for p in pieces if _piece_is_plausible(p)]
    # 托盘块必须真的落在棋盘下沿之后。实测会冒出 y=1028 这种比 top 还小的块，
    # 它们其实是棋盘最底一行的冰砖（抓过去怎么拖都不动，抓取点还永远是同一个）。
    pieces = [p for p in pieces if p["y"] >= top]
    pieces.sort(key=lambda p: p["x"])
    if not pieces:
        # 高关卡会把方队列在棋盘左下方（竖排），此时底部横带里什么也没有；
        # 先试竖排识别，再退回彩色 token 锚定方案。
        col = read_tray_column(img, g)
        if col:
            # 竖排识别的 y 也算偏过（实测会把棋盘最底一行 1028 当成方块），
            # 这里按棋盘底边再筛一道，只保留真正落在雪地上的。
            floor = g["y0"] + g["h"]
            col = [p for p in col if p["y"] >= floor]
            if col:
                return col
        return read_tray_tokens(img, g)
    return pieces[:4]


def read_tray_column(img, g, debug=False):
    """识别「棋盘左下方竖排列队」形态的托盘（高关卡一次列 3~5 个 1×1 方块）。
       判据：方块之间有一条明显更暗的缝（实测 lum≈127，方块内 200+），
       且缝的间距恰好等于 step。用这个周期把队列切出来。"""
    step = g["cw"] / 2.0
    H, W = img.shape[:2]
    y_lo = int(g["y0"] + g["h"] + step * 0.3)
    y_hi = int(min(H - 3, g["y0"] + g["h"] + step * 10.6))
    if y_hi - y_lo < step * 2:
        return []
    lum = img.astype(np.float32).mean(axis=2)
    half = step * 0.42

    # 1) 选列：格心亮、格缝暗 → 梳状响应最大的 x
    best = None
    for xc in range(int(g["x0"] - step * 1.2), int(g["x0"] + step * 3.2), 2):
        xa, xb = int(xc - half), int(xc + half)
        if xa < 0 or xb > W:
            continue
        prof = lum[y_lo:y_hi, xa:xb].mean(axis=1)
        n = len(prof)
        for ph in np.arange(0, step, 1.5):
            bi = np.arange(ph, n, step)
            bi = bi[bi < n].astype(int)
            ci = np.arange(ph + step * 0.5, n, step)
            ci = ci[ci < n].astype(int)
            m = min(len(bi), len(ci))
            if m < 2:
                continue
            s = float(prof[ci[:m]].mean() - prof[bi[:m]].mean())
            if best is None or s > best[0]:
                best = (s, xc)
    if best is None or best[0] < 12.0:
        return []
    _, xc = best
    xa, xb = int(xc - half), int(xc + half)

    # 2) 沿列找暗缝中心
    prof = lum[y_lo:y_hi, xa:xb].mean(axis=1)
    thr = float(np.percentile(prof, 40)) - 5.0
    centers = []
    i = 0
    while i < len(prof):
        if prof[i] < thr:
            j = i
            while j < len(prof) and prof[j] < thr:
                j += 1
            centers.append((i + j - 1) // 2)
            i = j
        else:
            i += 1

    # 3) 用 step 周期做拟合：冰块内部也会有暗纹理（物资边缘），
    #    单靠“相邻间距≈step”的贪心链会被噪点带偏，改成“找能对上最多缝的周期”。
    med = float(np.median(prof))
    # 只保留“窄暗带”当格缝：退出按钮那种大面积暗区必须排除，
    # 否则周期拟合会一路往外延伸，算出 7、8 块。
    thr = med - 8.0
    runs = []
    i = 0
    while i < len(prof):
        if prof[i] < thr:
            j = i
            while j < len(prof) and prof[j] < thr:
                j += 1
            runs.append(((i + j - 1) // 2, j - i))
            i = j
        else:
            i += 1
    valleys = [c for c, wdt in runs if 2 <= wdt <= step * 0.55]
    best_fit = None
    for s in valleys:
        hits = []
        for k in range(0, 7):
            target = s + k * step
            if target > len(prof) - 1:
                break
            cand = [v for v in valleys if abs(v - target) <= step * 0.28]
            if not cand:
                continue
            v = min(cand, key=lambda x: abs(x - target))
            if v not in hits:
                hits.append(v)
        if len(hits) >= 2 and (best_fit is None or len(hits) > len(best_fit[1])):
            best_fit = (s, hits)
    if best_fit is None:
        return []
    _, chain = best_fit
    # 缝的跨度 = round 个 step，缝数 = 跨度 + 1；方块在每条缝之间，
    # 所以方块数 = 缝数 + 1 = 跨度 + 2
    n = int(round((chain[-1] - chain[0]) / step)) + 2
    if not (2 <= n <= 6):
        return []
    top_y = y_lo + chain[0] - step

    pieces = []
    for k in range(n):
        cy = top_y + (k + 0.5) * step
        if cy < 0 or cy + step * 0.5 >= H:
            break
        ya, yb = int(cy - step * 0.28), int(cy + step * 0.28)
        patch = img[max(0, ya):yb, xa:xb]
        col = classify(patch) if patch.size else 0
        pieces.append({
            "x": xa, "y": int(top_y + k * step), "step": step,
            "cells": [(0, 0)], "colors": [1 if col == 0 else col],
            "pc": 1, "pr": 1,
        })
    if debug:
        print(f"   [竖排托盘] x={xc} 缝={chain} 块数={len(pieces)}")
    return [p for p in pieces if _piece_is_plausible(p)]


def _split_components(cell_col):
    """把一格集合按 4-连通拆成若干块（斜角相接不算一块）。"""
    remaining = set(cell_col)
    comps = []
    while remaining:
        start = remaining.pop()
        comp, stack = [start], [start]
        while stack:
            c, r = stack.pop()
            for nb in ((c + 1, r), (c - 1, r), (c, r + 1), (c, r - 1)):
                if nb in remaining:
                    remaining.remove(nb)
                    comp.append(nb)
                    stack.append(nb)
        comps.append(comp)
    return comps


def _piece_is_plausible(p):
    """游戏里的砖块最多 6 格、包围盒不超过 5×4，而且必须是 4-连通的一整块。
       开始界面/背景插画上会识别出 9 格、散点状的假砖，靠这条硬约束挡掉。"""
    cells = p.get("cells") or []
    n = len(cells)
    if not (1 <= n <= 6):
        return False
    cs = set(cells)
    if len(cs) != n:                     # 有重复格 → 识别抖动
        return False
    pc = max(c for c, _ in cs) + 1
    pr = max(r for _, r in cs) + 1
    if pc > 5 or pr > 4 or pc * pr > 12:
        return False
    # 4-连通性（斜角相接不算一块）
    start = next(iter(cs))
    seen = {start}
    stack = [start]
    while stack:
        c, r = stack.pop()
        for nc, nr in ((c + 1, r), (c - 1, r), (c, r + 1), (c, r - 1)):
            if (nc, nr) in cs and (nc, nr) not in seen:
                seen.add((nc, nr))
                stack.append((nc, nr))
    return len(seen) == n


# ─────────────────────────── 求解 ───────────────────────────
def apply_move(board, piece, dc, dr):
    """把方块放到 (dc,dr)，返回落子后的盘面（已执行消除）与统计。放不下返回 None。"""
    sim = [row[:] for row in board]
    for (c0, r0), col in zip(piece["cells"], piece["colors"]):
        c, r = dc + c0, dr + r0
        if not (0 <= c < GRID and 0 <= r < GRID):
            return None
        if sim[r][c] != 0:
            return None
        sim[r][c] = col
    full_rows = [r for r in range(GRID) if all(v != 0 for v in sim[r])]
    full_cols = [c for c in range(GRID) if all(sim[r][c] != 0 for r in range(GRID))]
    colored = 0
    colored_w = 0.0
    by_color = {"R": 0, "G": 0, "B": 0}
    for r in full_rows:
        for v in sim[r]:
            if v in by_color:
                colored += 1
                by_color[v] += 1
                colored_w += 2.0 if v == FAVOR_COLOR else 1.0
    for c in full_cols:
        for r in range(GRID):
            v = sim[r][c]
            if v in by_color:
                colored += 1
                by_color[v] += 1
                colored_w += 2.0 if v == FAVOR_COLOR else 1.0
    # 整行/整列清零（含冰砖）。实测案例：满列里原有的冰砖和无色物资都被清掉，
    # 只有「这一手刚放下去的两格」保留 —— 说明消除是按整行整列走的，
    # 之前以为「冰砖会留下」是误判。
    for r in full_rows:
        for c in range(GRID):
            sim[r][c] = 0
    for c in full_cols:
        for r in range(GRID):
            sim[r][c] = 0
    return {"board": sim, "lines": len(full_rows) + len(full_cols), "colored": colored,
            "colored_w": colored_w, "by_color": by_color,
            "full_rows": full_rows, "full_cols": full_cols}


def free_regions(sim):
    """空闲区域的连通情况：返回 (最大连通块大小, 块数)。"""
    seen = [[False] * GRID for _ in range(GRID)]
    count = 0
    biggest = 0
    for r0 in range(GRID):
        for c0 in range(GRID):
            if sim[r0][c0] != 0 or seen[r0][c0]:
                continue
            count += 1
            stack = [(r0, c0)]
            seen[r0][c0] = True
            size = 0
            while stack:
                rr, cc = stack.pop()
                size += 1
                for dr2, dc2 in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nr, nc = rr + dr2, cc + dc2
                    if 0 <= nr < GRID and 0 <= nc < GRID and sim[nr][nc] == 0 and not seen[nr][nc]:
                        seen[nr][nc] = True
                        stack.append((nr, nc))
            biggest = max(biggest, size)
    return biggest, count


def cross_ops(sim):
    """数一数「一块砖能同时补掉一行和一列」的机会。
       差 1 格的行与差 1 格的列，若两个空位挨得够近，同一块砖就能一起填上 → 多消。
       这是唯一能把线/手顶过 0.40 天花板的办法。"""
    row_holes = []
    for r in range(GRID):
        holes = [c for c in range(GRID) if sim[r][c] == 0]
        if len(holes) == 1:
            row_holes.append((r, holes[0]))
    if not row_holes:
        return 0
    col_holes = []
    for c in range(GRID):
        holes = [r for r in range(GRID) if sim[r][c] == 0]
        if len(holes) == 1:
            col_holes.append((holes[0], c))
    if not col_holes:
        return 0
    ops = 0
    for (r1, c1) in row_holes:
        for (r2, c2) in col_holes:
            if max(abs(r1 - r2), abs(c1 - c2)) <= 2:
                ops += 1
    return ops


def board_quality(sim, max_cells):
    """只看盘面本身的好坏（不含“这一步消了几行”的即时收益）。"""
    holes = 0
    for r in range(GRID):
        for c in range(GRID):
            if sim[r][c] != 0:
                continue
            up = r == 0 or sim[r - 1][c] != 0
            dn = r == GRID - 1 or sim[r + 1][c] != 0
            lf = c == 0 or sim[r][c - 1] != 0
            rt = c == GRID - 1 or sim[r][c + 1] != 0
            if up and dn and lf and rt:
                holes += 1

    pot = 0.0
    near = 0
    near2 = 0
    heights = []
    for r in range(GRID):
        f = sum(1 for v in sim[r] if v != 0)
        pot += (f / GRID) ** 6
        if f >= GRID - 1:
            near += 1
        elif f == GRID - 2:
            near2 += 1
    for c in range(GRID):
        f = sum(1 for r in range(GRID) if sim[r][c] != 0)
        pot += (f / GRID) ** 6
        if f >= GRID - 1:
            near += 1
        elif f == GRID - 2:
            near2 += 1
        h = GRID
        for r in range(GRID):
            if sim[r][c] != 0:
                h = r
                break
        heights.append(h)
    bump = sum(abs(heights[i] - heights[i + 1]) for i in range(GRID - 1))

    total = sum(1 for r in range(GRID) for v in sim[r] if v != 0)
    # 预判：游戏不显示下一手，所以要“留多条只差 1~2 格的行列”，
    # 让下一手无论摸到什么形状都更可能凑出消线。
    q = (pot * TUNE["pot_w"] + near * TUNE["near_w"] + near2 * TUNE["near2_w"]
         - holes * TUNE["hole_w"] - bump * TUNE["bump_w"]
         + cross_ops(sim) * TUNE["cross_w"])
    if total > 46:
        q -= (total - 46) * 34.0
    biggest, count = free_regions(sim)
    # 积分关靠长局堆分数，盘面越空局越长，因此把「最大空区」的权重加倍
    q += biggest * (18.0 if SCORE_MODE else 9.0) - count * 26.0
    if biggest < max_cells:
        q -= 160.0 * (max_cells - biggest)
    return q, holes, biggest, count


def score_move(board, piece, dc, dr, max_piece_cells):
    """一步落子的启发式评分：即时收益（消行/收集）+ 结果盘面质量。"""
    res = apply_move(board, piece, dc, dr)
    if res is None:
        return None
    rowfill = [sum(1 for v in row if v != 0) for row in board]
    colfill = [sum(1 for r in range(GRID) if board[r][c] != 0) for c in range(GRID)]
    bonus = 0.0
    for (c0, r0) in piece["cells"]:
        c, r = dc + c0, dr + r0
        fr = rowfill[r] / GRID
        fc = colfill[c] / GRID
        # 超线性：已经 6/8 满的行再填一格，价值远高于往空行里撒
        bonus += (fr ** TUNE["fill_exp"] + fc ** TUNE["fill_exp"]) * TUNE["fill_w"]
    avg_row = sum(dr + r0 for (_, r0) in piece["cells"]) / len(piece["cells"])
    sim, lines, colored = res["board"], res["lines"], res["colored"]
    q, holes, biggest, count = board_quality(sim, max_piece_cells)
    score = (lines * 400 + colored * (TUNE["color_w"] * 0.25)
             + bonus + (GRID - 1 - avg_row) * 2.0 + q)
    # 边缘惩罚试过（-6000），实测失败率从 16% 飙到 53%，已回滚。
    # 说明边缘落点本身不是问题，问题在消除规则还没搞懂。
    # 试过「拥挤惩罚」（score -= crowd*260），实测失败率从 54% 涨到 88%，
    # 已回滚。密集区拖不进去是游戏的物理限制（幽灵吸附到邻近方块），
    # 换落点绕不开，只能接受。
    # 边缘惩罚试过两轮（-6000 失败率 53%、-800 失败率 84%），都回滚了。
    # 结论：贴边位置在这个游戏里是必需选项，避开它会让策略无路可走。
    if dr <= 0:
        score -= 25.0
    if lines:
        score += 120 * (lines - 1)
    return {"score": score, "lines": lines, "colored": colored, "holes": holes,
            "by_color": res.get("by_color"), "dc": dc, "dr": dr,
            "avg_row": avg_row, "board": sim, "biggest_free": biggest, "regions": count}


def evaluate(board, piece, dc, dr):
    return score_move(board, piece, dc, dr, max(1, len(piece["cells"])))


def _encode_board(bd):
    m = {0: 0, 1: 1, "R": 2, "G": 3, "B": 4}
    return bytes(m.get(v, 0) for row in bd for v in row)


_PLACE_CACHE = {}


def _placements(bd, pieces, idx):
    # key 里必须带砖块形状：只带 idx 时，不同形状共用同一个 idx 会读到别人的缓存
    key = (_encode_board(bd), tuple(sorted(pieces[idx]["cells"])))
    hit = _PLACE_CACHE.get(key)
    if hit is not None:
        return hit
    p = pieces[idx]
    out = []
    rows = [r for _, r in p["cells"]]
    # 手指 y = 目标行 + 方块中心偏移 + ghost_lift；若落到棋盘外，游戏会取消拖拽。
    pc_r = (min(rows) + max(rows) + 1) / 2.0
    # 手指目标点允许略微超出棋盘下沿（游戏中把砖拖到底部时手指本来就会出去），
    # 严格卡在棋盘内会让满盘时几乎没有可用落点，反而更容易死局。
    max_dr = int(GRID - pc_r - ghost_lift(p)) + 2
    max_dr = max(0, min(GRID - 1, max_dr))
    _wmax = max(c for c, _ in p["cells"])
    for dr in range(max_dr + 1):
        for dc in range(GRID):
            # 试过「直接排除贴边落点」，结果落点空间太小、失败率飙到 87%，
            # 而准确率并没改善 —— 说明失败根因不是贴边。已回滚。
            res = apply_move(bd, p, dc, dr)
            if res is not None:
                out.append((dc, dr, res))
    _PLACE_CACHE[key] = out
    return out


def _move_key(piece, dc, dr):
    return (tuple(sorted(piece["cells"])), dc, dr)


def line_potential(sim):
    """便宜的“离消线还有多远”度量：把每行/每列的已填数平方求和，
       越接近满行/满列，增长越快。用于剪枝时保留“垫张”的走法。"""
    pot = 0
    for r in range(GRID):
        f = 0
        for c in range(GRID):
            if sim[r][c] != 0:
                f += 1
        pot += f * f
    for c in range(GRID):
        f = 0
        for r in range(GRID):
            if sim[r][c] != 0:
                f += 1
        pot += f * f
    return pot


def near_count(sim):
    """差 1 格就满的行列数量——这是下一条线的“候选池”。"""
    n = 0
    for r in range(GRID):
        f = 0
        for c in range(GRID):
            if sim[r][c] != 0:
                f += 1
        if f >= GRID - 1:
            n += 1
    for c in range(GRID):
        f = 0
        for r in range(GRID):
            if sim[r][c] != 0:
                f += 1
        if f >= GRID - 1:
            n += 1
    return n


# 常见手牌形状（按观察统计的典型形态），用于“下一手”的期望式预判
TYPICAL_SHAPES = [
    [(0, 0), (1, 0), (0, 1), (1, 1)],                    # 方块 2x2
    [(0, 0), (1, 0), (2, 0), (2, 1), (2, 2)],            # L 5
    [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2)],            # P 5
    [(0, 0), (0, 1), (0, 2), (0, 3)],                    # 竖 4
    [(0, 0), (1, 0), (2, 0), (3, 0)],                    # 横 4
    [(0, 0), (1, 0), (1, 1), (1, 2), (2, 2)],            # S/Z 5
    [(0, 0), (1, 0), (2, 0)],                            # 横 3
]


STATS_PATH = "hand_stats.json"
_SHAPE_CACHE = {"shapes": None}


def log_hand(pieces):
    """把观察到的手牌形状记下来，用来估计「下一手大概长什么样」。"""
    try:
        with open(STATS_PATH, "r", encoding="utf-8") as f:
            d = json.load(f)
    except Exception:
        d = {}
    for p in pieces:
        key = json.dumps(sorted([list(c) for c in p["cells"]]))
        d[key] = d.get(key, 0) + 1
    try:
        with open(STATS_PATH, "w", encoding="utf-8") as f:
            json.dump(d, f)
    except Exception:
        pass
    _SHAPE_CACHE["shapes"] = None


def typical_shapes(k=6):
    if _SHAPE_CACHE["shapes"] is not None:
        return _SHAPE_CACHE["shapes"]
    out = None
    try:
        with open(STATS_PATH, "r", encoding="utf-8") as f:
            d = json.load(f)
        top = sorted(d.items(), key=lambda kv: -kv[1])[:k]
        if top:
            out = [tuple(tuple(c) for c in json.loads(key)) for key, _ in top]
    except Exception:
        out = None
    _SHAPE_CACHE["shapes"] = out or TYPICAL_SHAPES
    return _SHAPE_CACHE["shapes"]


def future_potential(sim, shapes=None):
    """下一手期望价值：拿几个典型形状去试，能凑出多少条线。
       游戏不显示下一手，所以只能用「典型形状」做期望估计。"""
    shapes = shapes or typical_shapes()
    best_total = 0.0
    for cells in shapes:
        piece = {"cells": cells, "colors": [1] * len(cells)}
        best = 0
        for dr in range(GRID):
            for dc in range(GRID):
                res = apply_move(sim, piece, dc, dr)
                if res and res["lines"] > best:
                    best = res["lines"]
        best_total += best
    return best_total / max(1, len(shapes))


def expected_next(sim, samples=2, shapes=None, topk=8):
    """下一手期望：从统计到的手牌分布里取几组，各跑一遍浅搜索，
       返回「下一手平均能消几条线」。这是比 future_potential 更准的预判。"""
    shapes = (shapes or typical_shapes(topk))[:topk]
    if not shapes:
        return 0.0
    tot = 0.0
    got = 0
    for s_i in range(samples):
        hand = []
        for k in range(3):
            cells = shapes[(s_i * 3 + k) % len(shapes)]
            hand.append({"cells": list(cells), "colors": [1] * len(cells)})
        mv = best_move(sim, hand, beam=8, KEEP=10, budget=1.2, use_future=False)
        tot += (mv["hand_lines"] if mv else 0)
        got += 1
    return tot / max(1, got)


def best_move(board, pieces, beam=None, KEEP=None, banned=None, banned_pieces=None, budget=8.0, use_future=None):
    """分层目标（优先级从高到低）：
         1. 这手牌总共能消几条线 —— 这是活下去的唯一办法；
         2. 顺带收走多少彩色物资；
         3. 盘面健康度（空地连通、无洞、不满）；
       结束条件是“有砖无处可放”，所以死局直接重罚。
       另外：只要能立刻凑出 ≥2 线，就直接走那条，不再深搜。"""
    beam = TUNE["beam"] if beam is None else beam
    KEEP = TUNE["keep"] if KEEP is None else KEEP
    use_future = TUNE["use_future"] if use_future is None else use_future
    if banned_pieces:
        pieces = [p for p in pieces if tuple(sorted(p["cells"])) not in banned_pieces]
    if not pieces:
        return None
    n = len(pieces)
    full = (1 << n) - 1
    max_cells = max(len(p["cells"]) for p in pieces)
    _PLACE_CACHE.clear()
    t0 = time.time()

    LINE_W = TUNE["line_w"]
    COLOR_W = 0.0 if SCORE_MODE else TUNE["color_w"]

    def health(bd, used):
        reserve = max(max_cells, 6) if used == full else max_cells
        return board_quality(bd, reserve)[0]

    def value_cheap(st):
        """搜索中用的廉价评估：不算连通域/空洞，速度快一个数量级。"""
        gain, bd, used, first, lines, colors = st[0], st[1], st[2], st[3], st[4], st[5]
        return gain + 0.12 * (near_count(bd) * 70.0 + line_potential(bd) * 0.35)

    def value(st):
        gain, bd, used, first, lines, colors = st[0], st[1], st[2], st[3], st[4], st[5]
        v = gain + 0.12 * health(bd, used)
        dead = 0
        for j in range(n):
            if used >> j & 1:
                continue
            if not _placements(bd, pieces, j):
                dead += 1
        if dead:
            v -= (TUNE["dead_w"] * 4) * dead
        return v

    # 0) 一步就能消 2 线以上 → 直接取最优的那一步
    quick = []
    for i in range(n):
        for dc, dr, res in _placements(board, pieces, i):
            if banned and _move_key(pieces[i], dc, dr) in banned:
                continue
            if res["lines"] >= 2:
                # 排序：消线数 > 盘面健康 > 收集数（颜色只作最后的平手裁决）
                quick.append((res["lines"], board_quality(res["board"], max_cells)[0],
                              res["colored"], i, dc, dr))
    if quick:
        quick.sort(key=lambda t: (-t[0], -t[1], -t[2]))
        _, _, _, i, dc, dr = quick[0]
        sc = score_move(board, pieces[i], dc, dr, max_cells)
        if sc:
            out = dict(sc)
            out.update({"piece": pieces[i], "piece_index": i,
                        "total": 1e9, "hand_lines": sc["lines"]})
            return out

    # 1) 束搜索：累计收益里“消线”占绝对权重，保证“垫张换双消”的走法不被剪掉
    frontier = [(0.0, board, 0, None, 0, 0.0, 0)]
    for step in range(n):
        cand = []
        for gain, bd, used, first, lines, colors, colors_real in frontier:
            base_near = near_count(bd)
            base_pot = line_potential(bd)
            for i in range(n):
                if used >> i & 1:
                    continue
                pls = _placements(bd, pieces, i)
                if len(pls) > KEEP:
                    # 定向保留：优先“能凑更多近乎满的行列”“盘面潜力涨得多”的落点
                    def rank(t):
                        d2, r2, res2 = t
                        return (res2["lines"] * 50
                                + (near_count(res2["board"]) - base_near) * 8
                                + (line_potential(res2["board"]) - base_pot) / 200.0)
                    pls = sorted(pls, key=rank, reverse=True)[:KEEP]
                for dc, dr, res in pls:
                    if step == 0 and banned and _move_key(pieces[i], dc, dr) in banned:
                        continue
                    g2 = gain + res["lines"] * LINE_W + res["colored"] * COLOR_W
                    if res["lines"] > 1:
                        g2 += (2500.0 if SCORE_MODE else 400.0) * (res["lines"] - 1)
                    cand.append((g2, res["board"], used | (1 << i),
                                 (i, dc, dr) if step == 0 else first,
                                 lines + res["lines"], colors + res["colored_w"],
                                 colors_real + res["colored"]))
        if not cand:
            break
        cand.sort(key=lambda t: -value_cheap(t))
        frontier = cand[:beam]
        if time.time() - t0 > budget * 0.65:
            beam = max(6, beam // 2)

    # 2) 终局按 (消线数, 下一手期望, 健康度) 挑最优。
    #    颜色不再参与排序——目标就是尽快消线、把盘面腾出来；
    #    收集数只做统计输出（hand_colors），不影响决策。
    # 消线数是第一关键字；同消线数时优先收色——关卡目标多数是「收集 N 个物资」，
    # 完全不看颜色会让好局也卡在差几个。颜色只做平手裁决，不影响搜索收益。
    ranked = sorted([st for st in frontier if st[3] is not None],
                    key=lambda st: (st[4], st[5], health(st[1], st[2])), reverse=True)
    best = None
    for st in ranked[:6]:
        if use_future:
            fut = expected_next(st[1])
            fut2 = future_potential(st[1])
        else:
            fut, fut2 = 0.0, 0.0
        key = (st[4], st[5], round(fut * 4) / 4.0 + round(fut2, 1), health(st[1], st[2]))
        if best is None or key > best[0]:
            best = (key, st[3], st[6], st[5])
    if best is None:
        return None
    key, (i, dc, dr), colors_real, colors_w = best
    lines_total = key[0]
    sc = score_move(board, pieces[i], dc, dr, max_cells)
    if sc is None:
        return None
    out = dict(sc)
    out.update({"piece": pieces[i], "piece_index": i, "total": 1e6,
                "hand_lines": lines_total, "hand_colors": colors_real,
                "hand_colors_w": colors_w})
    return out


def fallback_move(board, pieces, banned=None):
    """兜底落子：不看评分，只要有一块能合法放下就走（跳过被游戏拒绝过的落点）。
       目的是杜绝「盘面还有空位却因为规划器/评分判空而停摆」。"""
    best = None
    for i, p in enumerate(pieces):
        for dc, dr, res in _placements(board, pieces, i):
            if banned and _move_key(p, dc, dr) in banned:
                continue
            # apply_move 返回的只有 lines/colored/board，没有 biggest_free
            key = (res["lines"],)
            if best is None or key > best[0]:
                best = (key, i, dc, dr, res)
    if best is None:
        return None
    _, i, dc, dr, res = best
    out = dict(res)
    out.update({"piece": pieces[i], "piece_index": i, "score": 0.0, "total": 0,
                "dc": dc, "dr": dr, "holes": 0, "biggest_free": 0, "avg_row": dr,
                "hand_lines": res["lines"], "hand_colors": res["colored"]})
    return out


# ─────────────────────────── 主流程 ───────────────────────────
def annotate(img, g, board, pieces, move, path):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    cw, ch = g["cw"], g["ch"]
    for i in range(GRID + 1):
        x = g["x0"] + i * cw
        d.line([(x, g["y0"]), (x, g["y0"] + GRID * ch)], fill=(0, 255, 200), width=1)
        y = g["y0"] + i * ch
        d.line([(g["x0"], y), (g["x0"] + GRID * cw, y)], fill=(0, 255, 200), width=1)
    for r in range(GRID):
        for c in range(GRID):
            v = board[r][c]
            if not v:
                continue
            t = "·" if v == 1 else v
            d.text((g["x0"] + (c + 0.5) * cw - 3, g["y0"] + (r + 0.5) * ch - 5), t,
                   fill=(255, 255, 255))
    for p in pieces:
        d.rectangle([p["x"], p["y"], p["x"] + p["pc"] * p["step"], p["y"] + p["pr"] * p["step"]],
                    outline=(255, 220, 0))
    if move:
        cells = move.get("cells") or [(move["dc"] + c0, move["dr"] + r0) for (c0, r0) in move["piece"]["cells"]]
        for (c, r) in cells:
            d.rectangle([g["x0"] + c * cw, g["y0"] + r * ch,
                         g["x0"] + (c + 1) * cw, g["y0"] + (r + 1) * ch],
                        outline=(255, 60, 60), width=3)
    im.save(path)


def board_key(bd):
    """只比较「占用/空」，不比较颜色。
       颜色识别每帧会抖 1~2 格，用完整盘面做 key 会把「没落下」误判成「落下了」，
       于是机器人对着同一格无限重试，日志里每一步的结果一模一样。"""
    return tuple(tuple(0 if v == 0 else 1 for v in row) for row in bd)


def ghost_center(before, during, g):
    """拖拽过程中与拖拽前做差分，找出幽灵预览的中心（单位：格）。"""
    d = np.abs(during.astype(np.int16) - before.astype(np.int16)).sum(axis=2)
    ys, xs = np.nonzero(d > 60)
    if len(xs) < 200:
        return None
    x0, y0, cw, ch = g["x0"], g["y0"], g["cw"], g["ch"]
    m = (ys >= y0 - 2) & (ys <= y0 + GRID * ch + 2) & (xs >= x0 - 2) & (xs <= x0 + GRID * cw + 2)
    if m.sum() < 200:
        return None
    cx = (xs[m].min() + xs[m].max()) / 2.0
    cy = (ys[m].min() + ys[m].max()) / 2.0
    return (cx - x0) / cw, (cy - y0) / ch


def drop_piece(piece, dc, dr, g, box, before_img, log=print, src_shift=(0, 0)):
    """实测幽灵位置后再决定手指落点：游戏是按「方块包围盒中心」对齐手指的，
       所以必须按形状中心来算，宽砖才不会偏出 1~2 格。"""
    cells = piece["cells"]
    cols = [c for c, _ in cells]
    rows = [r for _, r in cells]
    pc_c = (min(cols) + max(cols) + 1) / 2.0     # 包围盒中心相对首格的偏移（格）
    pc_r = (min(rows) + max(rows) + 1) / 2.0
    ax, ay = min(cells, key=lambda t: (t[1], t[0]))
    src = (piece["x"] + (ax + 0.5) * piece["step"] + src_shift[0],
           piece["y"] + (ay + 0.5) * piece["step"] + src_shift[1])
    offx = 0.0
    offy = ghost_lift(piece)
    fx = g["x0"] + (dc + pc_c + offx) * g["cw"]
    fy = g["y0"] + (dr + pc_r + offy) * g["ch"]
    # 原先是「托盘 → 棋盘中心 → 目标」两段式，贴边时从中心往边缘走，
    # 幽灵容易滑出边界被判无效（实测贴边 0/10）。改成直接拖向目标。
    probe = (fx, fy)

    mouse_to(*src)
    time.sleep(0.22)
    _send(MOUSEEVENTF_LEFTDOWN)
    time.sleep(0.14)
    for i in range(1, 11):
        mouse_to(src[0] + (probe[0] - src[0]) * i / 10.0,
                 src[1] + (probe[1] - src[1]) * i / 10.0)
        time.sleep(0.04)
    time.sleep(0.35)

    # 幽灵以方块包围盒中心对齐手指，并整体上移约 1.8 格。
    # 这个常量对多格砖和 1×1 都成立（1×1 实测：手指 r+2.3 格时正好落在 r 行，
    # 与 dr + pc_r(0.5) + 1.8 完全一致）。之前给 1×1 单独用 0.3 是测量被拖拽元素
    # 干扰得出的错误结论，会导致落点整体偏 2 行、怎么都放不下。
    # fx/fy 已在前面算好（为了把 probe 定成目标点）
    # 试过把 fx 钳进棋盘内侧（留 0.35 格），贴边落点仍然 0/10 成功，
    # 说明不是坐标超界，而是游戏本身不接受贴边的拖拽。已回滚。
    for i in range(1, 9):
        mouse_to(probe[0] + (fx - probe[0]) * i / 8.0,
                 probe[1] + (fy - probe[1]) * i / 8.0)
        time.sleep(0.04)
    mouse_to(fx, fy)
    time.sleep(0.22)
    _send(MOUSEEVENTF_LEFTUP)
    time.sleep(0.12)
    return (src[0], src[1]), (fx, fy), (offx, offy)


def looks_like_board(img, g):
    """真正的关卡里，棋盘区域大部分是深藏青的空格；开始界面那里是一张插画。
       用它来区分“进了关卡”和“还在开始界面”。"""
    if g is None:
        return False
    x0, y0 = int(g["x0"]), int(g["y0"])
    x1 = int(x0 + GRID * g["cw"])
    y1 = int(y0 + GRID * g["ch"])
    H, W = img.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(W, x1), min(H, y1)
    if x1 - x0 < 100 or y1 - y0 < 100:
        return False
    patch = img[y0:y1, x0:x1].astype(np.float32).mean(axis=2)
    return float((patch < 120).mean()) > 0.15


CUR_HWND = None

# ── 可调参数（评估台会覆盖这些值做 A/B）────────────────────────
TUNE = {
    "fill_exp": 1.5,      # 填空权重指数
    "fill_w": 34.0,       # 填空权重
    "pot_w": 345.3,       # 盘面潜力（f^6 求和）· CEM 优化值
    "near_w": 70.0,       # 差 1 格就满的行列
    "near2_w": 22.0,      # 差 2 格的行列
    "hole_w": 132.2,      # 空洞惩罚 · CEM 优化值（原 90）
    "bump_w": 1.2,        # 崎岖度惩罚
    "line_w": 3174.9,     # 消一条线 · CEM 优化值（原 4000）
    "color_w": 0.0,       # 收一个彩色的权重（默认 0 = 只看消除，--color 可恢复收集优先）
    "dead_w": 2200.0,     # 死局惩罚
    "cross_w": 0.0,       # 多消机会（一行一列同时可补）奖励
    "beam": 40,
    "keep": 24,
    "use_future": True,
}
SCORE_MODE = False   # 积分关：靠任意消除涨分，不看颜色
VK_F5 = 0x74
START_BTN = (1150, 1305)     # 「开始挑战」按钮中心（屏幕坐标）
EXIT_BTN = (975, 1305)       # 左下角「退出」按钮中心


def exit_level(hwnd, box, tries=2):
    """点左下角「退出」离开当前局，回到开始界面（不刷新页面）。"""
    for _ in range(tries):
        img = safe_grab(hwnd, box)
        if img is None:
            continue
        g = find_grid(img)
        ex = find_exit_button(img, g)
        print(f"   (点击退出 @ {ex})")
        mouse_to(ex[0], ex[1])
        time.sleep(0.3)
        drag(ex, ex, steps=2)
        time.sleep(2.0)
        img = safe_grab(hwnd, box)
        if img is None:
            continue
        if find_start_button(img) is not None:
            return True
    return False


def reload_page(hwnd, box, wait=120):
    """软锁定时刷新页面自愈：卡死时手里剩一块放不下的砖，游戏既不发新砖也不结算。"""
    activate(hwnd)
    user32.ShowWindow(hwnd, 3)
    time.sleep(0.5)
    press_key(VK_F5)
    time.sleep(3.0)
    t0 = time.time()
    while time.time() - t0 < wait:
        img = safe_grab(hwnd, box)
        if img is not None:
            g = find_grid(img)
            if g is not None and looks_like_board(img, g):
                return True
            # 开始界面也算“可操作”
            if read_tray(img, g) if g else False:
                return True
        time.sleep(3.0)
    return False


def find_start_button(img):
    """按颜色找「开始挑战」：底部中间那块大按钮。
       按钮有两种样式：橙黄（经典）和浅蓝（活动/次数不足时的皮肤），
       只认橙色会在浅蓝皮上找不到按钮，把开始界面误当成关卡。"""
    H, W = img.shape[:2]
    a = img.astype(np.int16)
    r, g, b = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    orange = (r > 175) & (g > 110) & (g < 205) & (b < 135) & (r - b > 70) & (g - b > 25)
    blue = (b > 185) & (b > g) & (b - r > 70) & (g > 120) & (g < 210)
    mask = orange | blue
    mask[:int(H * 0.84), :] = False
    mask[:, :int(W * 0.30)] = False
    mask[:, int(W * 0.70):] = False
    ys, xs = np.nonzero(mask)
    if len(xs) < 3000:
        return None
    # 取最大连通块的包围盒（粗网格）
    STEP = 8
    hh, ww = H // STEP, W // STEP
    small = mask[:hh * STEP, :ww * STEP].reshape(hh, STEP, ww, STEP).sum(axis=(1, 3)) >= 20
    seen = np.zeros_like(small, dtype=bool)
    best = None
    for sy in range(hh):
        for sx in range(ww):
            if not small[sy, sx] or seen[sy, sx]:
                continue
            stack = [(sy, sx)]
            seen[sy, sx] = True
            minx = maxx = sx; miny = maxy = sy; cnt = 0
            while stack:
                cy, cx = stack.pop(); cnt += 1
                minx = min(minx, cx); maxx = max(maxx, cx)
                miny = min(miny, cy); maxy = max(maxy, cy)
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < hh and 0 <= nx < ww and small[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True
                            stack.append((ny, nx))
            wpx = (maxx - minx + 1) * STEP
            hpx = (maxy - miny + 1) * STEP
            if not (220 <= wpx <= 460 and 45 <= hpx <= 150):
                continue
            if not (2.0 <= wpx / max(1, hpx) <= 6.0):
                continue
            if best is None or cnt > best[0]:
                best = (cnt, ((minx + maxx + 1) * STEP // 2, (miny + maxy + 1) * STEP // 2))
    return None if best is None else best[1]


def find_exit_button(img, g):
    """左下角的「退出」（带左箭头的蓝色圆角小方块）。
       之前在整个左下 190px 宽的范围里找蓝色，会被棋盘边缘的蓝色吃掉，
       返回一个偏上 50px 的坐标，点了等于没点。现在把搜索框收紧到按钮本身所在的小格。"""
    H, W = img.shape[:2]
    x0 = int(g["x0"]) if g else 900
    xa, xb = max(0, x0 - 40), min(W, x0 + 100)
    ya, yb = int(H * 0.90), H
    if xb - xa > 30 and yb - ya > 30:
        sub = img[ya:yb, xa:xb].astype(np.int16)
        r, gch, b = sub[:, :, 0], sub[:, :, 1], sub[:, :, 2]
        # 按钮是木质棕色（R 明显大于 B），不是蓝色；之前按蓝色找会偏到棋盘边缘
        mask = (r > 110) & (r - b > 45) & (gch > 60) & (gch < 190)
        ys, xs = np.nonzero(mask)
        if len(xs) > 150:
            return int(np.median(xs)) + xa, int(np.median(ys)) + ya
    return (x0 + 28, H - 71)


def wait_start_screen(hwnd, box, timeout=900, poll=2.0, hk=None):
    """等「雪筑连营」开始界面出现（开始挑战那个橙色大按钮）。
       不盲目点别的面板——只在这个界面才自动开始。"""
    t0 = time.time()
    said = False
    while time.time() - t0 < timeout:
        if hk is not None:
            hk.poll()
            if hk.stop:
                return "STOP"
            while hk.paused and not hk.stop:
                hk.poll()
                time.sleep(0.1)
            if hk.stop:
                return "STOP"
        img = safe_grab(hwnd, box)
        if img is not None:
            btn = find_start_button(img)
            if btn is not None:
                print("✅ 已检测到「雪筑连营」开始界面，可以自动开始游戏")
                return btn
            g = find_grid(img)
            # 同理不要求托盘有牌：补货瞬间/手牌用尽时托盘为空，但仍是在关卡内
            if g is not None and looks_like_board(img, g):
                return "IN_LEVEL"
        if not said:
            print("⏸ 未检测到开始界面：请手动进入「雪筑连营」界面，检测到后我会自动开始…")
            said = True
        time.sleep(poll)
    return None


def restart_level(hwnd, box, hk=None):
    """一局结束后回到可玩状态。
       注意：有时盘面已死（某块砖 0 个合法落点）但游戏不弹结束，
       所以只要不在「开始界面」就先点「退出」，再等开始界面。"""
    if hk is not None:
        hk.poll()
        if hk.stop:
            return False
    img = safe_grab(hwnd, box)
    if img is not None:
        btn = find_start_button(img)
        if btn is not None:
            print("✅ 已在「雪筑连营」开始界面")
            mouse_to(btn[0], btn[1])
            time.sleep(0.3)
            drag(btn, btn, steps=2)
            return _wait_entered(hwnd, box)

    print("   本局已死/结束，点「退出」回到开始界面…")
    exit_level(hwnd, box)
    got = wait_start_screen(hwnd, box, timeout=180, hk=hk)
    if got is None or got == "STOP":
        return False
    if got == "IN_LEVEL":
        return False
    mouse_to(got[0], got[1])
    time.sleep(0.3)
    drag(got, got, steps=2)
    return _wait_entered(hwnd, box)


def _wait_entered(hwnd, box, timeout=9.0):
    """点完「开始挑战」后等真正进关：加载期间画面还是开始界面，
       必须等开始按钮消失且棋盘出现，否则会被误判成「又回到开始界面」而反复重开。"""
    t0 = time.time()
    while time.time() - t0 < timeout:
        time.sleep(1.0)
        img = safe_grab(hwnd, box)
        if img is None:
            continue
        if find_start_button(img) is not None:
            continue
        g = find_grid(img)
        if g is not None and looks_like_board(img, g):
            # 用「托盘里有手牌」判定是否真进关。之前卡的是盘面 ≤25 格这个条件——
            # 32 关开局本身就超过 25 格，于是每次都被判成「没进关」，反复点开始空转。
            if read_tray(img, g):
                return True
    return False


def click_start(hwnd, box, tries=3):
    """点“开始挑战”并确认真的进了关卡（托盘里出现方块）。"""
    for _ in range(tries):
        activate(hwnd)
        user32.ShowWindow(hwnd, 3)
        time.sleep(0.5)
        img = safe_grab(hwnd, box)
        btn = find_start_button(img) if img is not None else None
        if btn is None:
            btn = START_BTN
        print(f"   (点击开始挑战 @ {btn})")
        mouse_to(btn[0], btn[1])
        time.sleep(0.3)
        drag(btn, btn, steps=2)
        time.sleep(2.8)
        img = safe_grab(hwnd, box)
        if img is None:
            continue
        g = find_grid(img)
        if g is not None and read_tray(img, g):
            return True
    return False


def grab_window(hwnd, box):
    """用 PrintWindow 直接渲染窗口内容，不受其它窗口遮挡影响。
       返回客户区图像（bbox 用 box 的 w/h），失败返回 None。"""
    gdi32 = ctypes.windll.gdi32
    wr = RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(wr))
    cr = RECT()
    user32.GetClientRect(hwnd, ctypes.byref(cr))
    pt = POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(pt))
    ww, wh = wr.right - wr.left, wr.bottom - wr.top
    if ww <= 0 or wh <= 0 or ww > 4000 or wh > 4000:
        return None
    offx, offy = pt.x - wr.left, pt.y - wr.top
    hdc = user32.GetWindowDC(hwnd)
    if not hdc:
        return None
    mdc = gdi32.CreateCompatibleDC(hdc)
    bmp = gdi32.CreateCompatibleBitmap(hdc, ww, wh)
    old = gdi32.SelectObject(mdc, bmp)
    ok = user32.PrintWindow(hwnd, mdc, 2)      # PW_RENDERFULLCONTENT
    if not ok:
        ok = user32.PrintWindow(hwnd, mdc, 0)

    class BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [("biSize", ctypes.c_uint32), ("biWidth", ctypes.c_int32),
                    ("biHeight", ctypes.c_int32), ("biPlanes", ctypes.c_uint16),
                    ("biBitCount", ctypes.c_uint16), ("biCompression", ctypes.c_uint32),
                    ("biSizeImage", ctypes.c_uint32), ("biXPelsPerMeter", ctypes.c_int32),
                    ("biYPelsPerMeter", ctypes.c_int32), ("biClrUsed", ctypes.c_uint32),
                    ("biClrImportant", ctypes.c_uint32)]

    bi = BITMAPINFOHEADER()
    bi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
    bi.biWidth = ww
    bi.biHeight = -wh          # 负数 = 从上到下
    bi.biPlanes = 1
    bi.biBitCount = 32
    bi.biCompression = 0
    buf = ctypes.create_string_buffer(ww * wh * 4)
    got = gdi32.GetDIBits(mdc, bmp, 0, wh, buf, ctypes.byref(bi), 0)
    gdi32.SelectObject(mdc, old)
    gdi32.DeleteObject(bmp)
    gdi32.DeleteDC(mdc)
    user32.ReleaseDC(hwnd, hdc)
    if not got:
        return None
    # PrintWindow 的 32 位位图是 BGRA，必须翻成 RGB，否则红蓝互换
    # （会把棋盘上的红物资读成蓝色，收集目标全算错）
    arr = np.frombuffer(buf.raw, dtype=np.uint8).reshape(wh, ww, 4)[:, :, 2::-1]
    cw, chh = box[2], box[3]
    ox = max(0, min(ww - 1, offx)); oy = max(0, min(wh - 1, offy))
    out = arr[oy:oy + chh, ox:ox + cw]
    if out.shape[0] < 50 or out.shape[1] < 50:
        return None
    return np.ascontiguousarray(out)


def safe_grab(hwnd, box, tries=3, min_mean=22.0):
    """截客户区前先把浏览器置前：其它窗口（比如聊天软件）盖上去时，
       截到的全是深色 UI，盘面/尺寸会全错。截完再检查亮度，太暗就重试。"""
    for _ in range(tries):
        activate(hwnd)
        time.sleep(0.2)
        # 先用 PrintWindow 抓窗口本身（窗口被别的置顶窗口盖住时也能抓到）
        img = grab_window(hwnd, box)
        if img is not None and img.astype(np.float32).mean() > min_mean:
            return img
        # 退回屏幕截图
        img = grab(box)
        if img.astype(np.float32).mean() > min_mean:
            return img
        time.sleep(0.5)
    return None


def main():
    # PowerShell / 重定向场景下 stdout 默认缓冲，日志看起来像“没反应”
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    args = sys.argv[1:]
    dry = "--dry" in args
    save = None
    raw = None
    from_png = None
    moves = 10 ** 9
    for i, a in enumerate(args):
        if a == "--save" and i + 1 < len(args):
            save = args[i + 1]
        if a == "--raw" and i + 1 < len(args):
            raw = args[i + 1]
        if a == "--from" and i + 1 < len(args):
            from_png = args[i + 1]
        if a == "--moves" and i + 1 < len(args):
            moves = int(args[i + 1])

    global CUR_HWND, SCORE_MODE
    dpi_aware()
    SCORE_MODE = "--score" in args
    if "--color" in args:
        TUNE["color_w"] = 120.0        # 需要优先收集物资时显式打开
    if "--learn" in args:
        try:
            os.remove(CALIB_PATH)
        except Exception:
            pass
    load_calib()
    load_offset_stats()
    hwnd = find_window()

    if from_png:
        box = (0, 0)
        img = np.asarray(Image.open(from_png).convert("RGB")).astype(np.uint8)
    else:
        if not hwnd:
            print(json.dumps({"error": "找不到浏览器窗口"}, ensure_ascii=False))
            return 1
        if "--start" in args:
            activate(hwnd)
            user32.ShowWindow(hwnd, 3)
            time.sleep(0.9)
            _cb = client_box(hwnd)
            _s = safe_grab(hwnd, _cb)
            _b = find_start_button(_s) if _s is not None else None
            if _b is None:                      # 兜底：按标定比例换算按钮位置
                _k = min(_cb[2] / CALIB_REF[0], _cb[3] / CALIB_REF[1])
                _b = (int(1280 * _k), int(1312 * _k))
            print(f"   (点击开始 @ {_b})")
            mouse_to(_b[0], _b[1])
            time.sleep(0.4)
            drag(_b, _b, steps=2)
            time.sleep(2.6)

        if not dry or "--activate" in args:
            activate(hwnd)
            # 固定成最大化，几何才不会随窗口大小漂移
            user32.ShowWindow(hwnd, 3)          # SW_MAXIMIZE
            time.sleep(0.6)
        if "--fs" in args:
            press_key(VK_F11)
            time.sleep(1.4)
            box = (0, 0, user32.GetSystemMetrics(0), user32.GetSystemMetrics(1))
        else:
            box = client_box(hwnd)
        img = grab(box)
        if dry:
            # --dry 不激活窗口，屏幕截图可能被别的窗口盖住 → 改用 PrintWindow
            _pw = grab_window(hwnd, box)
            if _pw is not None and _pw.astype(np.float32).mean() > 22:
                img = _pw
        if raw:
            Image.fromarray(img).save(raw)

    hk = Hotkeys()
    if not dry:
        print("热键：F8 暂停/继续 · F9 停止 · F7 强制重开本局")
        # 非 dry 时用 PrintWindow 再取一帧，避免窗口被别的置顶窗口盖住时
        # 「开始挑战」按钮检测不到（会误判成“已在关卡内”）
        if not from_png:
            _si = safe_grab(hwnd, box)
            if _si is not None:
                img = _si

    if "--auto" in args:
        # 关键：先在整张图上找「开始挑战」按钮。开始界面的插画也会被 find_grid
        # 认成 8×8 网格、read_tray 还会读出假砖，必须用按钮是否存在来否决「在关卡内」。
        btn0 = find_start_button(img)
        g0 = find_grid(img)
        # 不把「托盘里有牌」作为关卡条件：补货间隙或手牌用尽时托盘是空的，
        # 但人还在关卡里，否则会跑去等一个永远不会出现的开始界面。
        in_level = (btn0 is None and g0 is not None and looks_like_board(img, g0))
        if not in_level and dry:
            # --dry 承诺“不动鼠标键盘”，这里只报告，不点击
            print("ℹ 当前不在关卡内" + ("（检测到「开始挑战」按钮，去掉 --dry 即可自动开局）"
                                       if btn0 is not None else ""))
        if not in_level and not dry:
            got = wait_start_screen(hwnd, box, hk=hk)
            if got == "STOP":
                print("已停止")
                return 0
            if got == "IN_LEVEL":
                img = safe_grab(hwnd, box) or img
            elif got is not None:
                mouse_to(got[0], got[1])
                time.sleep(0.3)
                drag(got, got, steps=2)
                time.sleep(2.8)
                _t2 = safe_grab(hwnd, box)
                if _t2 is not None:
                    img = _t2
            elif click_start(hwnd, box):
                _t = safe_grab(hwnd, box)
                if _t is not None:
                    img = _t
    g = find_grid(img)
    if g is None:
        print(json.dumps({"error": "没定位到棋盘"}, ensure_ascii=False))
        return 2
    board = read_board(img, g)
    pieces = read_pieces(img, g, board)
    btn_now = find_start_button(img)
    move = best_move(board, pieces)

    if save:
        annotate(img, g, board, pieces, move, save)

    filled = sum(1 for row in board for v in row if v != 0)
    colored = sum(1 for row in board for v in row if v in ("R", "G", "B"))
    out = {
        "box": box,
        "start_button": btn_now,          # 非空 = 当前在开始界面，不是关卡内
        "in_level": btn_now is None and looks_like_board(img, g),
        "grid": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in g.items()},
        "filled": filled,
        "colored": colored,
        "board": board,
        "pieces": [{"cells": p["cells"], "colors": p["colors"],
                    "x": p["x"], "y": p["y"], "step": round(p["step"], 1)} for p in pieces],
        "move": None if not move else {
            "piece": move.get("piece_index", -1),
            "biggest_free": move.get("biggest_free"),
            "dc": move["dc"], "dr": move["dr"], "lines": move["lines"],
            "colored": move["colored"], "holes": move["holes"], "score": round(move["score"], 1),
        },
    }
    print(json.dumps(out, ensure_ascii=False, indent=1))

    if dry or from_png:
        return 0

    # ── 自动循环 ──
    def drop(mv, gg, bx, before_img, shift=(0, 0)):
        return drop_piece(mv["piece"], mv["dc"], mv["dr"], gg, bx, before_img,
                          src_shift=shift)

    attempts = 0
    idle = 0
    collected = 0
    collected_by = {"R": 0, "G": 0, "B": 0}
    best_collected = 0
    banned = set()
    banned_pieces = set()
    piece_fail = {}
    done = 0
    fails = 0
    stall_retry = 0
    ghost_occ = set()      # 被游戏拒绝过的格（本地临时视为已占）
    failed_srcs = set()    # 本局拖不动的抓取点（托盘里的 UI 图标/预览）
    banned_srcs = set()    # 已被证实拖不动的抓取点（本局直接跳过，不再尝试）
    collected_by = {"R": 0, "G": 0, "B": 0}   # 本局各色已收集（用于均衡）
    cur_img = img
    cur_box = box
    while done < moves:
        hk.nap(0.55)
        if hk.stop:
            print("⏹ 已手动停止")
            break
        if hk.restart:
            hk.restart = False
            print("🔄 手动重开一局")
            if restart_level(hwnd, box, hk=hk):
                banned.clear(); banned_pieces.clear(); piece_fail.clear()
                fails = 0
                continue
        try:
            cur_box = box if from_png else client_box(hwnd)
            cur_img = safe_grab(hwnd, cur_box)
            if cur_img is None:
                print("   ! 画面被其它窗口遮挡，重试")
                continue
        except Exception as e:
            print("截图失败", e)
            break
        # 回到开始界面（本局已结束/结算）——开始按钮是最可靠的信号
        if find_start_button(cur_img) is not None:
            print("== 检测到开始界面（本局结束）==")
            if "--auto" in args and attempts < 200 and done + idle < 5000:
                attempts += 1
                print(f"== 准备第 {attempts + 1} 局 ==")
                if restart_level(hwnd, box, hk=hk):
                    print(f"   本局共收集 {collected} 个（最好 {best_collected}）")
                    collected = 0
                    collected_by = {"R": 0, "G": 0, "B": 0}
                    banned.clear(); banned_pieces.clear(); piece_fail.clear()
                    fails = 0
                    continue
                print("   ! 点「开始挑战」后没进关（可能今日次数已用完，或加载较慢）")
            break
        gg = find_grid(cur_img)
        if gg is None:
            print("== 没定位到棋盘（可能已弹出结算界面）==")
            break
        # 读盘前先等画面稳定：消行/落子动画的中间态会让格子判反
        # （实测记录下来的「前盘面」和实际落点错位 2~5 格），
        # 校准样本就全废了。连续两帧一致才认这一帧。
        _stable = None
        _prevk = None
        for _ in range(6):
            _si = safe_grab(hwnd, cur_box)
            if _si is None:
                _si = grab(cur_box)
            _sg = find_grid(_si)
            if _sg is None:
                time.sleep(0.35)
                continue
            _sbd = read_board(_si, _sg)
            _sk = board_key(_sbd)
            if _sk == _prevk:
                _stable = (_si, _sg, _sbd)
                break
            _prevk = _sk
            time.sleep(0.3)
        if _stable is not None:
            cur_img, gg, bd = _stable
        else:
            bd = read_board(cur_img, gg)
        bd_raw = [row[:] for row in bd]     # 未被临时标记污染的盘面，用于比较落子是否生效
        for (rr, cc) in ghost_occ:
            bd[rr][cc] = 1
        ps = read_pieces(cur_img, gg, bd)
        if banned_srcs:
            _before_n = len(ps)
            ps = [p for p in ps if (int(p["x"]), int(p["y"])) not in banned_srcs]
            if len(ps) < _before_n:
                print(f"   · 跳过 {_before_n - len(ps)} 个已证实拖不动的抓取点")
        if ps:
            log_hand(ps)
        if not ps:
            # 三块用完时会有一小段补货动画，别急着判定“本局结束”
            got = False
            for _ in range(25):
                hk.poll()
                if hk.stop:
                    break
                time.sleep(0.9)
                cur_box = box if from_png else client_box(hwnd)
                cur_img = grab(cur_box)
                if not from_png:
                    _pw = safe_grab(hwnd, cur_box)
                    if _pw is not None:
                        cur_img = _pw
                if find_start_button(cur_img) is not None:
                    break                    # 已经回到开始界面 → 本局确实结束了
                gg = find_grid(cur_img)
                if gg is None:
                    break
                _bd = read_board(cur_img, gg)
                ps = read_pieces(cur_img, gg, _bd)
                if ps:
                    bd = _bd
                    got = True
                    break
            if not got:
                if "--auto" in args and attempts < 200 and done + idle < 5000:
                    attempts += 1
                    print(f"== 托盘空了，准备第 {attempts+1} 局 ==")
                    if restart_level(hwnd, box, hk=hk):
                        print(f"   本局共收集 {collected} 个（最好 {best_collected}）")
                        collected = 0
                        collected_by = {"R": 0, "G": 0, "B": 0}
                        banned.clear(); banned_pieces.clear(); piece_fail.clear()
                        failed_srcs.clear(); banned_srcs.clear()
                        fails = 0
                        continue
                # 这里是脚本最常停下来的地方：结算动画/补牌慢一点就会读不到手牌，
                # 直接 break 会让整晚挂机在 20 分钟就断掉。改成歇 25 秒再来一轮。
                if "--auto" in args and attempts < 200:
                    attempts += 1
                    print("== 一时没读到手牌，25s 后重开再看 ==")
                    time.sleep(25)
                    if restart_level(hwnd, box, hk=hk):
                        banned.clear(); banned_pieces.clear(); piece_fail.clear()
                        failed_srcs.clear(); banned_srcs.clear(); ghost_occ.clear()
                        fails = 0
                        stall_retry = 0
                        continue
                print("== 托盘长时间没有方块，本局结束 ==")
                break
        # 按「当前收得最少的颜色」给格子加权，避免某一色一直差几个导致过不了关
        global FAVOR_COLOR
        if any(collected_by.values()) and not SCORE_MODE:
            FAVOR_COLOR = min(collected_by, key=lambda k: collected_by[k])
        # 注意：这里千万不要“无解就清空 banned 再试”——只有一个合法落点时，
        # 清空后必然又选回同一个被拒的落点，日志会出现同一格连续失败十几次。
        pick = best_move(bd, ps, banned=banned, banned_pieces=banned_pieces)
        if pick is None and banned_pieces:
            # “整块禁用”可能是拖拽偏移导致的误判，先放开再试一次，
            # 否则会出现「盘面明明有空位却报无落点」。
            banned_pieces.clear()
            pick = best_move(bd, ps, banned=banned)
        if pick is None:
            pick = fallback_move(bd, ps, banned=banned)
            if pick is not None:
                print("   ! 规划器无解，改用兜底落点（跳过被拒的落点）")
        if pick is None:
            # 放不下时不要急着下结论：可能只是这一帧没读到新砖，
            # 真正的“结束”由游戏自己弹提示。这里等一会儿再看。
            free = sum(1 for row in bd for v in row if v == 0)
            print(f"   ! 无落点诊断：空格 {free} / 托盘 {len(ps)} 块 / "
                  f"各块合法落点 {[len(_placements(bd, ps, i)) for i in range(len(ps))]}")
            waited = False
            for _ in range(8):
                hk.poll()
                if hk.stop:
                    break
                time.sleep(1.2)
                cur_box = client_box(hwnd)
                cur_img = safe_grab(hwnd, cur_box)
                if cur_img is None:
                    cur_img = grab(cur_box)
                if find_start_button(cur_img) is not None:
                    print("== 画面已回到开始界面（本局结束）==")
                    waited = True
                    break
                gg2 = find_grid(cur_img)
                if gg2 is None:
                    print("== 画面已变化（游戏弹出结算/结束提示）==")
                    waited = True
                    break
                bd2 = read_board(cur_img, gg2)
                ps2 = read_pieces(cur_img, gg2, bd2)
                if ps2:
                    p2 = best_move(bd2, ps2, banned=banned, banned_pieces=banned_pieces)
                    if p2 is not None:
                        pick = p2
                        gg, bd, ps = gg2, bd2, ps2
                        break
            if pick is None:
                if "--auto" in args and attempts < 12 and done + idle < 60:
                    attempts += 1
                    print(f"== 尝试第 {attempts+1} 次：准备新一局 ==")
                    if restart_level(hwnd, box, hk=hk):
                        print(f"   本局共收集 {collected} 个（最好 {best_collected}）")
                        collected = 0
                        collected_by = {"R": 0, "G": 0, "B": 0}
                        banned.clear(); banned_pieces.clear(); piece_fail.clear()
                        fails = 0
                        idle += 1
                        continue
                print("== 当前没有可落点（死局）==")
                # 死局时游戏不会主动弹结束，直接重开一局，不要就此停摆
                if "--auto" in args and attempts < 200:
                    attempts += 1
                    if restart_level(hwnd, box, hk=hk):
                        banned.clear(); banned_pieces.clear(); piece_fail.clear()
                        ghost_occ.clear()
                        fails = 0
                        stall_retry = 0
                        continue
                break
        # 应用跨局学到的偏差补偿：只在补偿后的新落点确实合法时才用
        _comp, _crate, _cn = best_offset()
        if _comp != (0, 0):
            _dc2 = pick["dc"] + _comp[1]
            _dr2 = pick["dr"] + _comp[0]
            _okp = 0 <= _dc2 < GRID and 0 <= _dr2 < GRID
            if _okp:
                for (c0, r0) in pick["piece"]["cells"]:
                    _cc, _rr = _dc2 + c0, _dr2 + r0
                    if not (0 <= _cc < GRID and 0 <= _rr < GRID) or bd[_rr][_cc] != 0:
                        _okp = False
                        break
            if _okp:
                print(f"   ↳ 用偏差补偿 {_comp}（{_crate:.0%} / {_cn} 样本）")
                pick["dc"], pick["dr"] = _dc2, _dr2
        pick_key = _move_key(pick["piece"], pick["dc"], pick["dr"])

        # 落子前用原始帧再核一遍目标格：read_board 偶尔把已占格读成空，
        # 直接拖过去必然白跑一趟（还会连带把这块砖判成“放不进去”）。
        _bad = False
        for (c0, r0) in pick["piece"]["cells"]:
            _cc, _rr = pick["dc"] + c0, pick["dr"] + r0
            _px = int(gg["x0"] + (_cc + 0.5) * gg["cw"])
            _py = int(gg["y0"] + (_rr + 0.5) * gg["ch"])
            _h = max(4, int(min(gg["cw"], gg["ch"]) * 0.18))
            _patch = cur_img[_py - _h:_py + _h, _px - _h:_px + _h]
            if _patch.size and classify(_patch) != 0:
                _bad = True
                break
        if _bad:
            banned.add(pick_key)
            fails += 1
            print("   ! 目标格实际已有方块（识别偏差），跳过")
            continue
        before = board_key(bd_raw)
        src, dst, off = drop(pick, gg, cur_box, cur_img)
        print(f"[{done+1}] 块{pick.get('piece_index','?')}({len(pick['piece']['cells'])}格) "
              f"落 r{pick['dr']}c{pick['dc']} "
              f"消{pick['lines']}线 收{pick['colored']}色 整手{pick.get('hand_lines','?')}线 空地{pick['biggest_free']} "
              f"偏移({off[0]:+.2f},{off[1]:+.2f})")
        # 多线连消的动画能放 2~3 秒，固定 sleep 会读到中间态：
        # 既可能把「没落下」看成「落下」，也会让下一手在动画期间点空。
        # 这里改成轮询到盘面连续两帧不变为止。
        time.sleep(0.55)
        after = before
        after_bd = None
        prev = None
        for _ in range(8):
            _im = safe_grab(hwnd, cur_box)
            if _im is None:
                _im = grab(cur_box)
            _g = find_grid(_im)
            if _g is None:
                time.sleep(0.3)
                continue
            _bdk = read_board(_im, _g)
            _k = board_key(_bdk)
            if _k == prev:
                after = _k
                after_bd = _bdk
                break
            prev = _k
            time.sleep(0.35)
        else:
            after = prev if prev is not None else before
        # 阶段 0：成功落子就存一条样本，供离线校验模拟器
        _free_before = sum(1 for row in bd_raw for v in row if v == 0)
        # 只在盘面还开阔时取样本：密集区（空地 <25）方块会被幽灵吸附到邻近格，
        # 落点本身就不受控，拿这种样本去校验模拟器只会污染结论。
        if after != before and after_bd is not None and _free_before >= 25:
            # 二次确认：隔 0.9 秒再读一次，只有和刚才一致才当样本。
            # 不确认的话会混进大量「落点附近差 1 格」的动画中间态，
            # 校准出来的不一致率虚高（实测能占到一半）。
            # 刚落下的方块会有一段高亮/发光动画，这时候读出来的格子会被判成「物资」，
            # 而模拟器按「冰」处理，于是每条样本都显示消行结果不一致（实测占 52%）。
            # 等 2.2 秒让高亮褪掉再确认。
            # 消行动画实测 0.35 秒，但「格子消失 → 特效飘散 → 判定落定」整段更长，
            # 2.2 秒仍会读到中间态（空心框还在，但 read_board 判成非空）。
            # 拉到 3.5 秒，宁可慢一点也要拿干净样本。
            time.sleep(3.5)
            _vi = safe_grab(hwnd, cur_box)
            if _vi is None:
                _vi = grab(cur_box)
            _vg = find_grid(_vi)
            if _vg is not None and board_key(read_board(_vi, _vg)) == after:
                # 用「落子那一刻的那张图」重读盘面：主循环开头读的 bd 中间隔了
                # 规划耗时，可能已经过时（实测出现过前后盘面完全对不上的样本）。
                _bd_at_drop = read_board(cur_img, gg)
                record_hand(_bd_at_drop, pick["piece"]["cells"], pick["piece"]["colors"],
                            pick["dc"], pick["dr"], after_bd,
                            piece=pick["piece"], src_img=cur_img)
            else:
                print("   · 落子后画面仍在变，本条不入样本")
        # 实测：等 1.2 秒原样重试 22 次，0 次成功 —— 失败不是时序问题，这段删掉。
        if after == before:
            # 取证：把「判定为空却被拒」的目标格连周边一起放大存图，
            # 方便肉眼比对它和真正空格到底差在哪（冰层纹路 / 颜色 / 边框）。
            if fails <= 8:
                try:
                    _px = int(gg["x0"] + (pick["dc"] + 0.5) * gg["cw"])
                    _py = int(gg["y0"] + (pick["dr"] + 0.5) * gg["ch"])
                    _hx, _hy = int(gg["cw"] * 1.6), int(gg["ch"] * 1.6)
                    _crop = cur_img[max(0, _py - _hy):_py + _hy,
                                    max(0, _px - _hx):_px + _hx]
                    if _crop.size:
                        _cnt = len([f for f in os.listdir(".")
                                    if f.startswith("fail_cell_")])
                        _im = Image.fromarray(_crop)
                        _im = _im.resize((_im.width * 4, _im.height * 4), Image.NEAREST)
                        _name = f"fail_cell_{_cnt:02d}.png"
                        _im.save(_name)
                        _cy, _cx = _crop.shape[0] // 2, _crop.shape[1] // 2
                        _core = _crop[_cy - 6:_cy + 6, _cx - 6:_cx + 6].reshape(-1, 3)
                        print(f"   ! 取证 {_name} 目标 r{pick['dr']}c{pick['dc']} "
                              f"格心 RGB={_core.mean(axis=0).round(0)}")
                except Exception as _e:
                    print(f"   ! 取证失败：{_e}")
            # 记录拖不动的抓取点：托盘里混着图鉴/战令图标和「下一批预览」，
            # 它们拖不动。3 个不同位置全拖不动，基本可以断定这局手上没有真手牌，
            # 继续试只是白费时间，直接重开。
            failed_srcs.add((int(pick["piece"]["x"]), int(pick["piece"]["y"])))
            banned_srcs.add((int(pick["piece"]["x"]), int(pick["piece"]["y"])))
            if len(failed_srcs) >= 3:
                # 手牌用完后托盘会刷新三个新方块（位置会变），刷新动画期间会读到 0 个。
                # 先等 2.5 秒重读一次，读到就继续，别急着重开整局。
                print("   · 连续 3 个抓取点失败，等 2.5s 重读手牌")
                time.sleep(2.5)
                try:
                    _retry = read_pieces(safe_grab(hwnd, cur_box), gg, bd)
                    _retry = [p for p in _retry
                              if (int(p["x"]), int(p["y"])) not in banned_srcs]
                except Exception:
                    _retry = []
                if _retry:
                    print(f"   · 重读到 {len(_retry)} 个手牌，继续")
                    failed_srcs.clear()
                    continue
                print(f"   ! {len(failed_srcs)} 个不同抓取点全拖不动 → 托盘无真手牌，重开")
                if "--auto" in args and attempts < 200:
                    attempts += 1
                    if restart_level(hwnd, box, hk=hk):
                        banned.clear(); banned_pieces.clear(); piece_fail.clear()
                        ghost_occ.clear(); failed_srcs.clear(); banned_srcs.clear()
                        fails = 0
                        stall_retry = 0
                        collected = 0
                        collected_by = {"R": 0, "G": 0, "B": 0}
                        continue
            # 偏差探测：还没学到可信补偿时，依次试上下左右各偏一格的相邻位，
            # 把「这种补偿能不能成」记进跨局偏差表。学到之后这段就不再执行。
            if need_probe() and fails <= 3:
                for _tc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    _tdc, _tdr = pick["dc"] + _tc[1], pick["dr"] + _tc[0]
                    _tok = 0 <= _tdc < GRID and 0 <= _tdr < GRID
                    if _tok:
                        for (c0, r0) in pick["piece"]["cells"]:
                            _cc, _rr = _tdc + c0, _tdr + r0
                            if not (0 <= _cc < GRID and 0 <= _rr < GRID) \
                                    or bd[_rr][_cc] != 0:
                                _tok = False
                                break
                    if not _tok:
                        continue
                    drop_piece(pick["piece"], _tdc, _tdr, gg, cur_box, cur_img)
                    time.sleep(1.1)
                    _ti = safe_grab(hwnd, cur_box)
                    if _ti is None:
                        _ti = grab(cur_box)
                    _tg = find_grid(_ti)
                    if _tg is None:
                        continue
                    _tk = board_key(read_board(_ti, _tg))
                    record_offset(_tc, _tk != before)
                    if _tk != before:
                        after = _tk
                        pick["dc"], pick["dr"] = _tdc, _tdr
                        break
        if after == before:
            banned.add(pick_key)
            pk = tuple(sorted(pick["piece"]["cells"]))
            piece_fail[pk] = piece_fail.get(pk, 0) + 1
            if piece_fail[pk] >= 2:
                banned_pieces.add(pk)          # 这块怎么放都不行 → 整块跳过
                print("   ! 这块放不进去，暂时跳过")
            # 落点被游戏拒绝时，把这些格记下来，在下一轮读盘后临时标成已占，
            # 防止换个落点又压在同一片「看起来是空的」格上反复失败。
            for (c0, r0) in pick["piece"]["cells"]:
                cc, rr = pick["dc"] + c0, pick["dr"] + r0
                if 0 <= cc < GRID and 0 <= rr < GRID:
                    ghost_occ.add((rr, cc))
            fails += 1
            print("   ! 盘面未变化，换下一个落点")
            if fails <= 3:
                print("     盘面: " + " | ".join(
                    "".join("#" if v else "." for v in row) for row in bd_raw))
            if fails >= 8:
                # 连续失败多半是拖拽偏移/误识别把好落点都 ban 掉了，
                # 先清空禁用重试两轮，仍不行才认为真死了。
                stall_retry += 1
                if stall_retry <= 2:
                    print(f"== 连续落子无效，清空禁用重试（{stall_retry}/2）==")
                    banned.clear(); banned_pieces.clear(); piece_fail.clear()
                    ghost_occ.clear()
                    fails = 0
                    continue
                print("== 连续多次落子无效 ==")
                # 拖不动通常意味着这局已经卡住（比如没发牌），直接重开
                if "--auto" in args and attempts < 200:
                    attempts += 1
                    if restart_level(hwnd, box, hk=hk):
                        banned.clear(); banned_pieces.clear(); piece_fail.clear()
                        fails = 0
                        stall_retry = 0
                        continue
                print("   已停止")
                break
        else:
            fails = 0
            idle = 0
            # 注意：不要每步都清 ghost_occ——某些格会被反复判成「空」但游戏就是不让放，
            # 清掉就会一直选它。累计到一定数量再整体作废。
            if len(ghost_occ) > 12:
                ghost_occ.clear()
            banned.clear()
            done += 1
            collected += pick["colored"]
            for _k, _v in (pick.get("by_color") or {}).items():
                if _k in collected_by:
                    collected_by[_k] += _v
            best_collected = max(best_collected, collected)

    print(f"完成 {done} 步，本局收集 {collected} 个（最好 {best_collected}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
