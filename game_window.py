"""Game window selection and client-pixel mapping. No input is sent here."""
import ntpath
import win32api
import win32gui as gui
import win32process as proc


def kind(hwnd):
    title = ''.join(gui.GetWindowText(hwnd).split()).replace('：', '').replace(':', '')
    if '三国冰河时代' not in title or not gui.GetClassName(hwnd).startswith('Chrome_WidgetWin'):
        return None
    if 'Edge' in title or 'Chrome' in title:
        return 'web'
    if title != '三国冰河时代':
        return None
    pid = proc.GetWindowThreadProcessId(hwnd)[1]
    handle = win32api.OpenProcess(0x1000, False, pid)
    try:
        name = ntpath.basename(proc.GetModuleFileNameEx(handle, 0)).lower()
    finally:
        handle.Close()
    if name == 'wechatappex.exe':
        return 'wechat'


def select_game():
    found = []
    def check(hwnd, _):
        if gui.IsWindowVisible(hwnd):
            mode = kind(hwnd)
            if mode:
                found.append((hwnd, mode))
        return True
    gui.EnumWindows(check, None)
    if len(found) > 1:
        front = gui.GetForegroundWindow()
        for item in found:
            if item[0] == front:
                return item
        raise RuntimeError('多个游戏窗口，请切到目标窗口按 F8')
    return found[0] if found else (None, 'web')


def frame_size(mode, w, h):
    if mode == 'web':
        return w, h
    if w < 320 or h < 480:
        raise SystemExit('微信窗口过小，请放大后重新开始')
    scale = max(1., 730 / min(w, h * .56))
    return round(w * scale), round(h * scale)


def physical(point, size, frame):
    if point is None:
        return None
    pos = tuple(round(v * n / m) for v, n, m in zip(point, size, frame))
    if any(not 0 < v < n for v, n in zip(pos, size)):
        raise SystemExit('鼠标坐标越界')
    return pos
