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


def fullscreen(hwnd, box):
    x,y,w,h=box
    rect=win32api.GetMonitorInfo(win32api.MonitorFromWindow(hwnd,2))['Monitor']
    return all(abs(a-b)<=3 for a,b in zip((x,y,x+w,y+h),rect))


def fullscreen_icon(strip):
    # 标题栏右侧：最小化横杠、两个对角、关闭圆环，均须匹配。
    import cv2
    import numpy as np
    h,w=strip.shape[:2]
    for scale in (1,1.25,1.5,1.75,2,2.25,2.5,3):
        sw,sh=round(180*scale),round(42*scale)
        if sh>h or sw>w:
            continue
        roi=cv2.resize(strip[:sh,-sw:],(180,42),interpolation=cv2.INTER_AREA)
        gray=roi.mean(axis=2)
        if (gray>205).mean()<.76:
            continue
        mask=(gray<155).astype(np.uint8)
        parts=cv2.connectedComponentsWithStats(mask)[2][1:]
        def near(cx,cy,bw,bh):
            return any(abs(x+a/2-cx)<=4 and abs(y+b/2-cy)<=3 and
                       abs(a-bw)<=3 and abs(b-bh)<=3 for x,y,a,b,_ in parts)
        if not (near(76,22,14,3) and near(152,23,17,17)):
            continue
        # 两个角在某些缩放比例下会相连，按整体外框判断方向。
        yy,xx=np.nonzero(mask[10:35,102:126])
        if not 32<=len(xx)<=118:
            continue
        x,y,a,b=cv2.boundingRect(mask[10:35,102:126])
        if not (11<=a<=18 and 11<=b<=18):
            continue
        icon=cv2.resize(mask[10+y:10+y+b,102+x:102+x+a],(14,14),interpolation=cv2.INTER_NEAREST)
        if (icon[:4,-4:].sum()>=6 and icon[-4:,:4].sum()>=6 and
                icon[:4,:4].sum()+icon[-4:,-4:].sum()<=3 and icon[5:9,5:9].sum()<=3):
            return round(w-sw+(102+x+a/2)*scale),round((10+y+b/2)*scale)
    return None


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
