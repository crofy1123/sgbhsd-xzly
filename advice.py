"""实时建议：读盘面 + 手牌 → 算最优落点 → 打印。

自包含（不依赖其他文件），在虚拟机里跑：
  python3 advice.py

关键差别：真实游戏是「横移 + 重力下落」，玩家只能选列，
所以对每个方块只枚举列（0~7），落点高度由重力决定。
"""
import base64
import json
import sys
import time
import urllib.request
from itertools import permutations

try:
    import websocket
except ImportError:
    print("缺 websocket-client:  pip3 install --break-system-packages websocket-client")
    sys.exit(1)

import cv2
import numpy as np

CDP = "http://127.0.0.1:9222"
GRID = 8
CELL = 43.0          # 手牌格子边长（实测）

LINE_W = 4000.0      # 消一行的收益
HOLE_W = 120.0       # 每个洞的惩罚
TOPMASS_W = 8.0      # 上方堆积的惩罚


# ───────────────────── 读取 ─────────────────────
GRAB_JS = r"""
(() => {
  const out = {ok:false, w:0, h:0, data:null};
  function dig(win, doc, d) {
    if (!win || !doc || d > 6) return null;
    const cvs = doc.querySelectorAll('canvas');
    if (cvs.length) return cvs[0];
    for (const f of doc.querySelectorAll('iframe')) {
      let w2, d2;
      try { w2 = f.contentWindow; d2 = f.contentDocument; } catch (e) { continue; }
      if (!w2 || !d2) continue;
      const r = dig(w2, d2, d + 1);
      if (r) return r;
    }
    return null;
  }
  const c = dig(window, document, 0);
  if (!c) return out;
  out.w = c.width; out.h = c.height;
  try { out.data = c.toDataURL('image/png'); out.ok = true; } catch (e) {}
  return out;
})()
"""


def grab(ws_url):
    """取游戏画面。优先 canvas.toDataURL，全黑则改用 CDP 截屏。

    WebGL canvas 默认 preserveDrawingBuffer=false，toDataURL 只在渲染的
    恰好一瞬有内容，其它时刻拿到全黑图。所以必须检查并把截屏作为兜底。
    """
    ws = websocket.create_connection(ws_url, timeout=20)
    try:
        # --- 1) 试 toDataURL ---
        ws.send(json.dumps({"id": 1, "method": "Runtime.evaluate",
                            "params": {"expression": GRAB_JS, "returnByValue": True,
                                       "awaitPromise": True}}))
        img = None
        t0 = time.time()
        ws.settimeout(1.0)
        while time.time() - t0 < 15:
            try:
                raw = ws.recv()
            except Exception:
                continue
            if not raw:
                continue
            m = json.loads(raw)
            if m.get("id") == 1:
                v = m.get("result", {}).get("result", {}).get("value")
                if v and v.get("data"):
                    buf = np.frombuffer(base64.b64decode(v["data"].split(",", 1)[1]), np.uint8)
                    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                break
        if img is not None and float(img.std()) > 5.0:
            return img

        # --- 2) 兜底：CDP 截屏（走合成器，不受 WebGL 缓冲影响）---
        ws.send(json.dumps({"id": 2, "method": "Page.enable", "params": {}}))
        t0 = time.time()
        ws.settimeout(1.0)
        while time.time() - t0 < 8:
            try:
                raw = ws.recv()
            except Exception:
                continue
            if raw:
                m = json.loads(raw)
                if m.get("id") == 2:
                    break

        ws.send(json.dumps({"id": 3, "method": "Page.captureScreenshot",
                            "params": {"format": "png", "captureBeyondViewport": True}}))
        t0 = time.time()
        ws.settimeout(1.0)
        while time.time() - t0 < 25:
            try:
                raw = ws.recv()
            except Exception:
                continue
            if not raw:
                continue
            m = json.loads(raw)
            if m.get("id") == 3:
                d = m.get("result", {}).get("data")
                if d:
                    buf = np.frombuffer(base64.b64decode(d), np.uint8)
                    return cv2.imdecode(buf, cv2.IMREAD_COLOR)
                break
        return None
    finally:
        try:
            ws.close()
        except Exception:
            pass

def find_board(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.int16)
    mask = ((rgb[:, :, 0] < 75) & (rgb[:, :, 2] > 50) &
            (rgb[:, :, 2] > rgb[:, :, 0] + 8)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if w < 300 or h < 300 or not (0.85 <= w / float(h) <= 1.18):
            continue
        if best is None or w * h > best[2] * best[3]:
            best = (x, y, w, h)
    return best


def read_board(gray, box, th=110):
    x, y, w, h = box
    cw, ch = w / 8.0, h / 8.0
    out = []
    for r in range(8):
        row = []
        for c in range(8):
            cx = int(x + (c + 0.5) * cw)
            cy = int(y + (r + 0.5) * ch)
            hh, ww = int(ch * 0.30), int(cw * 0.30)
            p = gray[cy - hh:cy + hh, cx - ww:cx + ww]
            row.append(1 if (p.size and p.mean() > th) else 0)
        out.append(row)
    return out


def find_blocks(gray, board_box, tray_offsets=(30,220)):
    x, y, w, h = board_box
    y0, y1 = y + h + tray_offsets[0], min(gray.shape[0], y + h + tray_offsets[1])
    sub = gray[y0:y1, :]
    gx = cv2.Sobel(sub, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(sub, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    m = (mag > 60).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        if cv2.contourArea(c) < 200:
            continue
        bx, by, bw, bh = cv2.boundingRect(c)
        if bw < 30 or bh < 30 or bh > 220:
            continue
        out.append((bx, by + y0, bw, bh))
    out.sort(key=lambda b: b[0])
    merged = True
    while merged:
        merged = False
        for i in range(len(out)):
            for j in range(i + 1, len(out)):
                x1, y1_, w1, h1 = out[i]
                x2, y2, w2, h2 = out[j]
                dx = max(0, max(x1, x2) - min(x1 + w1, x2 + w2))
                dy = max(0, max(y1_, y2) - min(y1_ + h1, y2 + h2))
                if dx <= 14 and dy <= 14:
                    nx, ny = min(x1, x2), min(y1_, y2)
                    out[i] = (nx, ny, max(x1 + w1, x2 + w2) - nx,
                              max(y1_ + h1, y2 + h2) - ny)
                    out.pop(j)
                    merged = True
                    break
            if merged:
                break
    out.sort(key=lambda b: b[0])
    return out


def read_block(gray, box, ratio=0.90, sd_min=5.0):
    """块内判定。双判据：亮度接近块内最亮 + 有纹理。

    只用亮度会失败：方块和背景亮度接近时（差值 <10%），
    阈值会把空格一起算进去。方块内部有冰晶纹理（局部 sd 高），
    背景平滑（sd 低），用 sd 作为第二判据。
    """
    bx, by, bw, bh = box
    pc = max(1, int(round(bw / CELL)))
    pr = max(1, int(round(bh / CELL)))
    sw, sh = bw / float(pc), bh / float(pr)
    means, sds = [], []
    for r in range(pr):
        mr, sr = [], []
        for c in range(pc):
            cx = int(bx + (c + 0.5) * sw)
            cy = int(by + (r + 0.5) * sh)
            p = gray[max(0, cy - 11):cy + 11, max(0, cx - 11):cx + 11]
            if p.size < 40:
                mr.append(0.0)
                sr.append(0.0)
            else:
                mr.append(float(p.mean()))
                sr.append(float(p.std()))
        means.append(mr)
        sds.append(sr)
    # 平滑雪地有时比冰块亮，不能让不具备实体纹理的格子抬高门槛。
    flat = [means[r][c] for r in range(pr) for c in range(pc)
            if sds[r][c] >= sd_min]
    if not flat:
        return None
    ref = max(flat)
    thr = ref * ratio
    cells = [(c, r) for r in range(pr) for c in range(pc)
             if means[r][c] >= thr and sds[r][c] >= sd_min]
    if not cells:
        return None
    mc = min(c for c, _ in cells)
    mrr = min(r for _, r in cells)
    cells = [(c - mc, r - mrr) for c, r in cells]
    w = max(c for c, _ in cells) + 1
    h = max(r for _, r in cells) + 1
    return {"box": [bx, by, bw, bh], "pc": pc, "pr": pr,
            "ref": round(ref, 1), "thr": round(thr, 1),
            "means": [[round(v, 1) for v in row] for row in means],
            "sds": [[round(v, 1) for v in row] for row in sds],
            "cells": cells, "w": w, "h": h, "n": len(cells)}

def read_state(ws_url):
    bgr = grab(ws_url)
    if bgr is None:
        return None
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    box = find_board(bgr)
    if not box:
        return None
    board = read_board(gray, box)
    pieces = []
    for b in find_blocks(gray, box):
        r = read_block(gray, b)
        if r and r["n"] > 0 and r["ref"] >= 170:
            pieces.append(r)
    return {"board": board, "pieces": pieces}


def read_state_stable(ws_url, tries=4):
    """连续抓帧，两次识别一致才采信。

    方块淡入、消行动画期间，画面和静止态不同，单次抓图容易读错
    （实测读到过 3 块手牌识别成 4 块的假象）。两次一致才认为是稳定态。
    """
    prev_sig = None
    last = None
    for _ in range(tries):
        st = read_state(ws_url)
        if st is not None:
            last = st
            sig = tuple(sorted((p["n"], p["w"], p["h"]) for p in st["pieces"]))
            if prev_sig is not None and sig == prev_sig:
                return st, True
            prev_sig = sig
        time.sleep(0.3)
    return last, False


# ───────────────────── 模拟 ─────────────────────
def can_place(bd, cells, dc, dr):
    for c, r in cells:
        cc, rr = dc + c, dr + r
        if not (0 <= cc < GRID and 0 <= rr < GRID):
            return False
        if bd[rr][cc]:
            return False
    return True


def gravity_dr(bd, cells, dc):
    """方块从上方落下，返回最终停留的行偏移。放不下返回 None。"""
    last = None
    for dr in range(GRID):
        if can_place(bd, cells, dc, dr):
            last = dr
        else:
            break
    # 再确认这个位置是最低的（下方不能再落）
    while last is not None and can_place(bd, cells, dc, last + 1):
        last += 1
    return last


def apply(bd, cells, dc, dr):
    nb = [row[:] for row in bd]
    for c, r in cells:
        nb[dr + r][dc + c] = 1
    rows = [r for r in range(GRID) if all(nb[r])]
    cols = [c for c in range(GRID) if all(nb[r][c] for r in range(GRID))]
    for r in rows:
        for c in range(GRID):
            nb[r][c] = 0
    for c in cols:
        for r in range(GRID):
            nb[r][c] = 0
    return nb, len(rows) + len(cols)


def quality(bd):
    """盘面评估（方块固定不下落的游戏）。

    核心是「完成度平方和」：cnt**2 让「已经很满的行列」价值更高，
    从而引导方块往缺口小的地方补，而不是到处撒一点。

    对比过两种方案：
      缺口^1.6：倾向填空得多的行列 → 越填越散，最满只到 6/8
      cnt^2   ：倾向补接近满的行列 → 能堆到 7/8，差一格就消
    """
    s = 0.0
    for r in range(GRID):
        s += sum(bd[r]) ** 2
    for c in range(GRID):
        s += sum(1 for r in range(GRID) if bd[r][c]) ** 2
    # 总量惩罚：填得越多越被动
    s -= sum(sum(row) for row in bd) * 4.0
    # 孤立空洞：四面被围，再也填不进去
    holes = 0
    for r in range(GRID):
        for c in range(GRID):
            if bd[r][c]:
                continue
            up = r == 0 or bd[r - 1][c]
            dn = r == GRID - 1 or bd[r + 1][c]
            lf = c == 0 or bd[r][c - 1]
            rt = c == GRID - 1 or bd[r][c + 1]
            if up and dn and lf and rt:
                holes += 1
    s -= holes * 100.0
    return s



def score_state(bd, lines):
    return lines * LINE_W + quality(bd)


def all_moves(bd, piece):
    """所有可放置的 (dc, dr)。

    注意：这游戏不是俄罗斯方块——方块放下去就固定在原地，不会下落。
    盘面上大量方块悬在中上部、下方留空就是证据。
    所以枚举棋盘上所有空位，不要求重力落到最底。
    """
    out = []
    for dr in range(GRID - piece["h"] + 1):
        for dc in range(GRID - piece["w"] + 1):
            if can_place(bd, piece["cells"], dc, dr):
                out.append((dc, dr))
    return out


def plan(bd, pieces, beam=40, future_bonus=None):
    """整手规划：枚举排放顺序 × 每块的列，按「最终盘面」评分。

    注意：不能按「每步累计」评分——放方块必然降低盘面质量，
    累计会偏向「中途看起来好」的路线，最终反而更差。
    正确做法是只比较终局：消行总收益 + 最终盘面质量。
    """
    if not pieces:
        return 0.0, []
    n = len(pieces)
    if n > 4:
        # 阶乘太大：5! = 120、6! = 720，只取前 n 种「按宽度降序」的固定顺序
        from itertools import islice
        orders = list(islice(permutations(range(n)), 24))
        orders.insert(0, tuple(sorted(range(n), key=lambda i: -pieces[i]["n"])))
        orders = list(dict.fromkeys(orders))
    else:
        orders = list(permutations(range(n)))
    best = None
    for order in orders:
        # (board, moves, 累计消行)
        states = [(bd, [], 0)]
        ok = True
        for idx in order:
            pc = pieces[idx]
            nxt = []
            for b, mv, tl in states:
                for (dc, dr) in all_moves(b, pc):
                    nb, ln = apply(b, pc["cells"], dc, dr)
                    nxt.append((nb, mv + [(idx, dc, dr, ln)], tl + ln))
            if not nxt:
                ok = False
                break
            # 中间排序用「消行 + 当前质量」，只为剪枝保留多样性
            nxt.sort(key=lambda t: -(t[2] * LINE_W + quality(t[0])))
            states = nxt[:beam]
        if not ok:
            continue
        for b, mv, tl in states:
            final = tl * LINE_W + quality(b)
            if future_bonus is not None:
                final += future_bonus(b)
            if best is None or final > best[0]:
                best = (final, mv)
    return best if best else (0.0, [])


# ───────────────────── 展示 ─────────────────────
def show(bd, title=""):
    if title:
        print(title)
    for r in bd:
        print("   " + ''.join('#' if v else '.' for v in r))


def shape_ascii(pc):
    g = [['.'] * pc["w"] for _ in range(pc["h"])]
    for c, r in pc["cells"]:
        g[r][c] = '#'
    return [''.join(row) for row in g]


def main():
    targets = json.load(urllib.request.urlopen(CDP + "/json/list", timeout=10))
    page = [t for t in targets if t.get("type") == "page" and "sgbhsd" in (t.get("url") or "")]
    page = (page or [t for t in targets if t.get("type") == "page"])[0]

    st, stable = read_state_stable(page["webSocketDebuggerUrl"])
    if not st:
        print("读取失败（游戏窗口在吗？）")
        return
    if not stable:
        print("⚠ 画面可能在动画中，连抓 4 次结果不一致，下面是最后一次的读数\n")
    bd, pieces = st["board"], st["pieces"]
    show(bd, "当前盘面:")

    if not pieces:
        print("\n没识别到手牌。")
        return

    print(f"\n手牌 {len(pieces)} 块:")
    for i, p in enumerate(pieces):
        print(f"  第{i+1}块 ({p['n']}格 {p['w']}x{p['h']}):")
        for line in shape_ascii(p):
            print(f"     {line}")

    t0 = time.time()
    sc, moves = plan(bd, pieces)
    dt = time.time() - t0

    if not moves:
        print("\n" + "!" * 44)
        print("当前手牌三块都无处可放")
        print("!" * 44)
        print("\n各列顶部被占的行（0=最上面）：")
        for c in range(GRID):
            top = None
            for r in range(GRID):
                if bd[r][c]:
                    top = r
                    break
            mark = "  ← 堵死" if top is not None and top <= 1 else ""
            print(f"  第 {c+1} 列: {('第 ' + str(top+1) + ' 行') if top is not None else '全空'}{mark}")
        print("\n（这游戏方块不会下落，只要目标格全空就能放，所以是真无解）")
        print("\n→ 需要用道具清屏，或者这局到此为止。")
        return

    q0 = quality(bd)
    print(f"\n{'='*44}")
    print(f"建议落点（{dt:.2f}s 计算）")
    print(f"{'='*44}")
    cur = bd
    total_lines = 0
    for step, (idx, dc, dr, ln) in enumerate(moves, 1):
        p = pieces[idx]
        print(f"\n第 {step} 手：「{p['n']}格」放到 第 {dr+1} 行 第 {dc+1} 列")
        for line in shape_ascii(p):
            print(f"        {line}")
        if ln:
            print(f"        ★ 这一步消 {ln} 行/列")
            total_lines += ln
        cur, _ = apply(cur, p["cells"], dc, dr)

    q1 = quality(cur)
    print(f"\n预计消除 {total_lines} 行/列")
    if total_lines:
        gain = total_lines * LINE_W
        print(f"总评分：{q0:.0f} → {q1 + gain:.0f}"
              f"（消行 +{gain:.0f}，盘面 {q1:.0f}）")
    else:
        print(f"盘面质量：{q0:.0f} → {q1:.0f}（{'变好' if q1 > q0 else '变差'}）")

    # 最接近满的行列：告诉玩家下一步该往哪使劲
    def closest(b):
        rows = [(sum(b[r]), '行', r + 1) for r in range(GRID)]
        cols = [(sum(1 for r in range(GRID) if b[r][c]), '列', c + 1) for c in range(GRID)]
        allx = [(v, t, i) for v, t, i in rows + cols if v < GRID]
        allx.sort(key=lambda x: -x[0])
        return allx[:3]

    print("\n最接近填满的（差得越少越值得补）：")
    for v, t, i in closest(cur):
        print(f"  第 {i} {t}: {v}/8，还差 {GRID - v} 格")

    # 死局预警：空格太少 / 孤立空格太多，下一批手牌可能就放不下了
    empties = [(r, c) for r in range(GRID) for c in range(GRID) if not cur[r][c]]
    n_empty = len(empties)
    # 真正没用的空格：四面都是墙，连 1x2 的方块都放不进去
    iso = 0
    for r, c in empties:
        has_nb = False
        for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < GRID and 0 <= cc < GRID and not cur[rr][cc]:
                has_nb = True
                break
        if not has_nb:
            iso += 1
    print(f"\n剩余空格 {n_empty} 个（棋盘 64 格）")
    if n_empty < 14:
        print(f"  ⚠ 危险：很可能下一批手牌就放不下了")
    elif n_empty < 24:
        print(f"  ⚠ 偏紧：再撑 1~2 批手牌")
    if iso >= 6:
        print(f"  ⚠ 有 {iso} 个空格被夹在中间，实际上已经没法用")
    print(f"  {'孤立空格 ' + str(iso) + ' 个' if iso else '没有孤立空格'}")

    show(cur, "\n三手之后的盘面:")


if __name__ == "__main__":
    main()
