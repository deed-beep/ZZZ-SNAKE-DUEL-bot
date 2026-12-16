# -*- coding: utf-8 -*-
"""蛇头解算（移植 legacy engine 的定版做法，2026-11-27）。

来源与依据（`docs/legacy/shex_蛇对蛇_代码详解.md` 第 (3) 节 + `perception.py` + `resource_head.py`）：
- **唯一的头信号是两只白色裂缝眼**：白阈值 R>213,G>213,B>208，单眼 8–1600 px，
  长宽比 ≥1.0；两颗眼间距 ≈12px（928×800 全分辨率）。
- **环测试**（决定性）：以眼对中点为中心，沿眼对的分离轴在半径 (7,11,15,19) 探 40 点，
  要求 ≥14 点落在橙色蛇身上——黄豆高光只有 6–7 点，身体内部杂散白点会拿满 40，
  所以还要形状约束。
- **朝向**：眼后是"脖子"（暖色），在眼对中点沿轴 ±26/±34 px 取 9×9 块量暖色占比，
  哪边暖就背对它 → 面向另一边。
- **蛇头格**：`leading_head` —— 前方边线 = 眼中点 + 0.5 格 × 朝向，
  该边线所在格就是"蛇头格"（边界带 epsilon 归前方格）。
"""
from __future__ import annotations

import math

import cv2
import numpy as np

# 928×800 工作分辨率下的定版常量
BASE = dict(CELL=32, EYE_SPACING=12, SLIT_MIN_PX=8, SLIT_MAX_PX=1600,
            RING_D=(7, 11, 15, 19), RING_MIN=14, PAIR_MIN_PX=10, PAIR_MAX_PX=200,
            PAIR_MIN_ELONG=1.0, NECK_D=(26, 34), NECK_HALF=4)
# 1264×1100 全分辨率 = 928×800 × 1.362
SCALE = 1264.0 / 928.0


def params(scale: float = SCALE):
    p = dict(BASE)
    p["CELL"] = int(round(BASE["CELL"] * scale))
    p["EYE_SPACING"] = BASE["EYE_SPACING"] * scale
    p["RING_D"] = tuple(d * scale for d in BASE["RING_D"])
    p["NECK_D"] = tuple(d * scale for d in BASE["NECK_D"])
    p["NECK_HALF"] = max(3, int(round(BASE["NECK_HALF"] * scale)))
    p["SLIT_MIN_PX"] = BASE["SLIT_MIN_PX"]
    p["SLIT_MAX_PX"] = int(round(BASE["SLIT_MAX_PX"] * scale * scale))
    return p


def _warm(img, cx, cy, ang, p):
    """单块周围"暖色蛇身"探针数（粗筛，真正的判据是环测试）。"""
    h, w = img.shape[:2]
    px, py = math.cos(ang + math.pi / 2), math.sin(ang + math.pi / 2)
    hits = 0
    for d in (4.0 * SCALE, 8.0 * SCALE):
        for s in (-1, 1):
            x = int(round(cx + s * d * px))
            y = int(round(cy + s * d * py))
            if 0 <= x < w and 0 <= y < h:
                b, g, r = img[y, x]
                if r > 150 and r >= g >= b and (int(r) - int(b)) > 60:
                    hits += 1
    return hits


def white_slits(img: np.ndarray, p=None):
    """白色裂缝（眼睛）候选。返回 [{c, n, elong, ang, warm}]。

    白阈值放宽到 205（原版 213）：加速闪光/吃豆闪白会把眼睛抬到 205–212，
    原阈值在这些帧直接丢眼。代价是白点变多，但配对还要过环测试。
    """
    p = p or params()
    b = img[:, :, 0].astype(np.int16)
    g = img[:, :, 1].astype(np.int16)
    r = img[:, :, 2].astype(np.int16)
    white = ((r > 205) & (g > 205) & (b > 200)).astype(np.uint8)
    n_lab, lab, st, cen = cv2.connectedComponentsWithStats(white, 8)
    out = []
    for j in range(1, n_lab):
        cnt = int(st[j, 4])
        if not (p["SLIT_MIN_PX"] <= cnt <= p["SLIT_MAX_PX"]):
            continue
        x, y, bw, bh = [int(v) for v in st[j, :4]]
        if bw > 90 * SCALE or bh > 90 * SCALE:
            continue
        ys, xs = np.nonzero(lab[y:y + bh, x:x + bw] == j)
        if len(xs) < 3:
            continue
        yy = ys.astype(np.float64)
        xx = xs.astype(np.float64)
        cy, cx = yy.mean() + y, xx.mean() + x
        dxc, dyc = xx - xx.mean(), yy - yy.mean()
        mu20 = float((dxc * dxc).mean())
        mu02 = float((dyc * dyc).mean())
        mu11 = float((dxc * dyc).mean())
        common = math.sqrt(max(1e-9, 4 * mu11 ** 2 + (mu20 - mu02) ** 2))
        l1 = (mu20 + mu02 + common) / 2
        l2 = (mu20 + mu02 - common) / 2
        elong = math.sqrt(max(l1, 1e-6) / max(l2, 1e-6))
        ang = 0.5 * math.atan2(2 * mu11, mu20 - mu02)
        # 细长的是单只眼；很大的圆块是"两只眼被闪光糊成一块"，也留着
        if elong < p["PAIR_MIN_ELONG"] and cnt < 600:
            continue
        out.append({"c": (float(cx), float(cy)), "n": cnt,
                    "elong": round(float(elong), 2), "ang": float(ang),
                    "warm": _warm(img, cx, cy, ang, p), "merged": cnt >= 600})
    return out


def _warm_at(img, x, y, p):
    h, w = img.shape[:2]
    if not (0 <= x < w and 0 <= y < h):
        return 0.0
    b, g, r = img[y, x]
    return 1.0 if (r > 150 and r >= g >= b and (int(r) - int(b)) > 60) else 0.0


def ring_hits(img, mx, my, ax, ay, p):
    """环测试：以眼对中点为中心，沿分离轴在多个半径上探 40 点，数落在蛇身上的点数。"""
    hits = 0
    total = 0
    for d in p["RING_D"]:
        for k in range(10):
            th = 2 * math.pi * k / 10
            # 绕分离轴旋转，轴与法向混合采样
            ux, uy = math.cos(th), math.sin(th)
            x = int(round(mx + d * (ax * ux + (-ay) * uy)))
            y = int(round(my + d * (ay * ux + ax * uy)))
            total += 1
            hits += int(_warm_at(img, x, y, p))
    return hits, total


def eye_pairs(img, slits, p=None):
    """两两配对：间距接近 EYE_SPACING、环测试过线。返回按分数排序的眼对。"""
    p = p or params()
    out = []
    for a in range(len(slits)):
        for b in range(a + 1, len(slits)):
            s1, s2 = slits[a], slits[b]
            if not (p["PAIR_MIN_PX"] <= s1["n"] <= p["PAIR_MAX_PX"]):
                continue
            if not (p["PAIR_MIN_PX"] <= s2["n"] <= p["PAIR_MAX_PX"]):
                continue
            dx = s1["c"][0] - s2["c"][0]
            dy = s1["c"][1] - s2["c"][1]
            dist = math.hypot(dx, dy)
            if not (0.55 * p["EYE_SPACING"] <= dist <= 1.9 * p["EYE_SPACING"]):
                continue
            mx = (s1["c"][0] + s2["c"][0]) / 2.0
            my = (s1["c"][1] + s2["c"][1]) / 2.0
            ax, ay = dx / max(dist, 1e-6), dy / max(dist, 1e-6)
            hits, total = ring_hits(img, mx, my, ax, ay, p)
            if hits < p["RING_MIN"]:
                continue
            quality = 100.0 * abs(dist - p["EYE_SPACING"]) + (total - hits)
            if quality > 3000:
                continue
            out.append({"mid": (mx, my), "axis": (ax, ay), "d": dist,
                        "hits": hits, "quality": round(quality, 1)})
    out.sort(key=lambda e: e["quality"])
    return out


def visual_heading(img, mid, axis, p=None):
    """朝向：**行进轴**（与眼对连线垂直）的两侧只有一个方向是蛇身（脖子在眼后）。

    注意 legacy 里 `travel_axis` 就是行进轴，不是眼对连线；眼对连线要转 90° 才是行进轴。
    返回 (dx,dy)（四方向之一）或 None。
    """
    p = p or params()
    ax, ay = axis
    # 行进轴 = 眼对连线的法向，取最接近水平/竖直的方向
    if abs(ax) >= abs(ay):
        axis_v = (0.0, 1.0) if ax > 0 else (0.0, 1.0)     # 眼睛横排 → 头朝上下
    else:
        axis_v = (1.0, 0.0)                                # 眼睛竖排 → 头朝左右
    scores = []
    for sign in (1, -1):
        vals = []
        half = p["NECK_HALF"]
        for dist in p["NECK_D"]:
            x = int(round(mid[0] + sign * axis_v[0] * dist))
            y = int(round(mid[1] + sign * axis_v[1] * dist))
            patch = img[max(0, y - half):y + half + 1, max(0, x - half):x + half + 1]
            if patch.size == 0:
                return None
            b = patch[:, :, 0].astype(np.int16)
            g = patch[:, :, 1].astype(np.int16)
            r = patch[:, :, 2].astype(np.int16)
            warm = ((r > 150) & (r >= g) & (g >= b) & ((r - b) > 60))
            vals.append(float(warm.mean()))
        scores.append(sum(vals) / len(vals))
    if max(scores) < 0.65 or min(scores) > 0.25 or abs(scores[0] - scores[1]) < 0.6:
        return None
    sign = -1 if scores[0] > scores[1] else 1
    return (sign * axis_v[0], sign * axis_v[1])


def leading_head(eye, heading, cell=44, cols=29, rows=25, extent=None):
    """蛇头格 = 前方边线所在格（legacy resource_head.leading_head 的移植）。"""
    eye = (float(eye[0]), float(eye[1]))
    if heading not in ((0, -1), (1, 0), (0, 1), (-1, 0)) and heading not in ((0.0, -1.0),):
        hx, hy = heading
        # 取最接近的四个方向之一
        if abs(hx) >= abs(hy):
            heading = (1 if hx > 0 else -1, 0)
        else:
            heading = (0, 1 if hy > 0 else -1)
    nose = 0.5 * cell if extent is None else max(4.0, min(0.75 * cell, float(extent)))
    edge = tuple(max(0.0, min((cols, rows)[i] * cell - 1e-5,
                              eye[i] + nose * heading[i])) for i in (0, 1))
    cellv = tuple(max(0, min((cols, rows)[i] - 1,
                             math.floor((edge[i] + 1e-5 * heading[i]) / cell)))
                  for i in (0, 1))
    return cellv, edge


def body_mass_heading(img, mid, axis, p=None, reach=1.3):
    """朝向兜底：头前方蛇身少、身后蛇身多。沿行进轴两侧各取 1.3 格范围数暖色像素。

    `axis` 是眼对连线；行进轴取它的法向，再按水平/竖直取整。
    """
    p = p or params()
    ax, ay = axis
    dirs = (0.0, 1.0) if abs(ax) >= abs(ay) else (1.0, 0.0)
    cell = p["CELL"]
    h, w = img.shape[:2]
    b = img[:, :, 0].astype(np.int16)
    g = img[:, :, 1].astype(np.int16)
    r = img[:, :, 2].astype(np.int16)
    warm = ((r > 150) & (r >= g) & (g >= b) & ((r - b) > 60))
    half = int(round(0.55 * cell))
    span = int(round(reach * cell))
    scores = []
    for sign in (1, -1):
        cx = int(round(mid[0] + sign * dirs[0] * span))
        cy = int(round(mid[1] + sign * dirs[1] * span))
        x0, x1 = max(0, cx - half), min(w, cx + half + 1)
        y0, y1 = max(0, cy - half), min(h, cy + half + 1)
        if x1 <= x0 or y1 <= y0:
            scores.append(0.0)
            continue
        scores.append(float(warm[y0:y1, x0:x1].mean()))
    if abs(scores[0] - scores[1]) < 0.10:
        return None
    # scores[0] 是 +dirs 方向（正前方候选），暖色多说明那是身体 → 背对它
    sign = -1.0 if scores[0] > scores[1] else 1.0
    return (sign * dirs[0], sign * dirs[1])


def solve_head(img: np.ndarray, cell=44, cols=29, rows=25, p=None,
               box=None, ox: float = 0.0, oy: float = 0.0,
               prev_heading=None, prev_mid=None):
    """一帧的蛇头。`box` 给了就只在窗口里找眼睛（legacy 的窗口化搜索），
    `ox/oy` 是窗口相对全图的偏移，用来把中点还原成全图坐标。
    """
    p = p or params()
    if box is not None:
        x0, y0, x1, y1 = box
        sub = img[y0:y1, x0:x1]
        ox, oy = float(x0), float(y0)
    else:
        sub = img
        ox = oy = 0.0
    slits = white_slits(sub, p)
    if len(slits) < 2:
        return None
    pairs = eye_pairs(sub, slits, p)
    if not pairs:
        return None
    # 眼对必须贴着橙色蛇身：满盘白点里能凑出很多"像眼睛"的对，只有蛇头那对挨着蛇。
    # 蛇头本身偏白（饱和度低），所以把橙色掩膜膨胀一格再判。
    b = sub[:, :, 0].astype(np.int16)
    g = sub[:, :, 1].astype(np.int16)
    r = sub[:, :, 2].astype(np.int16)
    warm = ((r > 150) & (r >= g) & (g >= b) & ((r - b) > 55)).astype(np.uint8)
    near = cv2.dilate(warm, np.ones((int(p["CELL"] * 1.2),) * 2, np.uint8))
    good = [c for c in pairs[:8]
            if 0 <= int(c["mid"][1]) < sub.shape[0] and 0 <= int(c["mid"][0]) < sub.shape[1]
            and near[int(c["mid"][1]), int(c["mid"][0])]]
    if not good:
        return None
    best = good[0]
    heading = visual_heading(sub, best["mid"], best["axis"], p)
    src = "neck"
    if heading is None:
        # 兜底 1：上一帧朝向（同一轴线才用）
        if prev_heading is not None and abs(prev_heading[0]) == abs(prev_heading[1]) is not True:
            pass
        if prev_heading is not None:
            ax, ay = best["axis"]
            vertical_pair = abs(ax) < abs(ay)          # 眼睛竖排 → 头朝左右
            hv_ok = ((abs(prev_heading[0]) > 0.5) == vertical_pair)
            if hv_ok:
                heading = (float(prev_heading[0]), float(prev_heading[1]))
                src = "prev"
        # 兜底 2：位移方向（眼睛在这一帧确实挪了）
        if heading is None and prev_mid is not None:
            dx = best["mid"][0] - prev_mid[0]
            dy = best["mid"][1] - prev_mid[1]
            if max(abs(dx), abs(dy)) >= 3:
                heading = (1.0 if dx > 0 else -1.0, 0.0) if abs(dx) > abs(dy) else \
                          (0.0, 1.0 if dy > 0 else -1.0)
                src = "motion"
        # 兜底 3：身体质量（头前方蛇身少）
        if heading is None:
            heading = body_mass_heading(sub, best["mid"], best["axis"], p)
            src = "body" if heading is not None else "none"
    if heading is None:
        return None
    mid = (best["mid"][0] + ox, best["mid"][1] + oy)
    cv, edge = leading_head(mid, heading, cell=cell, cols=cols, rows=rows)
    return {"mid": mid, "axis": best["axis"], "heading": heading, "hsrc": src,
            "cell": cv, "edge": edge, "pairs": pairs, "slits": slits}
