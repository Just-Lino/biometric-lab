"""Синтетические лица: параметрический «фоторобот», нарисованный программно. Реальные люди и их фотографии не используются.

У каждого человека (номер pid) свои неизменные черты: форма головы, глаза, брови, нос, рот, оттенок кожи, причёска, борода, очки.
Снимки одного человека (imp = 1..N) различаются поворотом и наклоном головы, светом, мимикой, масштабом, фоном, одеждой,
размытием, шумом и сжатием JPEG; снимок 1 фронтальный и самый лёгкий, дальше сложность растёт.
Генератор детерминирован: (pid, imp) всегда даёт одно и то же изображение."""
from __future__ import annotations

import math

import cv2
import numpy as np

SIZE = 300          # итоговый размер снимка, px (квадрат, как в LFW)
SS = 2              # рисуем в двойном разрешении и уменьшаем: гладкие края
N_PERSONS = 50
N_IMPRESSIONS = 10

_SKIN = [(255, 224, 200), (244, 208, 178), (231, 183, 146), (212, 156, 114), (180, 124, 84), (141, 94, 62), (102, 68, 46)]
_HAIR = [(18, 14, 12), (38, 26, 18), (66, 44, 28), (104, 70, 40), (168, 128, 70), (196, 160, 96), (140, 60, 30), (150, 150, 150)]
_IRIS = [(40, 26, 14), (70, 44, 24), (110, 78, 40), (120, 110, 60), (140, 120, 70), (100, 100, 100)]  # RGB
_SHIRT = [(40, 60, 120), (160, 50, 50), (60, 110, 80), (210, 210, 210), (30, 30, 36), (190, 150, 60), (110, 70, 130), (80, 130, 170)]
_STYLES = ["short", "short", "side", "long", "curly", "bald", "buzz"]


def _identity(pid: int) -> dict:
    r = np.random.RandomState(7000 + pid * 17)
    skin = np.array(_SKIN[r.randint(len(_SKIN))], np.float32) + r.uniform(-8, 8, 3)
    hair_i = r.randint(len(_HAIR))
    style = _STYLES[r.randint(len(_STYLES))]
    return {
        "skin": np.clip(skin, 30, 255), "a": r.uniform(0.82, 1.05), "b": r.uniform(0.9, 1.08), "jaw": r.uniform(0.08, 0.36),
        "ear": r.uniform(0.9, 1.25), "eye_u": r.uniform(0.40, 0.52), "eye_v": r.uniform(-0.27, -0.17), "eye_w": r.uniform(0.15, 0.22),
        "eye_h": r.uniform(0.36, 0.55), "tilt": r.uniform(-0.12, 0.14), "iris": np.array(_IRIS[r.randint(len(_IRIS))], np.float32),
        "brow_t": r.uniform(2.5, 7.0), "brow_gap": r.uniform(0.12, 0.2), "brow_arch": r.uniform(0.0, 0.05), "brow_dark": r.uniform(0.5, 1.0),
        "nose_len": r.uniform(0.10, 0.22), "nose_w": r.uniform(0.10, 0.17), "mouth_v": r.uniform(0.46, 0.57), "mouth_w": r.uniform(0.24, 0.38),
        "lip": r.uniform(0.012, 0.03), "hair": np.array(_HAIR[hair_i], np.float32) * r.uniform(0.85, 1.15), "style": style,
        "hairline": r.uniform(0.50, 0.70), "part": r.uniform(-0.4, 0.4),
        "beard": r.choice(["none", "none", "none", "stubble", "full", "mustache"]) if style != "buzz" or True else "none",
        "glasses": r.rand() < 0.18, "freckle": r.rand() < 0.2,
    }


def _bg(rng: np.random.RandomState, n: int) -> np.ndarray:
    c1, c2 = rng.uniform(60, 235, 3), rng.uniform(60, 235, 3)
    t = np.linspace(0, 1, n, dtype=np.float32)
    ang = rng.uniform(0, 2 * math.pi)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) / n
    g = np.clip((xx * math.cos(ang) + yy * math.sin(ang)) * 0.8 + 0.1, 0, 1)[..., None]
    bg = c1 * (1 - g) + c2 * g
    noise = cv2.GaussianBlur(rng.randn(n, n).astype(np.float32), (0, 0), n / 18)
    return np.clip(bg + noise[..., None] * 38, 0, 255)


def _render_head(idn: dict, imp: int, rng: np.random.RandomState):
    """Голова на однотонном слое: (BGR uint8, маска uint8). Центр лица в центре кадра, повороты потом."""
    n = SIZE * SS
    k = n / 300.0
    lv = 0.0 if imp <= 1 else min(1.0, 0.25 + (imp - 2) * 0.09)  # сложность снимка
    yaw = math.radians(rng.uniform(-24, 24) * lv * (0.5 + rng.rand()))
    pitch = rng.uniform(-0.09, 0.09) * lv
    expr = 0 if imp <= 1 else rng.choice([0, 0, 1, 1, 2])  # 0 нейтральное, 1 улыбка, 2 рот открыт
    brow_up = rng.uniform(0, 0.03) * lv
    cx, cy = n * 0.5, n * 0.5
    A, B = 78 * k * idn["a"], 100 * k * idn["b"]
    skin = idn["skin"]
    im = np.zeros((n, n, 3), np.uint8)
    mask = np.zeros((n, n), np.uint8)
    cy_c, sy, cyw = math.cos(yaw), math.sin(yaw), math.cos(yaw)

    def rgb2bgr(c): return tuple(int(v) for v in np.clip(c[::-1], 0, 255))

    def poly(pts, col, m=True):
        p = np.round(np.array(pts, np.float32) * 16).astype(np.int32)
        cv2.fillPoly(im, [p], rgb2bgr(col), cv2.LINE_AA, 4)
        if m: cv2.fillPoly(mask, [p], 255, cv2.LINE_AA, 4)

    def ell(c, ax, ang, col, m=True, th=-1):
        cv2.ellipse(im, (int(c[0] * 16), int(c[1] * 16)), (max(1, int(ax[0] * 16)), max(1, int(ax[1] * 16))), ang, 0, 360, rgb2bgr(col), th, cv2.LINE_AA, 4)
        if m and th < 0: cv2.ellipse(mask, (int(c[0] * 16), int(c[1] * 16)), (max(1, int(ax[0] * 16)), max(1, int(ax[1] * 16))), ang, 0, 360, 255, -1, cv2.LINE_AA, 4)

    def X(u, v, zs=1.0):
        """Нормированные координаты лица -> пиксели с учётом поворота головы (yaw) и наклона (pitch)."""
        z = math.sqrt(max(0.04, 1 - u * u - 0.35 * v * v)) * zs
        ux = u * cy_c + z * sy * 0.95
        vv = v + pitch * (0.35 + 0.65 * z)
        return cx + A * ux, cy + B * vv

    # --- одежда и шея ---
    shirt = np.array(_SHIRT[rng.randint(len(_SHIRT))], np.float32) * rng.uniform(0.8, 1.1)
    sh_y = cy + B * 1.18
    poly([(cx - A * 0.34, cy + B * 0.6), (cx + A * 0.34, cy + B * 0.6), (cx + A * 0.4, sh_y + 20 * k), (cx - A * 0.4, sh_y + 20 * k)], skin * 0.78)
    poly([(cx - A * 0.42, sh_y), (cx - A * 1.9, sh_y + 40 * k), (cx - A * 2.2, n), (cx + A * 2.2, n), (cx + A * 1.9, sh_y + 40 * k), (cx + A * 0.42, sh_y)], shirt)
    poly([(cx - A * 0.4, sh_y - 4 * k), (cx, sh_y + 40 * k), (cx + A * 0.4, sh_y - 4 * k)], skin * 0.72)

    # --- волосы сзади ---
    hair = idn["hair"]
    style = idn["style"]
    if style == "long":
        poly([(cx - A * 1.25, cy - B * 0.2), (cx - A * 1.45, cy + B * 1.1), (cx + A * 1.45, cy + B * 1.1), (cx + A * 1.25, cy - B * 0.2)], hair)
        ell((cx, cy - B * 0.2), (A * 1.3, B * 1.0), 0, hair)
    elif style in ("short", "side", "curly", "buzz"):
        ex = 1.18 if style == "curly" else 1.1
        ey = 1.1 if style == "curly" else 0.98
        sc = 0.45 if style == "buzz" else 1.0
        ell((cx, cy - B * 0.18), (A * ex * (0.9 + 0.1 * sc), B * ey * (0.9 + 0.1 * sc)), 0, hair * (0.75 if style == "buzz" else 1.0))
    # уши
    for s in (-1, 1):
        ex, ey = X(s * 1.0, -0.02, 0.2)
        ell((ex, ey), (A * 0.12 * idn["ear"], B * 0.17 * idn["ear"]), 0, skin * 0.92)

    # --- лицо с освещением ---
    pts = []
    for t in np.linspace(0, 2 * math.pi, 160, endpoint=False):
        u, v = math.cos(t), math.sin(t)
        wf = 1 - idn["jaw"] * max(0, v) ** 2 - 0.07 * max(0, -v) ** 2
        ch = 1 + 0.05 * max(0, v) ** 8
        pts.append((cx + A * u * wf * (0.93 + 0.07 * cy_c) + A * 0.02 * sy, cy + B * v * ch + B * pitch * 0.4))
    face_m = np.zeros((n, n), np.uint8)
    cv2.fillPoly(face_m, [np.round(np.array(pts, np.float32) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    U = np.clip((xx - cx) / (A * 1.02), -1, 1)
    V = np.clip((yy - cy) / (B * 1.02), -1, 1)
    NZ = np.sqrt(np.maximum(0.02, 1 - U * U - V * V * 0.9))
    lx = rng.uniform(-0.9, 0.9) * lv + 0.1
    ly = rng.uniform(-0.6, 0.4) * lv - 0.1
    L = np.array([lx, ly, 0.85]); L /= np.linalg.norm(L)
    dif = np.maximum(0, U * L[0] + V * L[1] + NZ * L[2])
    shade = 0.5 + 0.62 * dif
    shade /= max(0.8, float(shade[face_m > 128].mean()))
    # шум кожи
    sk = cv2.GaussianBlur(rng.randn(n, n).astype(np.float32), (0, 0), 1.2 * k) * 0.025 + cv2.GaussianBlur(rng.randn(n, n).astype(np.float32), (0, 0), 14 * k) * 0.08
    skin_img = skin[None, None, :] * (shade + sk)[..., None]
    # румянец и лёгкая тень под подбородком
    blush = np.zeros((n, n), np.float32)
    for s in (-1, 1):
        bx, by = X(s * 0.55, 0.18)
        cv2.circle(blush, (int(bx), int(by)), int(A * 0.2), 1.0, -1)
    blush = cv2.GaussianBlur(blush, (0, 0), A * 0.12)
    skin_img[..., 0] -= blush * 8; skin_img[..., 1] -= blush * 14
    fm = (face_m.astype(np.float32) / 255.0)[..., None]
    base = im.astype(np.float32)
    skin_bgr = np.clip(skin_img[..., ::-1], 0, 255)
    im[:] = np.clip(base * (1 - fm) + skin_bgr * fm, 0, 255).astype(np.uint8)
    mask[:] = np.maximum(mask, face_m)

    def darken(m_f, strength):
        nonlocal im
        mf = cv2.GaussianBlur(m_f, (0, 0), A * 0.035)
        f = (1 - strength * mf * fm[..., 0])[..., None]
        im = np.clip(im.astype(np.float32) * f, 0, 255).astype(np.uint8)

    def lighten(m_f, strength):
        nonlocal im
        mf = cv2.GaussianBlur(m_f, (0, 0), A * 0.05) * fm[..., 0]
        im = np.clip(im.astype(np.float32) + (255 - im.astype(np.float32)) * (strength * mf)[..., None], 0, 255).astype(np.uint8)

    # --- глаза ---
    eye_open = 1.0
    sock = np.zeros((n, n), np.float32)
    for s in (-1, 1):
        u0 = s * idn["eye_u"]
        ex, ey = X(u0, idn["eye_v"], 0.9)
        far = 1 - 0.18 * (sy * s) * (1 if yaw else 0) if abs(yaw) > 0.02 else 1.0
        ew = A * idn["eye_w"] * max(0.6, far) * (0.85 + 0.15 * cy_c)
        eh = ew * idn["eye_h"] * eye_open
        ang = -s * math.degrees(idn["tilt"]) * 0.8
        cv2.ellipse(sock, (int(ex), int(ey)), (int(ew * 1.7), int(eh * 2.6)), ang, 0, 360, 1.0, -1)
        ell((ex, ey), (ew, eh), ang, (232, 226, 220))
        ir = eh * 1.0
        ix = ex + sy * ew * 0.25
        ell((ix, ey), (ir, ir), 0, idn["iris"])
        ell((ix, ey), (ir * 0.5, ir * 0.5), 0, (8, 8, 10))
        ell((ix - ir * 0.3, ey - ir * 0.3), (max(1, ir * 0.18),) * 2, 0, (250, 250, 250))
        cv2.ellipse(im, (int(ex * 16), int(ey * 16)), (int(ew * 16), int(eh * 16)), ang, 200, 340, rgb2bgr(skin * 0.25), max(2, int(2.2 * k)), cv2.LINE_AA, 4)
        cv2.ellipse(im, (int(ex * 16), int(ey * 16)), (int(ew * 16), int(eh * 16)), ang, 20, 160, rgb2bgr(skin * 0.55), max(1, int(1.2 * k)), cv2.LINE_AA, 4)
        # бровь
        by0 = idn["eye_v"] - idn["brow_gap"] - brow_up - (0.03 if expr == 2 else 0)
        bpts = []
        for q in np.linspace(-1, 1, 14):
            bu = u0 + q * idn["eye_w"] * 1.5 * s
            bv = by0 - idn["brow_arch"] * (1 - q * q) + 0.012 * q * s * 0
            bx2, by2 = X(bu, bv, 0.85)
            bpts.append((bx2, by2))
        for i in range(len(bpts) - 1):
            th = idn["brow_t"] * k * (1 - 0.5 * abs(i / 13 - 0.4))
            cv2.line(im, (int(bpts[i][0] * 16), int(bpts[i][1] * 16)), (int(bpts[i + 1][0] * 16), int(bpts[i + 1][1] * 16)),
                     rgb2bgr(hair * (0.55 + 0.35 * (1 - idn["brow_dark"]) + 0.2)), max(2, int(th)), cv2.LINE_AA, 4)
    darken(sock, 0.22)

    # --- нос ---
    nx0, ny0 = X(0, idn["eye_v"] + 0.05, 1.0)
    ntx, nty = X(0, idn["eye_v"] + 0.05 + idn["nose_len"] * 2.6, 1.25)
    nw = A * idn["nose_w"]
    ridge = np.zeros((n, n), np.float32)
    cv2.line(ridge, (int(nx0), int(ny0)), (int(ntx), int(nty - nw * 0.3)), 1.0, max(2, int(nw * 0.55)))
    lighten(ridge, 0.16)
    side = np.zeros((n, n), np.float32)
    for s in (-1, 1):
        cv2.line(side, (int(nx0 + s * nw * 0.9), int(ny0)), (int(ntx + s * nw * 1.05), int(nty - nw * 0.2)), 1.0, max(2, int(nw * 0.35)))
    darken(side, 0.16)
    nostril = np.zeros((n, n), np.float32)
    for s in (-1, 1):
        cv2.ellipse(nostril, (int(ntx + s * nw * 0.55), int(nty + nw * 0.1)), (int(nw * 0.3), int(nw * 0.18)), 0, 0, 360, 1.0, -1)
    cv2.ellipse(nostril, (int(ntx), int(nty + nw * 0.35)), (int(nw * 0.95), int(nw * 0.25)), 0, 0, 180, 1.0, -1)
    darken(nostril, 0.5)

    # --- рот ---
    mv = idn["mouth_v"] - 0.02 * (expr == 1)
    mw = idn["mouth_w"] * (1.12 if expr == 1 else 1.0)
    cxm, cym = X(0, mv, 1.0)
    curve = {0: 0.0, 1: 0.04, 2: 0.012}[expr]
    left = X(-mw, mv - curve, 0.85); right = X(mw, mv - curve, 0.85)
    lip_col = skin * np.array([0.92, 0.62, 0.62]) * rng.uniform(0.85, 1.05)
    lt = B * idn["lip"] * (1.3 if expr == 2 else 1.0)
    open_h = B * 0.05 if expr == 2 else 0
    up = [left, (cxm - A * mw * 0.45, cym - lt * 1.1 - open_h * 0.1), (cxm, cym - lt * 1.3), (cxm + A * mw * 0.45, cym - lt * 1.1 - open_h * 0.1), right]
    lo = [right, (cxm + A * mw * 0.5, cym + lt * 1.7 + open_h), (cxm, cym + lt * 2.0 + open_h), (cxm - A * mw * 0.5, cym + lt * 1.7 + open_h), left]
    poly(lo, lip_col * 1.05); poly(up, lip_col * 0.92)
    if expr == 2:
        poly([left, (cxm - A * mw * 0.4, cym + open_h * 0.9), (cxm + A * mw * 0.4, cym + open_h * 0.9), right], (50, 15, 20), False)
        poly([(cxm - A * mw * 0.35, cym + lt * 0.3), (cxm + A * mw * 0.35, cym + lt * 0.3), (cxm + A * mw * 0.3, cym + open_h * 0.45), (cxm - A * mw * 0.3, cym + open_h * 0.45)], (235, 230, 224), False)
    cv2.polylines(im, [np.round(np.array([left, (cxm, cym + lt * 0.2 + open_h * 0.4), right], np.float32) * 16).astype(np.int32)], False,
                  rgb2bgr(skin * 0.3), max(1, int(1.8 * k)), cv2.LINE_AA, 4)
    chin_sh = np.zeros((n, n), np.float32)
    cx2, cy2 = X(0, mv + 0.17, 1.0)
    cv2.ellipse(chin_sh, (int(cx2), int(cy2)), (int(A * 0.18), int(B * 0.03)), 0, 0, 180, 1.0, -1)
    darken(chin_sh, 0.16)

    # --- борода, веснушки ---
    bt = idn["beard"]
    if bt != "none":
        bm = np.zeros((n, n), np.float32)
        if bt in ("stubble", "full"):
            lower = ((V > 0.22 + 0.25 * (np.abs(U) ** 2)) & (face_m > 128)).astype(np.float32)
            mouth_hole = np.zeros((n, n), np.float32)
            cv2.ellipse(mouth_hole, (int(cxm), int(cym)), (int(A * mw * 1.05), int(B * 0.045)), 0, 0, 360, 1.0, -1)
            bm = lower * (1 - mouth_hole)
        mu = np.zeros((n, n), np.float32)
        cv2.ellipse(mu, (int(cxm), int(cym - lt * 2.6)), (int(A * mw * 0.95), int(B * 0.028)), 0, 0, 360, 1.0, -1)
        if bt in ("mustache", "full"): bm = np.maximum(bm, mu * 0.95)
        bm = cv2.GaussianBlur(bm, (0, 0), 1.5 * k)
        a = (0.5 if bt == "stubble" else 0.88) * bm * (0.8 + 0.4 * np.clip(rng.rand(n, n) if bt == "stubble" else 1.0, 0, 1))
        im = np.clip(im.astype(np.float32) * (1 - a[..., None]) + (hair[::-1] * 0.9)[None, None, :] * a[..., None], 0, 255).astype(np.uint8)
    if idn["freckle"]:
        fr = np.zeros((n, n), np.float32)
        for _ in range(70):
            u, v = rng.uniform(-0.55, 0.55), rng.uniform(0.0, 0.3)
            px, py = X(u, v)
            cv2.circle(fr, (int(px), int(py)), max(1, int(1.1 * k)), 1.0, -1)
        darken(fr, 0.25)

    # --- волосы спереди (чёлка / линия роста) ---
    if style != "bald":
        hl = idn["hairline"] if style != "buzz" else idn["hairline"] + 0.12
        curve_h = (0.18 + 0.1 * (style == "curly")) * np.abs(U) ** 1.6 + (idn["part"] * U * 0.1 if style == "side" else 0)
        front = ((V < -hl + curve_h) & (face_m > 128)).astype(np.float32)
        if style == "side":
            front = np.maximum(front, ((V < -hl + 0.12 + 0.3 * np.clip(U * np.sign(idn["part"] + 1e-6), -1, 1)) & (face_m > 128)).astype(np.float32) * 0.0)
        front = cv2.GaussianBlur(front, (0, 0), 2.0 * k)
        tex = cv2.GaussianBlur(rng.randn(n, n).astype(np.float32), (0, 0), sigmaX=0.7 * k, sigmaY=5 * k) * 0.9
        hcol = hair[::-1][None, None, :] * (1 + tex[..., None] * 0.35)
        im = np.clip(im.astype(np.float32) * (1 - front[..., None]) + hcol * front[..., None], 0, 255).astype(np.uint8)
        # объём волос сзади тоже получает текстуру
        hb = ((mask > 0) & (face_m < 128)).astype(np.float32)
        # (текстура только для области вне лица, где цвет близок к цвету волос)
        close = (np.abs(im.astype(np.float32) - hair[::-1][None, None, :] * 1.0).sum(-1) < 60 + 120 * (style == "buzz")).astype(np.float32) * hb
        im = np.clip(im.astype(np.float32) * (1 + tex[..., None] * 0.35 * close[..., None]), 0, 255).astype(np.uint8)
        mask[:] = np.maximum(mask, (front * 255).astype(np.uint8))

    # --- очки ---
    if idn["glasses"]:
        for s in (-1, 1):
            ex, ey = X(s * idn["eye_u"], idn["eye_v"], 0.9)
            ew = A * idn["eye_w"] * 1.65
            cv2.ellipse(im, (int(ex * 16), int(ey * 16)), (int(ew * 16), int(ew * 0.8 * 16)), 0, 0, 360, (30, 28, 28), max(3, int(2.4 * k)), cv2.LINE_AA, 4)
        e1 = X(-idn["eye_u"], idn["eye_v"], 0.9); e2 = X(idn["eye_u"], idn["eye_v"], 0.9)
        cv2.line(im, (int(e1[0] + A * idn["eye_w"] * 1.65), int(e1[1])), (int(e2[0] - A * idn["eye_w"] * 1.65), int(e2[1])), (30, 28, 28), max(3, int(2.4 * k)), cv2.LINE_AA)
    return im, mask


def render(pid: int, imp: int) -> np.ndarray:
    """Снимок imp (1..N_IMPRESSIONS) человека pid (1..N_PERSONS): BGR uint8, SIZE×SIZE."""
    idn = _identity(pid)
    rng = np.random.RandomState(pid * 1000 + imp * 31 + 5)
    lv = 0.0 if imp <= 1 else min(1.0, 0.25 + (imp - 2) * 0.09)
    head, m = _render_head(idn, imp, rng)
    n = SIZE * SS
    bg = _bg(rng, n)
    roll = rng.uniform(-9, 9) * lv
    sc = 1.0 + rng.uniform(-0.12, 0.1) * lv
    tx, ty = rng.uniform(-22, 22) * lv * SS, rng.uniform(-18, 18) * lv * SS
    M = cv2.getRotationMatrix2D((n / 2, n / 2), roll, sc)
    M[:, 2] += (tx, ty)
    hw = cv2.warpAffine(head, M, (n, n), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT).astype(np.float32)
    mw = cv2.warpAffine(m, M, (n, n), flags=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    mw = cv2.GaussianBlur(mw, (0, 0), 1.0 * SS)[..., None]
    img = hw * mw + bg[..., ::-1] * (1 - mw)
    # экспозиция, цветовая температура
    gain = 1 + rng.uniform(-0.25, 0.2) * lv
    cont = 1 + rng.uniform(-0.2, 0.25) * lv
    img = (img - 128) * cont + 128 * gain
    wb = 1 + rng.uniform(-0.08, 0.08, 3) * lv
    img = img * wb[None, None, ::-1]
    img = cv2.GaussianBlur(img, (0, 0), (0.6 + 1.6 * lv * rng.rand()) * SS)
    img = cv2.resize(np.clip(img, 0, 255), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    img = img + rng.randn(SIZE, SIZE, 1).astype(np.float32) * (1.5 + 5.0 * lv * rng.rand()) + rng.randn(SIZE, SIZE, 3).astype(np.float32) * 1.2
    return np.clip(img, 0, 255).astype(np.uint8)


def person_name(pid: int) -> str:
    return f"synth_{pid:03d}"


def image_name(pid: int, imp: int) -> str:
    return f"synth_{pid:03d}_{imp:02d}.jpg"
