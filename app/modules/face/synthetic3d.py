"""Синтетические лица, версия 2: параметрическая 3D-голова с настоящим освещением (стиль «глиняный манекен»).

Для каждого человека (pid) строится поверхность головы: эллипсоид, к которому добавлены нос, губы, брови, глазницы, скулы, подбородок,
уши, причёска, борода, очки (смещения гауссианами вдоль нормали). Поверхность - облако точек с нормалями; точки поворачиваются
(поворот/наклон/крен головы), освещаются (диффузный свет с «мягким» краем, заполняющий свет, блик), кладутся в z-буфер и сглаживаются
(затенение углублений по карте глубины). Реальные люди, сканы и чужие данные не используются; (pid, imp) всегда даёт один и тот же снимок."""
from __future__ import annotations

import math

import cv2
import numpy as np

SIZE = 300
BUF = 450            # внутренний размер рендера, затем уменьшается до SIZE
PX = 150.0           # пикселей на единицу длины (высота головы 2 единицы) в буфере BUF
N_PERSONS = 50
N_IMPRESSIONS = 10
STYLE = "clay"       # "clay" - серая глина как на образце; "skin" - оттенки кожи

_SKIN = [(236, 200, 176), (224, 180, 150), (205, 154, 118), (178, 124, 86), (140, 94, 64), (104, 70, 48)]
_HAIR = [(24, 20, 18), (48, 34, 24), (84, 58, 36), (128, 92, 52), (176, 142, 90), (120, 52, 30), (150, 150, 150)]
_IRIS = [(60, 40, 24), (96, 70, 40), (84, 96, 120), (90, 110, 80), (70, 70, 70)]  # RGB


def _sm(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def _g(x, y, cx, cy, sx, sy):
    return np.exp(-0.5 * (((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2))


def _identity(pid: int) -> dict:
    r = np.random.RandomState(9100 + pid * 29)
    u = r.uniform
    style = ["bald", "short", "short", "buzz", "long", "short", "buzz"][r.randint(7)]
    skin = np.array(_SKIN[r.randint(len(_SKIN))], np.float32) / 255
    if STYLE == "clay":
        skin = np.full(3, u(0.55, 0.72), np.float32)
    return {
        "A": u(0.72, 0.86), "C": u(0.86, 1.0), "jaw": u(0.12, 0.40), "chin": u(0.04, 0.10), "fore": u(0.0, 0.05),
        "ex": u(0.30, 0.40), "ey": u(-0.16, -0.08), "ew": u(0.085, 0.115), "eh": u(0.030, 0.046), "tilt": u(-0.02, 0.07),
        "sock": u(0.04, 0.09), "brow_a": u(0.03, 0.07), "brow_dy": u(0.10, 0.16), "brow_t": u(0.016, 0.030), "brow_arch": u(0.0, 0.05),
        "nose_l": u(0.36, 0.50), "nose_w": u(0.075, 0.115), "nose_a": u(0.17, 0.26), "tip": u(0.03, 0.08), "bridge": u(0.05, 0.11),
        "my": u(0.50, 0.60), "mw": u(0.15, 0.22), "lip_u": u(0.025, 0.05), "lip_l": u(0.04, 0.07),
        "cheek": u(0.03, 0.08), "ear": u(0.85, 1.25), "skin": skin, "style": style, "hl": u(0.0, 0.18),
        "hair": np.array(_HAIR[r.randint(len(_HAIR))], np.float32) / 255 * u(0.8, 1.15),
        "iris": np.array(_IRIS[r.randint(len(_IRIS))], np.float32) / 255,
        "beard": ["none", "none", "none", "stubble", "full", "must"][r.randint(6)], "glasses": r.rand() < 0.2,
        "neck": u(0.30, 0.40),
    }


def _head(idn: dict, smile: float, brow_up: float):
    """Облако точек головы: P (N,3), нормали, альбедо (N,3), метка «блестящего» (глаза)."""
    nphi, nlam = 760, 900
    phi = np.linspace(-math.pi / 2 + 0.004, math.pi / 2 - 0.004, nphi)
    lam = np.linspace(-2.15, 2.15, nlam)
    PH, LA = np.meshgrid(phi, lam, indexing="ij")
    A, C, jaw = idn["A"], idn["C"], idn["jaw"]
    cp = np.cos(PH)
    x, y, z = A * cp * np.sin(LA), np.sin(PH), C * cp * np.cos(LA)
    n0 = np.stack([x / A ** 2, y, z / C ** 2], -1)
    n0 /= np.linalg.norm(n0, axis=-1, keepdims=True)
    yy = np.clip(y, 0, 1)
    x = x * (1 - jaw * yy ** 1.6)
    z = z * (1 - 0.35 * jaw * yy ** 1.6)
    d = np.zeros_like(x)
    alb = np.ones(x.shape + (3,), np.float32) * idn["skin"]
    sh = np.zeros_like(x)  # блеск

    fx, fy, fz = x.ravel(), y.ravel(), z.ravel()
    sel = np.where(fz > 0.05)[0]
    xs, ys, zs = fx[sel], fy[sel], fz[sel]
    w = _sm(0.05, 0.4, zs / C)
    ax = np.abs(xs)
    dd = np.zeros_like(xs)
    al = np.ones((len(xs), 3), np.float32)

    ex, ey, ew, eh = idn["ex"], idn["ey"], idn["ew"], idn["eh"]
    # лоб, надбровные дуги, глазницы
    dd += idn["fore"] * _g(xs, ys, 0, -0.55, 0.45, 0.22)
    for s in (-1, 1):
        cx = s * ex
        by = ey - idn["brow_dy"] - brow_up
        dd += idn["brow_a"] * _g(xs, ys, cx, by + 0.02, 0.15, 0.045)
        dd -= idn["sock"] * _g(xs, ys, cx, ey, 0.14, 0.085)
        dd += 0.045 * _g(xs, ys, cx, ey, ew * 0.95, eh * 1.1)  # глазное яблоко
        dd += 0.02 * _g(xs, ys, cx, ey - eh * 1.5, ew * 0.9, 0.02) + 0.015 * _g(xs, ys, cx, ey + eh * 1.6, ew * 0.8, 0.02)  # веки
        # глаз: склера, радужка, зрачок, линия ресниц
        yc = ey - idn["tilt"] * (ax - ex)
        e = ((xs - cx) / ew) ** 2 + ((ys - yc) / eh) ** 2
        lid = (e > 0.95) & (e < 1.7)
        al[lid] *= 0.42
        eye = e <= 0.95
        sc = idn["skin"] * 0 + 0.92 if STYLE == "clay" else np.array([0.93, 0.92, 0.90], np.float32)
        al[eye] = sc
        ir = eh * 0.98
        r2 = (xs - cx) ** 2 + (ys - yc) ** 2
        iris = eye & (r2 < ir * ir)
        al[iris] = idn["iris"] * (0.55 if STYLE == "clay" else 1.0)
        al[eye & (r2 < (ir * 0.45) ** 2)] = 0.03
        # бровь
        bcy = by + idn["brow_arch"] * (1 - ((ax - ex) / 0.17) ** 2).clip(-1, 1) * -1 * 0 - idn["brow_arch"] * (1 - ((ax - ex * 0.9) / 0.19) ** 2).clip(0, 1)
        brow = (np.abs(ys - bcy) < idn["brow_t"]) & (np.abs(xs - cx) < 0.17) & (np.sign(xs) == s)
        bw = _sm(idn["brow_t"], idn["brow_t"] * 0.5, np.abs(ys - bcy))
        hb = idn["hair"] * 0.7 + 0.1
        al[brow] = al[brow] * (1 - 0.8 * bw[brow, None]) + hb * 0.8 * bw[brow, None]
    # нос
    ny0 = ey + 0.01
    L = idn["nose_l"]
    tip = ny0 + L
    for t in np.linspace(0, 1, 7):
        yc = ny0 + t * L * 0.85
        dd += (idn["bridge"] + (idn["nose_a"] - idn["bridge"]) * t ** 1.5) * 0.35 * _g(xs, ys, 0, yc, 0.035 + 0.035 * t, 0.07)
    dd += idn["nose_a"] * 0.62 * _g(xs, ys, 0, tip - 0.03, idn["nose_w"] * 0.55, 0.065) + idn["tip"] * _g(xs, ys, 0, tip, 0.045, 0.04)
    for s in (-1, 1):
        dd += 0.075 * _g(xs, ys, s * idn["nose_w"], tip - 0.01, 0.042, 0.04)
        dd -= 0.035 * _g(xs, ys, s * idn["nose_w"] * 0.5, tip + 0.035, 0.022, 0.014)
        al *= (1 - 0.55 * _g(xs, ys, s * idn["nose_w"] * 0.5, tip + 0.035, 0.022, 0.014))[:, None]
    # рот (улыбка поднимает уголки)
    my, mw = idn["my"], idn["mw"] * (1 + 0.15 * smile)
    cm = my - smile * 0.06 * np.clip((xs / mw) ** 2, 0, 1.6)
    dd += idn["lip_u"] * _g(xs, ys, 0, cm - 0.028, mw * 0.55, 0.026) + idn["lip_l"] * _g(xs, ys, 0, cm + 0.035, mw * 0.55, 0.034)
    dd -= 0.04 * np.exp(-0.5 * (((xs) / (mw * 0.95)) ** 2 + ((ys - cm) / 0.011) ** 2))
    line = np.exp(-0.5 * (((xs) / (mw * 1.0)) ** 2 + ((ys - cm) / 0.011) ** 2))
    lips = _g(xs, ys, 0, cm + 0.005, mw * 0.8, 0.065)
    al *= (1 - 0.2 * lips - 0.55 * line)[:, None]
    # скулы, щёки, подбородок
    for s in (-1, 1):
        dd += idn["cheek"] * _g(xs, ys, s * 0.50 * A, 0.12, 0.17, 0.14)
    dd += idn["chin"] * _g(xs, ys, 0, 0.90, 0.20, 0.10) - 0.03 * _g(xs, ys, 0, my + 0.13, 0.15, 0.03)
    dd *= w
    fd = d.ravel()
    fd[sel] = dd
    falb = alb.reshape(-1, 3)
    falb[sel] = al * idn["skin"]
    # уши (в плоскости yz на боках)
    side = np.where(np.abs(fx) > 0.55 * A)[0]
    sx_, sy_, sz_ = fx[side], fy[side], fz[side]
    eard = np.zeros(len(side))
    for s in (-1, 1):
        eard += 0.16 * idn["ear"] * _g(sy_, sz_, 0.02, -0.12, 0.16 * idn["ear"], 0.085 * idn["ear"]) * _sm(0.55, 0.92, s * sx_ / A) * (s * sx_ > 0)
    fd[side] += eard
    # причёска
    yfull, zfull = y, z
    hl = -(0.46 + 0.5 * idn["hl"]) + 0.55 * (x / A) ** 2
    st = idn["style"]
    if st != "bald":
        hair_m = _sm(0.0, 0.05, hl - yfull)
        back = _sm(0.15, -0.1, zfull) * _sm(0.95, 0.25, yfull)  # затылок
        hair_m = np.maximum(hair_m, back)
        if st == "long":
            sidehair = _sm(0.9, 0.5, yfull) * _sm(0.45, 0.62, np.abs(x) / A) * _sm(0.45, -0.1, zfull) * 0 + _sm(1.0, 0.7, yfull) * _sm(0.2, -0.2, zfull)
            hair_m = np.maximum(hair_m, sidehair)
            hair_m = np.maximum(hair_m, _sm(0.62, 0.78, np.abs(x) / A) * _sm(0.95, 0.4, yfull) * _sm(0.9, 0.0, -zfull + 0.6))
        amp = {"short": 0.06, "buzz": 0.018, "long": 0.10}[st]
        d += amp * hair_m * (1 + 0.15 * np.sin(23 * LA + 5 * np.sin(11 * y)))
        strand = 0.82 + 0.18 * np.sin(70 * LA + 6 * np.sin(13 * PH))
        alb = alb * (1 - hair_m[..., None]) + (idn["hair"] * strand[..., None] * (0.5 if st == "buzz" else 1.0)) * hair_m[..., None]
        sh = np.maximum(sh, 0)
    # борода
    if idn["beard"] != "none":
        fbm = np.zeros(len(xs))
        if idn["beard"] in ("stubble", "full"):
            fbm = _sm(my - 0.12, my - 0.05, ys + 0.5 * (xs / A) ** 2) * _sm(0.35, 0.2, np.abs(xs) / A * 0 + (xs / A) ** 2 * 0) * (1 - _g(xs, ys, 0, my, mw * 1.0, 0.045))
            fbm *= _sm(0.1, 0.35, zs / C)
        if idn["beard"] in ("must", "full"):
            fbm = np.maximum(fbm, _g(xs, ys, 0, tip + 0.08, mw * 0.9, 0.032) * 1.2)
        fbm = np.clip(fbm, 0, 1)
        gi = sel
        bamp = 0.5 if idn["beard"] == "stubble" else 0.9
        fd[gi] += 0.022 * fbm * (idn["beard"] != "stubble")
        bm = fbm * bamp
        falb[gi] = falb[gi] * (1 - bm[:, None]) + (idn["hair"] * (0.8 + 0.2 * np.sin(120 * xs))[:, None]) * bm[:, None]
    # очки
    if idn["glasses"]:
        gl = np.zeros(len(xs))
        for s in (-1, 1):
            r = np.sqrt(((xs - s * ex) / 1.0) ** 2 + ((ys - ey) / 0.8) ** 2)
            ring = np.exp(-0.5 * ((r - 0.16) / 0.009) ** 2)
            gl = np.maximum(gl, ring)
        gl = np.maximum(gl, _g(xs, ys, 0, ey - 0.005, 0.07, 0.012) * 0.9)
        fd[sel] += 0.05 * gl
        falb[sel] = falb[sel] * (1 - gl[:, None]) + 0.07 * gl[:, None]
    d = fd.reshape(x.shape)
    alb = falb.reshape(x.shape + (3,))
    P = np.stack([x, y, z], -1) + n0 * d[..., None]
    # нормали по сетке
    dl = np.gradient(P, axis=1)
    dp = np.gradient(P, axis=0)
    N = np.cross(dl, dp)
    N /= np.linalg.norm(N, axis=-1, keepdims=True) + 1e-9
    ok = (N * n0).sum(-1) > 0
    N = np.where(ok[..., None], N, -N)
    return P.reshape(-1, 3), N.reshape(-1, 3), alb.reshape(-1, 3)


def _neck_torso(idn: dict):
    r = np.random.RandomState(1)
    a = np.linspace(-2.3, 2.3, 280)
    yv = np.linspace(0.55, 1.7, 160)
    AA, YY = np.meshgrid(a, yv)
    rad = idn["neck"] * (1 + 0.25 * _sm(1.1, 1.7, YY))
    P = np.stack([rad * np.sin(AA) * 1.0, YY, rad * np.cos(AA) * 0.85 - 0.05], -1)
    N = np.stack([np.sin(AA), np.zeros_like(AA), np.cos(AA)], -1)
    alb = np.ones(P.shape, np.float32) * idn["skin"] * 0.92
    nk = (P.reshape(-1, 3), N.reshape(-1, 3), alb.reshape(-1, 3))
    ph = np.linspace(-1.2, 0.2, 80)
    lm = np.linspace(-2.3, 2.3, 360)
    PH, LA = np.meshgrid(ph, lm, indexing="ij")
    RX, RY, RZ = 1.7 * idn["A"] + 0.2, 0.62, 0.8
    sx, sy, sz = RX * np.cos(PH) * np.sin(LA), 2.05 + RY * np.sin(PH), RZ * np.cos(PH) * np.cos(LA) - 0.1
    Ns = np.stack([sx / RX ** 2, (sy - 2.05) / RY ** 2, (sz + 0.1) / RZ ** 2], -1)
    Ns /= np.linalg.norm(Ns, axis=-1, keepdims=True)
    cl = np.ones(sx.shape + (3,), np.float32) * (idn["skin"] * 0.6 if STYLE == "clay" else np.array([0.25, 0.3, 0.4]))
    ts = (np.stack([sx, sy, sz], -1).reshape(-1, 3), Ns.reshape(-1, 3), cl.reshape(-1, 3))
    return nk, ts


def _rot(yaw, pitch, roll):
    cy, sy, cp, sp, cr, sr = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch), math.cos(roll), math.sin(roll)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return Rz @ Rx @ Ry


def _splat(sets, W, H, cx, cy, scale):
    """sets: [(P, N, color)] уже в системе камеры. Возвращает карты цвета, глубины и маску."""
    px = np.concatenate([P[:, 0] for P, _, _ in sets]) * scale + cx
    py = np.concatenate([P[:, 1] for P, _, _ in sets]) * scale + cy
    pz = np.concatenate([P[:, 2] for P, _, _ in sets])
    col = np.concatenate([c for _, _, c in sets])
    ix, iy = np.floor(px).astype(np.int64), np.floor(py).astype(np.int64)
    ok = (ix >= 0) & (ix < W - 1) & (iy >= 0) & (iy < H - 1)
    ix, iy, pz, col = ix[ok], iy[ok], pz[ok], col[ok]
    order = np.argsort(pz)
    ix, iy, pz, col = ix[order], iy[order], pz[order], col[order]
    cbuf = np.zeros((H * W, 3), np.float32)
    zbuf = np.full(H * W, -9.0, np.float32)
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        idx = (iy + dy) * W + ix + dx
        cbuf[idx] = col
        zbuf[idx] = pz
    return cbuf.reshape(H, W, 3), zbuf.reshape(H, W), (zbuf > -8).reshape(H, W)


def _shade(P, N, alb, R, key, fill, rim, spec_k):
    Pr, Nr = P @ R.T, N @ R.T
    v = np.array([0, 0, 1.0])
    vis = Nr @ v > -0.15
    d1 = np.clip((Nr @ key + 0.25) / 1.25, 0, 1)
    d2 = np.clip((Nr @ fill + 0.25) / 1.25, 0, 1)
    Hh = key + v
    Hh /= np.linalg.norm(Hh)
    sp = np.clip(Nr @ Hh, 0, 1) ** 28 * spec_k
    d3 = np.clip(Nr @ rim, 0, 1) ** 2
    lum = 0.20 + 0.82 * d1 + 0.22 * d2 + 0.18 * d3
    col = alb * lum[:, None] + sp[:, None]
    return Pr[vis], Nr[vis], col[vis]


def _bg(rng, n):
    base = rng.uniform(8, 120)
    g = np.linspace(0, 1, n, dtype=np.float32)
    ang = rng.uniform(0, math.pi)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) / n
    t = (xx * math.cos(ang) + yy * math.sin(ang))
    tint = rng.uniform(-14, 14, 3)
    bg = base + 40 * t[..., None] * rng.uniform(0, 1) + tint
    bg = bg + cv2.GaussianBlur(rng.randn(n, n).astype(np.float32), (0, 0), n / 20)[..., None] * 8
    return np.clip(bg, 0, 255)


_CACHE: dict = {}


def render(pid: int, imp: int) -> np.ndarray:
    """Снимок imp (1..N_IMPRESSIONS) человека pid (1..N_PERSONS): BGR uint8, SIZE x SIZE."""
    idn = _identity(pid)
    rng = np.random.RandomState(pid * 1000 + imp * 37 + 11)
    lv = 0.0 if imp <= 1 else min(1.0, 0.25 + (imp - 2) * 0.09)
    smile = 0.0 if imp <= 1 else float(rng.choice([0, 0, 0.6, 1.0]))
    brow_up = float(rng.uniform(0, 0.025) * lv)
    P, N, alb = _head(idn, smile, brow_up)
    nk, ts = _neck_torso(idn)
    yaw = math.radians(rng.uniform(-28, 28) * lv * (0.4 + 0.6 * rng.rand()))
    pitch = math.radians(rng.uniform(-12, 12) * lv)
    roll = math.radians(rng.uniform(-8, 8) * lv)
    R = _rot(yaw, pitch, roll)
    Rt = _rot(yaw * 0.3, 0, roll * 0.3)
    az = rng.uniform(-1.0, 1.0) * lv + 0.35
    el = rng.uniform(-0.2, 0.7) * lv + 0.35
    key = np.array([math.sin(az) * math.cos(el), -math.sin(el), math.cos(az) * math.cos(el)])
    key /= np.linalg.norm(key)
    fill = np.array([-key[0], 0.1, 0.8])
    fill /= np.linalg.norm(fill)
    rim = np.array([-math.copysign(0.7, key[0] or 1), -0.2, -0.6])
    rim /= np.linalg.norm(rim)
    sk = 0.10 if STYLE == "clay" else 0.07
    sets = [_shade(P, N, alb, R, key, fill, rim, sk), _shade(*nk, Rt, key, fill, rim, 0.04), _shade(*ts, Rt, key, fill, rim, 0.02)]
    sc = PX * (1 + rng.uniform(-0.1, 0.08) * lv)
    cx = BUF / 2 + rng.uniform(-18, 18) * lv
    cy = BUF * 0.45 + rng.uniform(-14, 14) * lv
    cbuf, zbuf, mask = _splat(sets, BUF, BUF, cx, cy, sc)
    m8 = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    # затенение углублений по карте глубины
    zf = np.where(mask, zbuf, 0).astype(np.float32)
    mf = mask.astype(np.float32)
    s = 9
    bz = cv2.GaussianBlur(zf, (0, 0), s) / np.maximum(cv2.GaussianBlur(mf, (0, 0), s), 1e-3)
    ao = np.clip((bz - zbuf) * 2.6, 0, 0.55) * mask
    cbuf = cbuf * (1 - ao[..., None])
    # закрыть оставшиеся дырки: размытие цвета по маске
    cb = cv2.GaussianBlur(cbuf, (0, 0), 0.8)
    mb = cv2.GaussianBlur(mf, (0, 0), 0.8)
    face = np.where(mask[..., None], cbuf, cb / np.maximum(mb[..., None], 1e-3))
    alpha = cv2.GaussianBlur(m8.astype(np.float32), (0, 0), 0.7)[..., None]
    bg = _bg(rng, BUF)
    gain = 1 + rng.uniform(-0.25, 0.2) * lv
    rgb = np.clip(face, 0, 1.4)[..., ::1] * 255 * gain
    img = rgb * alpha + bg * (1 - alpha)
    img = cv2.GaussianBlur(img, (0, 0), 0.5 + 1.1 * lv * rng.rand())
    img = cv2.resize(np.clip(img, 0, 255), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    img = img + rng.randn(SIZE, SIZE, 1).astype(np.float32) * (1.0 + 4.0 * lv * rng.rand())
    return np.clip(img[..., ::-1], 0, 255).astype(np.uint8)  # RGB -> BGR


def person_name(pid: int) -> str:
    return f"synth_{pid:03d}"


def image_name(pid: int, imp: int) -> str:
    return f"synth_{pid:03d}_{imp:02d}.jpg"
