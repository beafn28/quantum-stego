import numpy as np

def ws(x):
    x = x.astype(np.float64)
    c = x[1:-1, 1:-1]
    F = (x[:-2, 1:-1] + x[2:, 1:-1] + x[1:-1, :-2] + x[1:-1, 2:]) / 4.0
    nb = np.stack([x[:-2, 1:-1], x[2:, 1:-1], x[1:-1, :-2], x[1:-1, 2:]])
    var = nb.var(axis=0)
    w = 1.0 / (5.0 + var); w /= w.sum()
    cbar = c + 1 - 2 * (c % 2)
    return float(2 * np.sum(w * (c - cbar) * (c - F)))

def _spa_pairs(u, v):
    u = u.astype(np.int64).ravel(); v = v.astype(np.int64).ravel()
    X = np.sum(((v % 2 == 0) & (u < v)) | ((v % 2 == 1) & (u > v)))
    Y = np.sum(((v % 2 == 0) & (u > v)) | ((v % 2 == 1) & (u < v)))
    Z = np.sum(u == v)
    W = np.sum((u // 2 == v // 2) & (u != v))
    return X, Y, Z, W

def spa(x):
    X1, Y1, Z1, W1 = _spa_pairs(x[:, :-1], x[:, 1:])
    X2, Y2, Z2, W2 = _spa_pairs(x[:-1, :], x[1:, :])
    X, Y, Z, W = X1 + X2, Y1 + Y2, Z1 + Z2, W1 + W2
    P = X + Y + Z
    a = (W + Z) / 2.0; b = 2.0 * X - P; c = Y - X
    if a == 0:
        return float(-c / b) if b else 0.0
    disc = b * b - 4 * a * c
    if disc < 0:
        return float(-b / (2 * a))
    r1 = (-b + np.sqrt(disc)) / (2 * a); r2 = (-b - np.sqrt(disc)) / (2 * a)
    return float(min(r1, r2))

def _rs_counts(x, mask):
    h, w = x.shape; w4 = w - w % 4
    g = x[:, :w4].astype(np.int64).reshape(h, -1, 4)
    def f(gr):
        return np.abs(np.diff(gr, axis=-1)).sum(-1)
    def F1(gr):
        return gr ^ 1
    def Fm1(gr):
        return ((gr + 1) ^ 1) - 1
    base = f(g)
    m = np.array(mask, bool)
    gp = g.copy(); gp[..., m] = F1(g[..., m])
    gn = g.copy(); gn[..., m] = Fm1(g[..., m])
    fp, fn = f(gp), f(gn)
    N = base.size
    return (np.sum(fp > base) / N, np.sum(fp < base) / N, np.sum(fn > base) / N, np.sum(fn < base) / N)

def rs(x, mask=(0, 1, 1, 0)):
    Rm, Sm, Rmm, Smm = _rs_counts(x, mask)
    xf = x ^ 1
    Rm1, Sm1, Rmm1, Smm1 = _rs_counts(xf, mask)
    d0 = Rm - Sm; dm0 = Rmm - Smm; d1 = Rm1 - Sm1; dm1 = Rmm1 - Smm1
    a = 2 * (d1 + d0); b = dm0 - dm1 - d1 - 3 * d0; c = d0 - dm0
    if a == 0:
        z = -c / b if b else 0.0
    else:
        disc = b * b - 4 * a * c
        if disc < 0:
            disc = 0.0
        r1 = (-b + np.sqrt(disc)) / (2 * a); r2 = (-b - np.sqrt(disc)) / (2 * a)
        z = r1 if abs(r1) < abs(r2) else r2
    return float(z / (z - 0.5)) if z != 0.5 else 1.0

DETECTORS = {"WS": ws, "SPA": spa, "RS": rs}

def embed(x, bits, key, mode="lsbr"):
    flat = x.astype(np.int16).ravel().copy()
    rng = np.random.default_rng(int.from_bytes(key, "big"))
    pos = rng.choice(flat.size, size=len(bits), replace=False)
    if mode == "lsbr":
        flat[pos] = (flat[pos] & ~1) | bits
    else:
        need = (flat[pos] & 1) != bits
        step = rng.choice([-1, 1], size=len(bits))
        v = flat[pos]
        step = np.where(v == 0, 1, np.where(v == 255, -1, step))
        flat[pos] = np.where(need, v + step, v)
    return flat.reshape(x.shape).astype(np.uint8), pos

def extract(x, nbits, key):
    flat = x.ravel()
    rng = np.random.default_rng(int.from_bytes(key, "big"))
    pos = rng.choice(flat.size, size=nbits, replace=False)
    return (flat[pos] & 1).astype(np.uint8)
