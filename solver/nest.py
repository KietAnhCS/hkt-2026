"""Fabric nesting solver: raster + FFT (GPU) to propose positions,
vector geometry (shapely) for exact verification and compaction."""
import math, time
import numpy as np
import shapely
import torch, cv2
from PIL import Image, ImageDraw
from shapely.geometry import Polygon, box
from shapely.strtree import STRtree

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def device_name():
    """Human-readable compute device, e.g. 'cuda (NVIDIA GeForce RTX 4050 Laptop GPU)' or 'cpu'."""
    return f"cuda ({torch.cuda.get_device_name(0)})" if DEV.type == "cuda" else "cpu"
GAP = 1.0
import threading
CANCEL = threading.Event()
SAFE = 0.002          # safety margin added to the gap (mm)
DEADLINE = float("inf")   # hard deadline (time.time()); past it every piece-placement loop stops


def expired():
    return time.time() > DEADLINE or CANCEL.is_set()

DEFAULT_CFG = dict(res=3.0, alpha=1.0, beta=0.05, n_uniform=16, max_angles=24,
                   slide=True, topk=24, gamma=0.0, lam=0.05, band=8)


# ---------------------------------------------------------------- geometry
def circle_poly(r, n=64):
    R = r / math.cos(math.pi / n) + 1e-6   # circumscribed -> safe
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.stack([R * np.cos(t), R * np.sin(t)], 1)


class PieceType:
    def __init__(self, spec):
        self.id = spec["id"]; self.q = spec["quantity"]
        self.circle = "radius" in spec
        if self.circle:
            self.orig = None
            self.P = circle_poly(spec["radius"]); self.r = spec["radius"]
            self.G = np.zeros(2)
            self.area = math.pi * spec["radius"] ** 2
        else:
            self.orig = np.array(spec["vertices"], float)
            self.P = self.orig
            pg = Polygon(self.P)
            self.G = np.array(pg.centroid.coords[0])
            self.area = pg.area
        self.hull = Polygon(self.P).convex_hull
        self.centered = self.P - self.G

    def angles(self, cfg):
        if self.circle:
            return [0.0]
        c = np.array(self.hull.exterior.coords)[:-1]
        e = np.roll(c, -1, 0) - c
        ln = np.hypot(e[:, 0], e[:, 1])
        order = np.argsort(-ln)
        angs = []
        for k in order[: cfg["max_angles"] // 2]:
            th = -math.atan2(e[k, 1], e[k, 0])
            angs.append(th % (2 * math.pi))
            angs.append((th + math.pi) % (2 * math.pi))
            angs.append((th + math.pi / 2) % (2 * math.pi))
            angs.append((th - math.pi / 2) % (2 * math.pi))
        for k in range(cfg["n_uniform"]):
            angs.append(2 * math.pi * k / cfg["n_uniform"])
        # deduplicate (< 0.5 degrees)
        angs = sorted(a % (2 * math.pi) for a in angs)
        out = []
        for a in angs:
            if not out or a - out[-1] > math.radians(0.5):
                out.append(a)
        if len(out) > 1 and out[0] + 2 * math.pi - out[-1] < math.radians(0.5):
            out.pop()
        # priority: keep all but cap at max_angles*2
        if len(out) > cfg["max_angles"]:
            idx = np.linspace(0, len(out) - 1, cfg["max_angles"]).astype(int)
            out = [out[i] for i in idx]
        return out

    def rotated(self, th):
        c, s = math.cos(th), math.sin(th)
        R = np.array([[c, -s], [s, c]])
        return self.centered @ R.T


class Layout:
    def __init__(self, L, W):
        self.L, self.W = L, W
        self.polys = []; self.meta = []
        self.tree = None
        self.dirty = False

    def add(self, poly, meta):
        self.polys.append(poly); self.meta.append(meta); self.dirty = True

    def _tree(self):
        if self.dirty or self.tree is None:
            self.arr = None
            if self.polys:
                self.arr = np.empty(len(self.polys), dtype=object); self.arr[:] = self.polys
            self.tree = STRtree(self.arr) if self.polys else None
            self.dirty = False
        return self.tree

    def valid(self, poly, tol=1e-9):
        minx, miny, maxx, maxy = poly.bounds
        if minx < -tol or miny < -tol or maxx > self.L + tol or maxy > self.W + tol:
            return False
        t = self._tree()
        if t is None:
            return True
        # one vectorised C call: any placed piece closer than the required gap?
        return len(t.query(poly, predicate="dwithin", distance=GAP + SAFE)) == 0


    def near_back(self, minx, miny, maxx, maxy, margin):
        """Like near(), but the box only grows towards -x/-y (the sliding directions)."""
        t = self._tree()
        if t is None:
            return np.empty(0, dtype=object)
        m = GAP + SAFE
        return self.arr[t.query(box(minx - m - margin, miny - m - margin, maxx + m, maxy + m))]


def make_poly(V, tx, ty):
    return shapely.polygons(V + np.array([tx, ty]))


# ---------------------------------------------------------------- raster
_BUF = {}      # id(V) -> (V, buffered exterior of V at the origin)
class Raster:
    """Occupancy raster on the GPU. For the piece type currently being placed it keeps, for every
    candidate angle, the full overlap map `corr`, the contact map `C` and the final score map `S`
    (all (R, GY, GX)). Adding a piece only changes them near the new piece, so they are patched
    with a small local FFT instead of being recomputed over the whole sheet."""
    CHUNK = 12

    def __init__(self, L, W, res):
        self.res = res
        self.vx = int(math.ceil(L / res)) + 1
        self.vy = int(math.ceil(W / res)) + 1
        p2 = lambda v: 1 << (int(v) - 1).bit_length()
        self.GX = p2(self.vx); self.GY = p2(self.vy)
        self.occ = np.zeros((self.GY, self.GX), np.uint8)
        self.occ_t = torch.zeros((self.GY, self.GX), dtype=torch.float32, device=DEV)
        self.maxcol = 0
        self.mcache = {}
        self.st = None       # incremental state for one angle set
        self.bd = None       # contact band (dilated occupancy + borders), numpy uint8
        self.border = None

    def add(self, poly, V=None, tx=0.0, ty=0.0):
        """Mark a placed piece. If V (the rotated vertex array the piece was built from, with offset
        tx, ty) is given, the buffered outline is the cached buffer of V translated, so shapely's
        buffer() runs once per (piece type, angle) instead of once per placement."""
        if V is not None:
            ent = _BUF.get(id(V))
            if ent is None:
                b0 = Polygon(V).buffer(GAP + SAFE, 8)
                if b0.geom_type != "Polygon":
                    b0 = max(b0.geoms, key=lambda g: g.area)
                ent = _BUF[id(V)] = (V, np.array(b0.exterior.coords))
            ext = ent[1] + np.array([tx, ty])
        else:
            b = poly.buffer(GAP + SAFE, 8)
            if b.geom_type != "Polygon":
                b = max(b.geoms, key=lambda g: g.area)
            ext = np.array(b.exterior.coords)
        minx, miny = ext.min(0); maxx, maxy = ext.max(0)
        # Draw only inside the piece's bounding box and upload only that block to the GPU
        # (an integer pixel shift gives exactly the same raster as drawing on the whole grid).
        x0 = max(0, int(math.floor(minx / self.res)) - 2); y0 = max(0, int(math.floor(miny / self.res)) - 2)
        x1 = min(self.GX, int(math.ceil(maxx / self.res)) + 3); y1 = min(self.GY, int(math.ceil(maxy / self.res)) + 3)
        old = self.occ[y0:y1, x0:x1].copy()
        im = Image.fromarray(self.occ[y0:y1, x0:x1])
        ImageDraw.Draw(im).polygon([(x / self.res - x0, y / self.res - y0) for x, y in ext],
                                   fill=1, outline=1)
        blk = np.asarray(im)
        self.occ[y0:y1, x0:x1] = blk
        self.occ_t[y0:y1, x0:x1] = torch.from_numpy(blk.astype(np.float32)).to(DEV)
        self.maxcol = max(self.maxcol, int(maxx / self.res) + 2)
        if self.st is not None:
            self._update(y0, y1, x0, x1, blk.astype(np.int8) - old.astype(np.int8))

    def mask(self, V):
        mn = V.min(0)
        W_ = V - mn
        w = int(math.ceil(W_[:, 0].max() / self.res)) + 2
        h = int(math.ceil(W_[:, 1].max() / self.res)) + 2
        im = Image.new("L", (w, h), 0)
        d = ImageDraw.Draw(im)
        pts = [(x / self.res, y / self.res) for x, y in W_]
        d.polygon(pts, fill=1, outline=1)
        return np.asarray(im), mn

    def _masks(self, angles_V):
        key = (id(angles_V), self.res)
        if key not in self.mcache:
            ms = []; info = []
            for V in angles_V:
                m, mn = self.mask(V)
                ms.append(m); info.append((m.shape[1], m.shape[0], mn))
            R = len(angles_V)
            hm = max(m.shape[0] for m in ms); wm = max(m.shape[1] for m in ms)
            arr = np.zeros((R, hm, wm), np.float32)
            for r, m in enumerate(ms):
                arr[r, :m.shape[0], :m.shape[1]] = m
            self.mcache[key] = (torch.from_numpy(arr).to(DEV), info,
                                torch.tensor([i[0] for i in info], device=DEV).view(-1, 1, 1).float(),
                                torch.tensor([i[1] for i in info], device=DEV).view(-1, 1, 1).float(),
                                angles_V)     # keep the list alive so id() is not reused
        return key, self.mcache[key]

    def _build(self, key, ent, cfg):
        small, info, ws, hs, _ = ent
        res = self.res; GY, GX = self.GY, self.GX
        R = small.shape[0]
        lam = cfg.get("lam", 0); k = int(cfg.get("band", 4))
        self.st = None
        if lam > 0:
            if self.border is None or self.bd is None or self.bd_k != k:
                bo = np.zeros_like(self.occ)
                bo[:k, :] = 1; bo[self.vy - k:, :] = 1; bo[:, :k] = 1; bo[:, self.vx - k:] = 1
                self.border = bo; self.bd_k = k
            self.bd = cv2.dilate(self.occ | self.border, np.ones((2 * k + 1, 2 * k + 1), np.uint8))
            band_f = torch.fft.rfft2(torch.from_numpy(self.bd.astype(np.float32)).to(DEV))
        occ_f = torch.fft.rfft2(self.occ_t)
        X = torch.arange(GX, device=DEV).view(1, 1, -1).float()
        Y = torch.arange(GY, device=DEV).view(1, -1, 1).float()
        inf = float("inf")
        A = X * res + cfg["alpha"] * ws * res
        A = torch.where(X <= self.vx - ws, A, torch.full_like(A, inf))
        B = cfg["beta"] * Y * res + cfg["gamma"] * (Y * res + hs * res * 0.5 - 750.0).abs()
        B = torch.where(Y <= self.vy - hs, B, torch.full_like(B, inf))
        corr = torch.empty((R, GY, GX), dtype=torch.float32, device=DEV)
        C = torch.empty((R, GY, GX), dtype=torch.float32, device=DEV) if lam > 0 else None
        S = torch.empty((R, GY, GX), dtype=torch.float32, device=DEV)
        for a in range(0, R, self.CHUNK):
            b = min(R, a + self.CHUNK)
            Fm = torch.conj(torch.fft.rfft2(small[a:b], s=(GY, GX)))
            c = torch.fft.irfft2(occ_f.unsqueeze(0) * Fm, s=(GY, GX)).round_()
            corr[a:b] = c
            s = A[a:b] + B[a:b]
            if lam > 0:
                cc = torch.fft.irfft2(band_f.unsqueeze(0) * Fm, s=(GY, GX)).round_()
                C[a:b] = cc
                s.sub_(cc, alpha=lam * res)
            s.masked_fill_(c >= 0.5, inf)
            S[a:b] = s
            del Fm, c, s
        self.st = dict(key=key, corr=corr, C=C, S=S, A=A, B=B, lam=lam, k=k, small=small)

    def _update(self, y0, y1, x0, x1, dblk):
        st = self.st; lam = st["lam"]; k = st["k"]; small = st["small"]
        res = self.res; GY, GX = self.GY, self.GX
        R, hm, wm = small.shape
        if lam > 0:
            Y0 = max(0, y0 - k); Y1 = min(GY, y1 + k); X0 = max(0, x0 - k); X1 = min(GX, x1 + k)
            ya = max(0, Y0 - k); yb = min(GY, Y1 + k); xa = max(0, X0 - k); xb = min(GX, X1 + k)
            dil = cv2.dilate(self.occ[ya:yb, xa:xb] | self.border[ya:yb, xa:xb],
                             np.ones((2 * k + 1, 2 * k + 1), np.uint8))
            newb = dil[Y0 - ya:Y1 - ya, X0 - xa:X1 - xa]
            dband = newb.astype(np.int8) - self.bd[Y0:Y1, X0:X1].astype(np.int8)
            self.bd[Y0:Y1, X0:X1] = newb
        else:
            Y0, Y1, X0, X1 = y0, y1, x0, x1
        bh, bw = Y1 - Y0, X1 - X0
        PH = -(-(bh + hm) // 8) * 8; PW = -(-(bw + wm) // 8) * 8
        nch = 2 if lam > 0 else 1
        Pn = np.zeros((nch, PH, PW), np.float32)
        Pn[0, hm - 1 + y0 - Y0:hm - 1 + y1 - Y0, wm - 1 + x0 - X0:wm - 1 + x1 - X0] = dblk
        if lam > 0:
            Pn[1, hm - 1:hm - 1 + bh, wm - 1:wm - 1 + bw] = dband
        P = torch.from_numpy(Pn).to(DEV)
        Fm = torch.conj(torch.fft.rfft2(small, s=(PH, PW)))
        out = torch.fft.irfft2(torch.fft.rfft2(P).unsqueeze(1) * Fm.unsqueeze(0), s=(PH, PW))
        gy0 = Y0 - hm + 1; gx0 = X0 - wm + 1
        a_lo = max(0, -gy0); a_hi = min(bh + hm - 1, GY - gy0)
        b_lo = max(0, -gx0); b_hi = min(bw + wm - 1, GX - gx0)
        ys, ye = gy0 + a_lo, gy0 + a_hi; xs, xe = gx0 + b_lo, gx0 + b_hi
        cv = st["corr"][:, ys:ye, xs:xe]
        cv.add_(out[0, :, a_lo:a_hi, b_lo:b_hi]).round_()
        Sp = st["A"][:, :, xs:xe] + st["B"][:, ys:ye, :]
        if lam > 0:
            Cv = st["C"][:, ys:ye, xs:xe]
            Cv.add_(out[1, :, a_lo:a_hi, b_lo:b_hi]).round_()
            Sp.sub_(Cv, alpha=lam * res)
        Sp.masked_fill_(cv >= 0.5, float("inf"))
        st["S"][:, ys:ye, xs:xe] = Sp

    def candidates(self, ptype, cfg, angles_V):
        """Return a list of the best (score, angle_idx, x, y) for each angle."""
        key, ent = self._masks(angles_V)
        if self.st is None or self.st["key"] != key:
            self._build(key, ent, cfg)
        info = ent[1]
        S = self.st["S"]
        R = S.shape[0]
        mv, mi = S.view(R, -1).min(1)
        mv = mv.cpu().numpy(); mi = mi.cpu().numpy()
        out = []
        for r in range(R):
            if np.isfinite(mv[r]):
                y, x = divmod(int(mi[r]), self.GX)
                out.append((float(mv[r]), r, x, y))
        out.sort()
        return out, info


# ---------------------------------------------------------------- solver
SLIDE_ROUNDS = 2     # 8-ary refinement rounds (2 -> 64-fold bisection, ~0.12 mm)
SLIDE_PASSES = 2     # left/down repeats
SLIDE_MOVE_MIN = 1.0  # stop repeating when a pass moved <= this (mm)


def slide(layout, V, tx, ty, res, step_cap):
    """Compact left then down using exact geometry. The validity tests along a line are evaluated
    in batches (a few vectorised shapely calls) instead of one Python-level call per probe; the
    search is the same: probe step_cap..4*step_cap, then a 512-fold bisection of the last interval
    (as 3 rounds of 8-ary search)."""
    Vb = V + np.array([tx, ty]); mn = Vb.min(0); mx = Vb.max(0)
    nb = layout.near_back(mn[0], mn[1], mx[0], mx[1], 16 * step_cap)   # only these can be touched while sliding
    L, W, tol, need = layout.L, layout.W, 1e-9, GAP + SAFE
    k8 = np.arange(1, 8)
    probe = step_cap * np.arange(1, 5)

    def ok_many(ts, dx, dy):
        """validity of V shifted to (tx + dx*t, ty + dy*t) for every t in ts"""
        Vk = V[None] + np.stack([tx + dx * ts, ty + dy * ts], 1)[:, None, :]
        good = ((Vk[:, :, 0].min(1) >= -tol) & (Vk[:, :, 1].min(1) >= -tol)
                & (Vk[:, :, 0].max(1) <= L + tol) & (Vk[:, :, 1].max(1) <= W + tol))
        if len(nb) and good.any():
            idx = np.nonzero(good)[0]
            Vg = Vk[idx]
            bad = shapely.dwithin(shapely.polygons(Vg)[:, None], nb[None, :], need).any(1)
            good[idx[bad]] = False
        return good

    def lead(g):                 # number of leading True values
        return int(np.argmin(g)) if not g.all() else len(g)

    for _ in range(SLIDE_PASSES):
        moved = 0.0
        for dx, dy in ((-1, 0), (0, -1)):
            # adaptive probe: one polygon at step_cap first (a candidate that already touches its
            # neighbours is blocked here), the 3 further probes only if that one was free
            if ok_many(probe[:1], dx, dy)[0]:
                j = 1 + lead(ok_many(probe[1:], dx, dy))
            else:
                j = 0
            lo = j * step_cap; hi = lo + step_cap
            for _ in range(SLIDE_ROUNDS):
                w = (hi - lo) / 8
                j = lead(ok_many(lo + w * k8, dx, dy))
                hi = lo + (j + 1) * w; lo = lo + j * w
            if lo > 0.05:
                tx += dx * lo; ty += dy * lo; moved += lo
        if moved <= SLIDE_MOVE_MIN:
            break
    return tx, ty


def try_place(layout, ras, pt, cfg, ang_cache):
    angs, Vs = ang_cache[pt.id]
    cands, info = ras.candidates(pt, cfg, Vs)
    res = ras.res
    for sc, r, x, y in cands[: cfg["topk"]]:
        if expired():
            return None
        V = Vs[r]
        mn = info[r][2]
        tx, ty = x * res - mn[0], y * res - mn[1]
        poly = make_poly(V, tx, ty)
        if not layout.valid(poly):
            # try a small push
            fixed = False
            for dx, dy in ((res, 0), (0, res), (0, -res), (res, res), (res, -res), (2 * res, 0), (0, 2 * res)):
                if layout.valid(make_poly(V, tx + dx, ty + dy)):
                    tx += dx; ty += dy; fixed = True; break
            if not fixed:
                continue
        if cfg["slide"]:
            tx, ty = slide(layout, V, tx, ty, res, 2.5 * res)
        return angs[r], V, tx, ty
    return None


_FINE = {}


def fine_retry(layout, ras, pt, cfg):
    """On failure: retry with a denser angle set (every 5 degrees) and no topk limit."""
    if pt.circle:
        return None
    key = (pt.id, pt.centered.tobytes())
    if key not in _FINE:
        angs = [math.radians(a) for a in range(0, 360, 5)]
        extra = pt.angles({**cfg, "n_uniform": 0, "max_angles": 48})
        angs = sorted(set(angs + extra))
        Vs = [pt.rotated(a) for a in angs]
        half = (len(angs) + 1) // 2
        _FINE[key] = [(angs[i:i + half], Vs[i:i + half]) for i in range(0, len(angs), half)]
    cfg2 = {**cfg, "topk": 60}
    best = None
    for sub_a, sub_V in _FINE[key]:
        if expired():
            return None
        cache = {pt.id: (sub_a, sub_V)}
        r = try_place(layout, ras, pt, cfg2, cache)
        if r is not None:
            # pick the position with the smallest right x-coordinate
            xr = (r[1] + np.array([r[2], r[3]]))[:, 0].max()
            if best is None or xr < best[0]:
                best = (xr, r)
    return best[1] if best else None


def place_target(inp, cfg, n, time_limit, t0, types=None, ang_cache=None, partial=None):
    """Try to place exactly n sets, globally in cfg['gorder'] order. Return placed, or None on failure.
    If time runs out and `partial` is a list, the pieces placed so far are appended to it first."""
    L, W = inp["L"], inp["W"]
    layout = Layout(L, W); ras = Raster(L, W, cfg["res"])
    items = []
    for ti, t in enumerate(types):
        for s in range(n):
            for c in range(t.q):
                items.append((ti, s))
    go = cfg.get("gorder", "area")
    rng = np.random.default_rng(cfg.get("seed", 0))
    if go == "area":
        key = lambda it: (-types[it[0]].area, it[1])
    elif go == "hull":
        key = lambda it: (-types[it[0]].hull.area, it[1])
    else:                                   # "rand"
        jit = {ti: rng.uniform(0.7, 1.3) for ti in range(len(types))}
        key = lambda it: (-types[it[0]].area * jit[it[0]], it[1])
    items.sort(key=key)
    placed = []
    for ti, s in items:
        if time.time() - t0 > time_limit or expired():
            if partial is not None:
                partial.extend(placed)
            return None
        r = try_place(layout, ras, types[ti], cfg, ang_cache)
        if r is None and cfg.get("fallback", True):
            r = fine_retry(layout, ras, types[ti], cfg)
        if r is None:
            return None
        th, V, tx, ty = r
        poly = make_poly(V, tx, ty)
        layout.add(poly, (s, ti)); ras.add(poly, V, tx, ty)
        placed.append((ti, V + np.array([tx, ty])))
    return placed


def format_out(types, placed_by_type):
    out = []
    for ti, lst in placed_by_type.items():
        t = types[ti]
        for sid, V in lst:
            if t.circle:
                c = V.mean(0)
                out.append({"set_id": sid, "piece_id": t.id, "center": [float(c[0]), float(c[1])]})
            else:
                out.append({"set_id": sid, "piece_id": t.id, "vertices": [[float(a), float(b)] for a, b in V]})
    return {"placements": out}


def _assemble(types, best):
    counters = {}; byt = {}
    for ti, V in best:       # k-th copy of each type -> set (k // q)
        c = counters.get(ti, 0); counters[ti] = c + 1
        byt.setdefault(ti, []).append((c // types[ti].q + 1, V))
    return format_out(types, byt)
