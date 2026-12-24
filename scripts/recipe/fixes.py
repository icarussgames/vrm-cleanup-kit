"""Mesh/weight corrections shared by the Blender engine and the VRM/GLB patcher.

NumPy only (no bpy, no scipy), glTF-agnostic: every function takes plain arrays
so it can run inside Blender 5.3 or on an already exported file.

Conventions
  P  (n,3) positions, any axis order; `up`, `side` and `fwd` say which column is which
  F  (t,3) triangle vertex indices
  W  (n,b) dense weights, `names` gives the bone of each column
"""
import numpy as np


# ---------------------------------------------------------------------------
# Small geometry helpers
# ---------------------------------------------------------------------------
def smootherstep(e0, e1, x):
    t = np.clip((np.asarray(x, dtype=np.float64) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def unique_edges(F):
    E = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    return np.unique(E, axis=0)


def components(n, F):
    """Connected component label per vertex (label = smallest vertex index in it)."""
    lab = np.arange(n)
    E = unique_edges(F)
    while True:
        m = np.minimum(lab[E[:, 0]], lab[E[:, 1]])
        new = lab.copy()
        np.minimum.at(new, E[:, 0], m)
        np.minimum.at(new, E[:, 1], m)
        new = new[new]
        if np.array_equal(new, lab):
            return lab
        lab = new


def triangle_heights(P, F):
    a, b, c = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    dbl = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    longest = np.max([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)], axis=0)
    return dbl / np.maximum(longest, 1e-12)


def small_holes(P, F, max_verts=24, max_size=0.055):
    """Small holes in a surface: closed loops of open edges lying flat in the skin around them.

    Returns [(loop, triangles)], both as vertex indices, facing the same way as the surface.
    Seams that do not match (a vertex in the middle of the other side's edge) count too.
    Hems, cuffs and tube ends are left open: the faces around them do not face the same way as the cap.
    """
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    comp = components(len(P), F)
    lo, hi = np.full((len(P), 3), np.inf), np.full((len(P), 3), -np.inf)
    np.minimum.at(lo, comp, P)
    np.maximum.at(hi, comp, P)
    D = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    face = np.tile(np.arange(len(F)), 3)
    E, inv, cnt = np.unique(np.sort(D, axis=1), axis=0, return_inverse=True, return_counts=True)
    owner = np.zeros(len(E), int)
    owner[inv.ravel()] = face
    todo = {tuple(e): int(f) for e, f in zip(E[cnt == 1].tolist(), owner[cnt == 1])}
    # A border can go on along an edge that already has three faces
    links = {}
    for a, b in E[cnt != 2].tolist():
        links.setdefault(a, set()).add(b)
        links.setdefault(b, set()).add(a)

    def shortest(a, b):
        """Shortest way from a to b along borders, without the edge a-b."""
        prev, line = {a: None}, [a]
        for _ in range(max_verts - 1):
            new = []
            for v in line:
                for w in links[v]:
                    if w in prev or (v == a and w == b):
                        continue
                    prev[w] = v
                    if w == b:
                        out = [b]
                        while prev[out[-1]] is not None:
                            out.append(prev[out[-1]])
                        return out
                    new.append(w)
            line = new
        return None
    out = []
    for edge in list(todo):
        loop = shortest(*edge) if edge in todo else None
        if loop is None:
            continue
        sides = [tuple(sorted(e)) for e in zip(loop, loop[1:] + loop[:1])]
        near = [todo[e] for e in sides if e in todo]
        if 2 * len(near) < len(loop) or len(near) < 2:
            continue
        Q = P[loop]
        size = np.ptp(Q, axis=0).max()
        c = comp[loop[0]]
        if size > max_size or (hi[c] - lo[c]).max() < 3 * size:  # the outline of a small loose sheet
            continue
        # Triangulation with the least area
        n = len(loop)
        area = lambda i, j, k: np.linalg.norm(np.cross(Q[j] - Q[i], Q[k] - Q[i])) / 2
        best, cut = np.zeros((n, n)), np.zeros((n, n), int)
        for w in range(2, n):
            for i in range(n - w):
                k = i + w
                c_ = [best[i, j] + best[j, k] + area(i, j, k) for j in range(i + 1, k)]
                cut[i, k] = i + 1 + int(np.argmin(c_))
                best[i, k] = min(c_)
        tri, spans = [], [(0, n - 1)]
        while spans:
            i, k = spans.pop()
            if k - i >= 2:
                j = cut[i, k]
                tri.append((loop[i], loop[j], loop[k]))
                spans += [(i, j), (j, k)]
        tri = np.array(tri)
        cap = np.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]]).sum(0)
        around = F[near]
        a = np.cross(P[around[:, 1]] - P[around[:, 0]], P[around[:, 2]] - P[around[:, 0]])
        a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
        # A seam with one more vertex on one side: no area at rest, but it opens when the body bends
        slit = np.linalg.norm(cap) / 2 < 0.05 * size ** 2
        facing = (a @ (cap / max(np.linalg.norm(cap), 1e-12))).mean()
        # Around a hole the faces lie outside the loop; on the outline of a sheet, inside
        mid = np.array([P[list(e)].mean(0) for e in sides if e in todo])
        outside = (((P[F[near]].mean(1) - mid) * (Q.mean(0) - mid)).sum(1) < 0).mean() > 0.7
        # Two pieces of skin that cross: the loop folds over itself and faces nowhere
        pocket = size < 0.03 and (len(near) < len(loop) or len(loop) <= 5)
        flap = np.isin(F[near], loop).all(1).mean() > 0.6  # the outline of a loose tip, not a hole
        if slit or (pocket and not flap) or (outside and abs(facing) > 0.5):
            tri = tri if facing >= 0 else tri[:, ::-1]
            for e in sides:
                todo.pop(e, None)
            out.append((loop, tri))
    return out


def nearest(Q, P, chunk=1024):
    """Index of and distance to the nearest P for every Q (brute force, chunked)."""
    idx = np.empty(len(Q), dtype=np.int64)
    dist = np.empty(len(Q))
    pp = (P * P).sum(1)
    for s in range(0, len(Q), chunk):
        q = Q[s:s + chunk]
        d2 = pp[None, :] - 2.0 * q @ P.T
        k = d2.argmin(1)
        idx[s:s + chunk] = k
        dist[s:s + chunk] = np.linalg.norm(q - P[k], axis=1)
    return idx, dist


def vertex_normals(P, F):
    n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    out = np.stack([np.bincount(F.ravel(), np.repeat(n[:, k], 3), len(P)) for k in range(3)], 1)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


class Layers:
    """Surfaces lying on each other at rest (lining, skin under clothes) that swap sides when the body bends."""

    def __init__(self, P, F, region, reach):
        self.F = F[region[F].any(1)]
        self.P, k = P, np.flatnonzero(region)
        self.ij = np.zeros((0, 2), int)
        try:
            from scipy.spatial import cKDTree
        except ImportError:
            return
        if len(k) < 20:
            return
        d, j = cKDTree(P[k]).query(P[k], 16, distance_upper_bound=reach)
        a, c = np.nonzero(np.isfinite(d) & (d > 2e-4))
        ij = np.c_[k[a], k[j[a, c]]]
        # Neighbours on the same sheet lie sideways; another layer lies along the normal
        off = P[ij[:, 1]] - P[ij[:, 0]]
        h = (off * vertex_normals(P, self.F)[ij[:, 0]]).sum(1)
        self.ij = ij[np.abs(h) > 0.75 * np.linalg.norm(off, axis=1)]
        self.side = np.sign(h[np.abs(h) > 0.75 * np.linalg.norm(off, axis=1)])

    def crossed(self, Q, tol=5e-4):
        """Vertices whose other layer is now on the wrong side."""
        if not len(self.ij):
            return 0
        i, j = self.ij.T
        h = ((Q[j] - Q[i]) * vertex_normals(Q, self.F)[i]).sum(1) * self.side
        return len(np.unique(i[h < -tol]))

    def total(self, rig, W, names, poses):
        return sum(self.crossed(rig.skin(self.P, W, names, p)) for p in poses) if len(self.ij) else 0


def winding_number(Q, P, F, chunk=128):
    """Generalized winding number: ~1 inside the shell, ~0 outside, tolerant to small holes."""
    A, B, C = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    out = np.empty(len(Q))
    for s in range(0, len(Q), chunk):
        q = Q[s:s + chunk, None, :]
        a, b, c = A[None] - q, B[None] - q, C[None] - q
        la, lb, lc = (np.linalg.norm(v, axis=2) for v in (a, b, c))
        num = (a * np.cross(b, c)).sum(2)
        den = la * lb * lc + (a * b).sum(2) * lc + (b * c).sum(2) * la + (c * a).sum(2) * lb
        out[s:s + chunk] = np.arctan2(num, den).sum(1) / (2.0 * np.pi)
    return np.abs(out)


# ---------------------------------------------------------------------------
# 1. T-junction slivers
# ---------------------------------------------------------------------------
def flip_slivers(P, F, max_height=5e-5, max_rounds=12):
    """Remove zero-area triangles by flipping their long edge into the neighbour.

    A sliver (a, m, b) with m lying on edge ab hides a T-junction: at rest it is
    invisible, but as soon as m is skinned differently from the midpoint of ab the
    surface opens. Its neighbour (a, b, c) is split into (a, m, c) + (m, b, c), which
    keeps the triangle count, the vertices and the UVs.
    """
    F = F.copy()
    fixed = 0
    for _ in range(max_rounds):
        h = triangle_heights(P, F)
        bad = np.where(h < max_height)[0]
        if not len(bad):
            break
        edge_tri = {}
        for t, f in enumerate(F.tolist()):
            for x, y in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
                edge_tri.setdefault((min(x, y), max(x, y)), []).append(t)
        touched = set()
        done = 0
        for t in bad.tolist():
            if t in touched:
                continue
            f = F[t].tolist()
            if len(set(f)) < 3:
                continue
            L = [np.linalg.norm(P[f[(k + 1) % 3]] - P[f[k]]) for k in range(3)]
            k = int(np.argmax(L))
            a, b, m = f[k], f[(k + 1) % 3], f[(k + 2) % 3]
            if min(L[(k + 1) % 3], L[(k + 2) % 3]) < 1e-6:
                continue
            for u in edge_tri[(min(a, b), max(a, b))]:
                if u == t or u in touched:
                    continue
                g = F[u].tolist()
                for r in range(3):
                    x, y, c = g[r], g[(r + 1) % 3], g[(r + 2) % 3]
                    if {x, y} == {a, b}:
                        break
                if c == m:
                    continue
                F[t] = (x, m, c)
                F[u] = (m, y, c)
                touched.update((t, u))
                done += 1
                break
        fixed += done
        if not done:
            break
    return F, fixed


# ---------------------------------------------------------------------------
# 2. Broken vertex normals
# ---------------------------------------------------------------------------
def inverted_normals(P, F, N, min_dot=0.0):
    """(vertices whose normal faces away from their own triangles, unit face-area normals)."""
    a, b, c = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    fn = np.cross(b - a, c - a)
    own = np.zeros_like(P)
    for k in range(3):
        np.add.at(own, F[:, k], fn)
    ln = np.linalg.norm(own, axis=1)
    ok = ln > 1e-11
    own[ok] /= ln[ok, None]
    return np.where(ok & ((own * N).sum(1) < min_dot))[0], own


def repair_normals(P, F, N, weld, min_dot=0.5, crease_dot=0.5):
    """Rebuild only the vertex normals that point too far away from their own faces.

    `weld` maps every split vertex to its position group, so the rebuilt normal stays
    smooth across UV seams while real creases (> 60 deg) are kept apart.
    """
    bad, own = inverted_normals(P, F, N)
    if len(bad):
        # The dark patch fades out over its neighbours. Follow it from the inverted core only:
        # some hair is authored with normals 60-90 deg off its faces and must stay as it is.
        off = (own * N).sum(1) < min_dot
        seen = np.zeros(int(weld.max()) + 1, bool)
        seen[weld[bad]] = True
        for _ in range(3):
            seen[weld[F[seen[weld[F]].any(1)]]] = True
        bad = np.where(off & seen[weld] & (np.linalg.norm(own, axis=1) > 0.5))[0]
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    if not len(bad):
        return N, 0
    wanted = set(weld[bad].tolist())
    faces_of = {}
    for t, f in enumerate(F.tolist()):
        for v in f:
            g = int(weld[v])
            if g in wanted:
                faces_of.setdefault(g, set()).add(t)
    out = N.copy()
    for v in bad.tolist():
        ts = np.fromiter(faces_of[int(weld[v])], dtype=np.int64)
        fl = np.linalg.norm(fn[ts], axis=1)
        keep = (fl > 1e-12) & ((fn[ts] @ own[v]) > crease_dot * fl)
        n = fn[ts[keep]].sum(0) if keep.any() else own[v]
        out[v] = n / max(np.linalg.norm(n), 1e-15)
    return out, len(bad)


# ---------------------------------------------------------------------------
# 3. Rigid neck ring (collar, choker) + skin underneath
# ---------------------------------------------------------------------------
def find_neck_ring(P, comp, skin, neck, head, h_scale, up, side, fwd):
    """Vertices of a separate shell that wraps >= 300 deg around the neck, or None."""
    best = None
    for k in np.unique(comp):
        if k == skin:
            continue
        v = np.where(comp == k)[0]
        if len(v) < 24:
            continue
        q = P[v]
        lo, hi = q[:, up].min(), q[:, up].max()
        if hi - lo > 0.10 * h_scale or lo < neck[up] - 0.05 * h_scale or hi > head[up] + 0.05 * h_scale:
            continue
        cx, cf = 0.5 * (q[:, side].min() + q[:, side].max()), 0.5 * (q[:, fwd].min() + q[:, fwd].max())
        ang = np.degrees(np.arctan2(q[:, fwd] - cf, q[:, side] - cx))
        cover = len(np.unique(np.floor((ang + 180.0) / 15.0))) * 15
        rad = np.hypot(q[:, side] - cx, q[:, fwd] - cf)
        # median, not min: some collars are modelled as a capped disc with centre vertices
        if cover >= 300 and np.median(rad) > 0.025 * h_scale and rad.max() < 0.11 * h_scale:
            if best is None or len(v) > len(best):
                best = v
    return best


def _ring_frame(R, up, side, fwd):
    """(function giving height over top rim, height over bottom rim, radius), outer radius.

    Collars are tilted (higher at the nape), so planes are fitted to both rims.
    """
    c = np.array([0.5 * (R[:, side].min() + R[:, side].max()), 0.5 * (R[:, fwd].min() + R[:, fwd].max())])
    sector = np.floor((np.arctan2(R[:, fwd] - c[1], R[:, side] - c[0]) + np.pi) / (2 * np.pi) * 24).astype(int) % 24
    top, bot, xy = [], [], []
    for k in np.unique(sector):
        q = R[sector == k]
        top.append(q[:, up].max()); bot.append(q[:, up].min()); xy.append(q[:, [side, fwd]].mean(0))
    A = np.c_[np.array(xy) - c, np.ones(len(xy))]
    pt = np.linalg.lstsq(A, np.array(top), rcond=None)[0]
    pb = np.linalg.lstsq(A, np.array(bot), rcond=None)[0]

    def heights(Q):
        d = np.c_[Q[:, [side, fwd]] - c, np.ones(len(Q))]
        return Q[:, up] - d @ pt, Q[:, up] - d @ pb, np.hypot(d[:, 0], d[:, 1])

    heights.centre = c
    return heights, np.hypot(R[:, side] - c[0], R[:, fwd] - c[1]).max()


def tuck_throat(P, moved, body, neck, head, s=1.0, gap=0.005, fade=0.012, most=0.040):
    """Head vertices of the throat that come out through a high collar go behind it. Returns (P, count).

    `moved`: vertices that expressions move; they stay. The change fades out above the collar.
    """
    up = (head - neck) / np.linalg.norm(head - neck)
    side = np.cross(up, (0.0, 0.0, 1.0))
    side /= np.linalg.norm(side)
    front = np.cross(side, up)

    def polar(Q):
        d = Q - neck
        x, y = d @ side, d @ front
        return np.arctan2(y, x), d @ up, np.hypot(x, y)
    top = np.linalg.norm(head - neck)
    ba, bh, br = polar(body)
    ok = (br < 0.10 * s) & (bh > -0.03 * s) & (bh < top + 0.03 * s)
    ba, bh, br = ba[ok], bh[ok], br[ok]
    ha, hh, hr = polar(P)
    k = np.flatnonzero(~moved & (hr < 0.12 * s) & (hr > 0.02 * s) & (hh > -0.05 * s) & (hh < top + 0.03 * s))
    if not len(ba) or not len(k):
        return P, 0
    r0 = np.median(br)
    out, n = P.copy(), 0
    for i in k:
        turn = np.abs((ba - ha[i] + np.pi) % (2 * np.pi) - np.pi) * r0
        near = turn < 0.012 * s
        if not near.any():
            continue
        rim = bh[near].max()  # height of the collar on that side
        w = 1 - smootherstep(0, fade * s, hh[i] - rim)
        d = np.hypot(turn, bh - min(hh[i], rim))
        j = np.argsort(d)[:8]
        if w <= 0 or d[j[0]] > 0.015 * s:
            continue
        # The collar bends between its vertices: stay inside the tightest one around
        move = min(hr[i] - (br[j].min() - gap * s), most * s) * w
        if move > 0:
            radial = np.cos(ha[i]) * side + np.sin(ha[i]) * front
            out[i] = P[i] - radial * move
            n += 1
    return out, n


def tuck_hidden_neck(P, comp, skin, ring, head_P, h_scale, up, side, fwd, depth=0.008):
    """Shrink the Body neck tube where the collar and the Head neck already hide it.

    Head and Body carry two nearly coincident neck tubes; the inner one shows under the
    jaw when the chin goes up. Skipped unless Head reaches below the collar's top rim
    all the way round. Returns (new positions, moved vertex count).
    """
    heights, r_out = _ring_frame(P[ring], up, side, fwd)
    c = heights.centre
    ht, _, r = heights(head_P)
    low = head_P[(ht < -0.002 * h_scale) & (r < r_out)]
    sector = np.floor((np.arctan2(low[:, fwd] - c[1], low[:, side] - c[0]) + np.pi) / (2 * np.pi) * 12).astype(int) % 12
    if len(np.unique(sector)) < 12:
        return P, 0
    sk = np.where(comp == skin)[0]
    ht, _, r = heights(P[sk])
    a = smootherstep(-0.014 * h_scale, -0.002 * h_scale, ht) * (r < r_out + 0.006 * h_scale)
    m = a > 1e-3
    out = P.copy()
    k = 1.0 - np.minimum(depth * h_scale, 0.4 * r[m]) * a[m] / np.maximum(r[m], 1e-6)
    out[sk[m], side] = c[0] + (P[sk[m], side] - c[0]) * k
    out[sk[m], fwd] = c[1] + (P[sk[m], fwd] - c[1]) * k
    return out, int(m.sum())


def lock_neck_ring(P, W, names, comp, skin, neck, head, h_scale, up, side, fwd,
                   head_P=None, head_W=None, head_names=None, head_animated=None):
    """Make a collar move as one rigid piece together with the skin it covers.

    The ring, the loose parts hanging from it and every skin vertex inside its height
    get 100 % `neck`; above it neck -> head ramps up. The same field is written on the
    lower neck tube of the Head mesh, which auto-rig leaves at 100 % `head` and
    therefore cuts through the collar as soon as the head turns.
    """
    ring = find_neck_ring(P, comp, skin, neck, head, h_scale, up, side, fwd)
    if ring is None or "neck" not in names or "head" not in names:
        return None
    s = h_scale
    R = P[ring]
    heights, r_out = _ring_frame(R, up, side, fwd)
    W = W.copy()
    i_n, i_h = names.index("neck"), names.index("head")

    # Ring + small separate parts touching it (bell, studs, buckle)
    rigid = set(ring.tolist())
    for k in np.unique(comp):
        if k == skin:
            continue
        v = np.where(comp == k)[0]
        if v[0] in rigid:
            continue
        ext = P[v].max(0) - P[v].min(0)
        if ext.max() < 0.09 * s and nearest(P[v], R)[1].min() < 0.008 * s:
            rigid.update(v.tolist())
    rigid = np.array(sorted(rigid))
    W[rigid] = 0.0
    W[rigid, i_n] = 1.0

    # Skin of the body
    sk = np.where(comp == skin)[0]
    ht, hb, r = heights(P[sk])
    a = smootherstep(-0.022 * s, -0.004 * s, hb) * smootherstep(r_out + 0.012 * s, r_out + 0.002 * s, r)
    t = smootherstep(0.002 * s, 0.032 * s, ht)
    m = a > 1e-4
    tgt = np.zeros((m.sum(), W.shape[1]))
    tgt[:, i_n], tgt[:, i_h] = 1.0 - t[m], t[m]
    W[sk[m]] = W[sk[m]] * (1.0 - a[m, None]) + tgt * a[m, None]
    info = {"ring": ring, "ringVerts": int(len(ring)), "rigidVerts": int(len(rigid)), "skinVerts": int(m.sum()), "headVerts": 0}

    new_head = None
    if head_P is not None and "neck" in head_names and "head" in head_names:
        jn, jh = head_names.index("neck"), head_names.index("head")
        ht, hb, r = heights(head_P)
        w_n = (1.0 - smootherstep(0.002 * s, 0.032 * s, ht)) * smootherstep(r_out + 0.012 * s, r_out + 0.002 * s, r)
        if head_animated is not None:
            w_n[head_animated] = 0.0  # jaw and expressions stay 100 % on the head bone
        q = np.where((w_n > 1e-3) & (head_W[:, jh] > 0.5))[0]
        new_head = head_W.copy()
        new_head[q, jn] = w_n[q]
        new_head[q, jh] = 1.0 - w_n[q]
        info["headVerts"] = int(len(q))
    return W, new_head, info


# ---------------------------------------------------------------------------
# 4. Thin straps / bows lying on the hip crease
# ---------------------------------------------------------------------------
def wrap_shells_to_skin(P, F, W, comp, skin, region, anchor, max_dist=0.03, passes=12, hang=0.7):
    """Give accessory vertices in `region` the weights of the skin right below them.

    Straps get their weights from their own height, so a bow hanging a few mm off the
    hip crosses the hips -> upper_leg ramp at a different place than the skin and
    crumples when the leg lifts. Parts that hang free (not touching the skin) are also
    pulled `hang` of the way to the `anchor` bone, so bow tails keep their shape instead
    of folding with the crease. The result is smoothed along the strap only.
    """
    W = W.copy()
    acc = np.where((comp != skin) & region)[0]
    if not len(acc):
        return W, 0
    sk = np.where(comp == skin)[0]
    lo, hi = P[acc].min(0) - 2 * max_dist, P[acc].max(0) + 2 * max_dist
    sk = sk[((P[sk] >= lo) & (P[sk] <= hi)).all(1)]
    if len(sk) < 8:
        return W, 0
    near, dist = nearest(P[acc], P[sk])
    use = dist < max_dist
    acc, near = acc[use], near[use]
    if not len(acc):
        return W, 0
    # average the skin weights around the nearest vertex so facets do not print through
    new = np.empty((len(acc), W.shape[1]))
    for s in range(0, len(acc), 1024):
        d2 = ((P[acc[s:s + 1024], None] - P[sk][None]) ** 2).sum(2)
        k = np.argpartition(d2, 7, axis=1)[:, :8]
        g = 1.0 / (np.take_along_axis(d2, k, 1) + 1e-6)
        new[s:s + 1024] = (W[sk[k]] * (g / g.sum(1, keepdims=True))[:, :, None]).sum(1)
    free = smootherstep(0.003, 0.007, dist[use]) * hang
    slot = np.full(len(P), -1)
    slot[acc] = np.arange(len(acc))
    E = unique_edges(F)
    E = E[(slot[E[:, 0]] >= 0) | (slot[E[:, 1]] >= 0)]

    def smooth(full, times):
        for _ in range(times):
            s, n = np.zeros((len(acc), full.shape[1])), np.zeros(len(acc))
            for x, y in ((0, 1), (1, 0)):
                q = slot[E[:, x]] >= 0
                np.add.at(s, slot[E[q, x]], full[E[q, y]])
                np.add.at(n, slot[E[q, x]], 1)
            ok = n > 0
            full[acc[ok]] = 0.5 * full[acc[ok]] + 0.5 * s[ok] / n[ok, None]
        return full

    fr = np.zeros((len(P), 1))
    fr[acc, 0] = free
    free = smooth(fr, 3 * passes)[acc]
    W[acc] = new * (1.0 - free)
    W[acc, anchor] += free[:, 0]
    W = smooth(W, passes)
    return W, int(len(acc))


# ---------------------------------------------------------------------------
# 5. Hair wisps buried in the torso
# ---------------------------------------------------------------------------
def buried_hair_components(hair_P, hair_F, skin_P, skin_F, h_scale=1.0, max_verts=64, min_inside=0.5, hug=0.018):
    """Vertex mask of small loose hair pieces that sit inside the torso or flat against it.

    Both show up as isolated triangles on chest, shoulders and back: the first through the
    skin, the second because the lock that should cover them is a separate piece.
    """
    # Ignore UV splits: pieces are counted and measured on position-welded vertices.
    _, first, weld = np.unique(np.round(hair_P, 6), axis=0, return_index=True, return_inverse=True)
    weld = weld.ravel()
    comp = components(len(first), weld[hair_F])
    hair_P = hair_P[first]
    lab, cnt = np.unique(comp, return_counts=True)
    mask = np.zeros(len(hair_P), dtype=bool)
    lo, hi = skin_P.min(0), skin_P.max(0)
    n = 0
    for k in lab[(cnt <= max_verts) & (cnt > 3)]:
        v = np.where(comp == k)[0]
        q = hair_P[v]
        if not ((q > lo) & (q < hi)).all():
            continue
        if nearest(q, skin_P)[1].max() < hug * h_scale or (winding_number(q, skin_P, skin_F) > 0.5).mean() >= min_inside:
            mask[v] = True
            n += 1
    return mask[weld], n


def clamp4(W):
    """Keep the four largest influences per vertex and renormalize."""
    W = np.where(W > 1e-5, W, 0.0)
    if W.shape[1] > 4:
        cut = np.partition(W, -4, axis=1)[:, -4][:, None]
        W = np.where(W >= cut, W, 0.0)
        over = np.where((W > 0).sum(1) > 4)[0]
        for i in over:
            keep = np.argsort(-W[i])[:4]
            row = np.zeros(W.shape[1]); row[keep] = W[i, keep]; W[i] = row
    return W / np.maximum(W.sum(1, keepdims=True), 1e-12)
