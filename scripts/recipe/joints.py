"""Measured fixes for joints and bust, used by recipe.py.

Every change competes with the current weights and stays only if the skinned mesh strains less.
Knees, elbows, hips and armpits use elastic_weights.py, which needs SciPy; without it they are skipped.
Sizes are for a 1.65 m body and scale with `s`. glTF axes: +Y up, character facing +Z.
"""
import numpy as np

import audit as pa
import fixes as fx

try:
    import elastic_weights as ew
except ImportError:  # no SciPy
    ew = None

X, Y, Z = (1, 0, 0), (0, 1, 0), (0, 0, 1)
SMOOTH = 0.3
MAX_HARDNESS = 6.0
HIP_POSES = ("sit", "stride", "squat", "legsApart")
BUST_POSES = ("arch", "curl", "bounce")


def face_normals(P, F):
    n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    a = np.linalg.norm(n, axis=1)
    return n / np.maximum(a, 1e-12)[:, None], a / 2


class FoldJudge:
    """Edges stretched over 2x + skin folded over on itself + touching parts that separate.

    Compression does not count: the inside of any bent joint gets shorter.
    """

    def __init__(self, judge, P, F, region):
        F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
        e = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
        t = np.tile(np.arange(len(F)), 3)
        o = np.lexsort(e.T)
        e, t = e[o], t[o]
        same = (e[1:] == e[:-1]).all(1)
        a, b = t[:-1][same], t[1:][same]
        n, area = face_normals(P, F)
        ok = region[F[a]].any(1) & ((n[a] * n[b]).sum(1) > 0.3) & (np.minimum(area[a], area[b]) > 1e-7)
        self.judge, self.P, self.F, self.pairs = judge, P, F, (a[ok], b[ok])

    def cost(self, W):
        """(total, edges torn over 3x, touching parts that separate)"""
        j, (a, b) = self.judge, self.pairs
        long, fold = np.zeros(len(j.E)), np.zeros(len(a), bool)
        for k in j.poses:
            Q = j.rig.skin(self.P, W, j.names, pa.POSES[k])
            long = np.maximum(long, pa.edge_ratios(self.P, Q, j.E))
            n, _ = face_normals(Q, self.F)
            fold |= (n[a] * n[b]).sum(1) < 0
        apart = int((j.drift(W) > 0.010).sum())
        return int((long > 2).sum() + fold.sum()) + apart, int((long > pa.STRETCH).sum()), apart


def hardness(P, F, center, radius):
    """Length of sharp creases for the size of the zone. Skin and cloth 0-5, hinged armour 7 and up."""
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    F = F[np.linalg.norm(P[F].mean(1) - center, axis=1) < radius]
    if len(F) < 10:
        return 0.0
    e = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    t = np.tile(np.arange(len(F)), 3)
    o = np.lexsort(e.T)
    e, t = e[o], t[o]
    same = (e[1:] == e[:-1]).all(1)
    n, area = face_normals(P, F)
    d = (n[t[:-1][same]] * n[t[1:][same]]).sum(1)
    e = e[:-1][same][(d < 0.77) & (d > -0.9)]
    return float(np.linalg.norm(P[e[:, 0]] - P[e[:, 1]], axis=1).sum() / np.sqrt(area.sum()))


def vertex_area(P, F):
    _, a = face_normals(P, F)
    return sum(np.bincount(F[:, i], a / 3, len(P)) for i in range(3))


def main_part(comp, region, area):
    """The part with the most surface there (a dense bow has more vertices than the skin). Returns (label, share)."""
    a = np.bincount(comp[region], area[region])
    return a.argmax(), a.max() / a.sum()


def move_share(W, k, a, parents, child):
    """Split what vertices `k` give to parents + child so that the child gets `a`; parents keep their proportions."""
    mass = W[np.ix_(k, parents + [child])].sum(1)
    q = W[np.ix_(k, parents)]
    t = q.sum(1, keepdims=True)
    q = np.where(t > 1e-3, q / np.maximum(t, 1e-9), np.eye(len(parents))[0])
    W[np.ix_(k, parents)] = q * (mass * (1 - a))[:, None]
    W[k, child] = mass * a


def elastic(P, F, W, comp, skin, parents, child, pivot, zone, still, moving, own, poses, smooth):
    """Current weights with one joint of the skin solved as an elastic sheet, or None."""
    k = np.flatnonzero(zone & (comp == skin))
    if len(k) < 60 or not still[k].any() or not moving[k].any():
        return None
    at = np.full(len(P), -1)
    at[k] = np.arange(len(k))
    f = at[F]
    f = f[(f >= 0).all(1)]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    # Pieces of skin that reach neither end cannot be solved
    part = fx.components(len(k), f)
    good = np.isin(part, np.unique(part[(still | moving)[k]]))
    if not (~(still | moving)[k] & good).any():
        return None
    keep = np.flatnonzero(good)
    at = np.full(len(k), -1)
    at[keep] = np.arange(len(keep))
    f = at[f]
    f = f[(f >= 0).all(1)]
    k = k[keep]
    mass = W[np.ix_(k, parents + [child])].sum(1)
    a = ew.fit_joint(P[k], ew.cotan(P[k], f), pivot, poses, still[k], moving[k], W[k, child] / np.maximum(mass, 1e-9), smooth)
    ok = (mass > 0.02) & own[k]
    out = W.copy()
    move_share(out, k[ok], a[ok], parents, child)
    return out


def follow_skin(P, W, old, comp, skin, zone, bones, reach):
    """Clothes on that zone take the split between `bones` from the skin right below them."""
    v = np.flatnonzero(zone & (comp != skin))
    sk = np.flatnonzero(zone & (comp == skin))
    if not len(v) or not len(sk):
        return W
    j, d = fx.nearest(P[v], P[sk])
    f = np.clip((reach - d) / (0.5 * reach), 0, 1)[:, None]
    src = W[np.ix_(sk[j], bones)]
    t = src.sum(1, keepdims=True)
    own = W[np.ix_(v, bones)]
    new = np.where(t > 0.05, src / np.maximum(t, 1e-9) * own.sum(1, keepdims=True), own)
    out = W.copy()
    out[np.ix_(v, bones)] = own * (1 - f) + new * f
    return out


def tune_joints(P, F, W, names, rig, s, Judge, keep_rigid, hips_too=False):
    """Elastic candidates for armpits, knees, elbows and, with `hips_too`, hips, one after the other.

    Elastic hips score best but can lift a strap off the skin or leave a spike in the crotch, which the
    score does not see. They are off unless someone looks at the result.
    """
    if ew is None:
        return W, {"skipped": "SciPy is not installed"}
    comp, E, rep, area = fx.components(len(P), F), fx.unique_edges(F), {}, vertex_area(P, F)
    has = lambda *b: all(x in names and x in rig.pos for x in b)
    ix = names.index

    def compete(name, region, poses, make):
        nonlocal W
        skin, share = main_part(comp, region, area)
        if share < 0.35:
            rep[name] = {"chosen": "asIs", "reason": "no continuous skin"}
            return
        got = make(skin)
        if got is None:
            rep[name] = {"chosen": "asIs", "reason": "zone cannot be solved"}
            return
        new, bones = got
        judge = Judge(rig, P, F, names, comp, region, poses)
        cand = {"asIs": W, "elastic": fx.clamp4(new)}
        cand["elastic+clothes"] = fx.clamp4(follow_skin(P, new, W, comp, skin, region, bones, 0.012 * s))
        if name == "hips":  # straps, bows and briefs tied to the pelvis
            near = region & (P[:, 1] > rig.pos["hips"][1] - 0.31 * s) & (P[:, 1] < rig.pos["hips"][1] + 0.06 * s)
            cand["elastic+bows"] = fx.clamp4(fx.wrap_shells_to_skin(P, F, cand["elastic"], comp, skin, near, ix("hips"))[0])
        for k in [k for k in cand if k != "asIs"]:
            cand[k + "KeepRigid"] = keep_rigid(judge, comp, W, cand[k])
        fold = FoldJudge(judge, P, F, region)
        both = {k: fold.cost(w) for k, w in cand.items()}
        cost = {k: v[0] + 2 * v[2] for k, v in both.items()}  # a gap shows more than a stretched edge
        layers = fx.Layers(P, F, region, 0.010 * s)
        cross = {k: layers.total(rig, w, names, [pa.POSES[p] for p in poses]) for k, w in cand.items()}
        ok = [k for k, (_, torn, _) in both.items() if cross[k] <= cross["asIs"] + 4 and cost[k] <= min(0.9 * cost["asIs"], cost["asIs"] - 3) and torn <= both["asIs"][1]]
        best = min(ok, key=cost.get) if ok else "asIs"
        W = cand[best]
        rep[name] = {"chosen": best, "cost": cost, "partsApart": {k: v[2] for k, v in both.items()}, "layersCrossed": cross}

    if hips_too and has("hips", "upper_leg.L", "upper_leg.R"):
        top = rig.pos["upper_leg.L"][1]
        region = (P[:, 1] > top - 0.27 * s) & (P[:, 1] < top + 0.17 * s) & (np.abs(P[:, 0] - rig.pos["hips"][0]) < 0.25 * s)
        seat = pa.inseam_height(P, E, rig.pos["hips"][0], rig.pos["hips"][1] - 0.052 * s, s)

        def hips(skin):
            q = P[region & (comp == skin)]
            mid = (q[:, 0].min() + q[:, 0].max()) / 2
            pelvis = [ix(n) for n in ("hips", "Glute_L", "Glute_R") if n in names]
            thighs = [ix("upper_leg.L"), ix("upper_leg.R")]
            if seat is None:
                return None
            under = P[:, 1] < seat - 0.002 * s
            out = W.copy()
            for side, sg in (("L", 1), ("R", -1)):
                pv = rig.pos["upper_leg." + side]
                x, y = (P[:, 0] - mid) * sg, P[:, 1] - pv[1]
                still = (y > 0.10 * s) | ((x <= 0.002) & ~under) | (under & (x < 0))
                moving = (y < -0.20 * s) & (x > 0) & ~still
                own = (x > 0.002) | (under & (x > 0))
                one = elastic(P, F, W, comp, skin, pelvis, thighs[sg < 0], pv, region, still, moving, own, [
                    (lambda d: ew.rot(X, -d), 60), (lambda d: ew.rot(X, -d), 95),
                    (lambda d, sg=sg: ew.rot(Z, sg * d * 0.2) @ ew.rot(X, -d), 112),
                    (lambda d, sg=sg: ew.rot(Z, sg * d), 45), (lambda d: ew.rot(X, -d), -25)], SMOOTH)
                if one is None:
                    return None
                v = own & region & (comp == skin)
                out[v] = one[v]
            return out, pelvis + thighs
        compete("hips", region, HIP_POSES, hips)

    for side, sg in (("L", 1), ("R", -1)):
        up, low = "upper_arm." + side, "lower_arm." + side
        if has(up, "upperChest"):
            pv = rig.pos[up]
            x, y = (P[:, 0] - rig.pos["upperChest"][0]) * sg, P[:, 1] - pv[1]
            edge = pv[0] * sg - rig.pos["upperChest"][0] * sg
            region = (x > edge - 0.08 * s) & (x < edge + 0.14 * s) & (y > -0.20 * s) & (y < 0.10 * s)
            torso = [ix(n) for n in ("upperChest", "shoulder." + side, "chest", "spine", "neck", "Breast_L", "Breast_R") if n in names]
            soft = [ix(n) for n in ("Breast_L", "Breast_R") if n in names]
            still = (x < edge - 0.055 * s) | (y < -0.16 * s) | (W[:, soft].sum(1) > 0.1)
            moving = (x > edge + 0.085 * s) & ~still

            def armpit(skin):
                w = elastic(P, F, W, comp, skin, torso, ix(up), pv, region, still, moving, ~still, [
                    (lambda d: ew.rot(Z, -sg * d), 70), (lambda d: ew.rot(Z, sg * d), 60), (lambda d: ew.rot(Y, -sg * d), 80)], SMOOTH)
                return None if w is None else (w, torso + [ix(up)])
            compete("armpit" + side, region, ("armsDown", "armsUp", "armsForward"), armpit)
        for name, a, b, axis, half, wide, turn, degs, pose in (
                ("knee", "upper_leg.", "lower_leg.", (0, -1, 0), 0.11, 0.17, lambda d: ew.rot(X, d), (50, 90, 120), "knees"),
                ("elbow", "upper_arm.", "lower_arm.", (sg, 0, 0), 0.075, 0.13, lambda d: ew.rot(Y, -sg * d), (50, 85, 115), "elbows")):
            if not has(a + side, b + side):
                continue
            d = P - rig.pos[b + side]
            along = d @ np.array(axis, float)
            off = np.linalg.norm(d - along[:, None] * np.array(axis, float), axis=1)
            region = (np.abs(along) < wide * s) & (off < 0.13 * s)
            if name == "knee":
                region &= (P[:, 0] - rig.pos["hips"][0]) * sg > 0
            i, j = ix(a + side), ix(b + side)
            hard = hardness(P, F, rig.pos[b + side], (0.10 if name == "knee" else 0.08) * s)
            if hard > MAX_HARDNESS:  # plates must slide over each other, not bend like skin
                rep[name + side] = {"chosen": "asIs", "reason": f"armour (hardness {hard:.1f})"}
                continue

            def hinge(skin):
                w = elastic(P, F, W, comp, skin, [i], j, rig.pos[b + side], region, along < -half * s, along > half * s,
                            np.ones(len(P), bool), [(turn, g) for g in degs], SMOOTH / 2)
                return None if w is None else (w, [i, j])
            compete(name + side, region, (pose,), hinge)
    return W, rep


def clean_bust(P, W, names, rig, s):
    """No shoulder or arm weight on the front of the bust: it goes to upperChest."""
    c = (rig.pos["Breast_L"] + rig.pos["Breast_R"]) / 2
    leak = [i for i, n in enumerate(names) if n.startswith(("shoulder", "upper_arm"))]
    d = P - c
    f = fx.smootherstep(0, 1, np.clip((d[:, 2] + 0.015 * s) / (0.02 * s), 0, 1))
    f = f * (np.abs(d[:, 0]) < 0.14 * s) * (d[:, 1] < 0.088 * s) * (d[:, 1] > -0.13 * s)
    move = W[:, leak] * f[:, None]
    out = W.copy()
    out[:, leak] -= move
    out[:, names.index("upperChest")] += move.sum(1)
    return fx.clamp4(out), int((W[:, leak].sum(1) * f > 0.04).sum())


def bow_bridge(P, W, comp, skin, names, rig, s, ribs=0.8):
    """Bow or strap that joins two cups: an elastic band between both breasts.

    Its knot mostly follows the ribs, or it would sink into the belly when the body bends.
    Returns None when nothing like that exists.
    """
    L, R = names.index("Breast_L"), names.index("Breast_R")
    c = (rig.pos["Breast_L"] + rig.pos["Breast_R"]) / 2
    ribs_v = np.flatnonzero((comp == skin) & (np.abs(P[:, 0] - c[0]) < 0.02 * s) & (P[:, 2] > c[2]) & (np.abs(P[:, 1] - c[1] + 0.03 * s) < 0.1 * s))
    if not len(ribs_v):
        return None
    ribs_v = ribs_v[np.argsort(np.abs(P[ribs_v, 0] - c[0]))][:40]
    x, y = P[:, 0] - c[0], P[:, 1] - c[1]
    front = (comp != skin) & (P[:, 2] > c[2] + 0.045 * s) & (y > -0.105 * s) & (y < -0.02 * s)
    soft = W[:, L] + W[:, R]
    # Where the cups begin, on both sides: from there on the shell is nearly all breast
    cup = front & (soft > 0.85)
    if min((cup & (x > 0)).sum(), (cup & (x < 0)).sum()) < 6 or (front & (np.abs(x) < 0.01 * s)).sum() < 6:
        return None
    edge_x = max(np.percentile(x[cup & (x > 0)], 10), np.percentile(-x[cup & (x < 0)], 10))
    if not 0.012 * s < edge_x < 0.055 * s:
        return None
    half = edge_x + 0.008 * s
    bow = front & (np.abs(x) < half)
    tie = cup & (np.abs(x) > half) & (np.abs(x) < half + 0.02 * s)
    if tie.sum() < 4:
        return None
    edge = W[tie].mean(0)
    hold = edge[L] + edge[R]
    edge[[L, R]] = 0
    across = x[bow].copy()
    for k in np.unique(comp[bow]):  # an end that hangs as a separate piece moves as one with the knot
        if (bow | (y <= -0.105 * s))[comp == k].all():
            across[comp[bow] == k] *= 0.1
    t = np.clip((across / half + 1) / 2, 0, 1)
    new = np.tile(edge, (int(bow.sum()), 1))
    new[:, L], new[:, R] = hold * t, hold * (1 - t)
    j, _ = fx.nearest(P[bow], P[ribs_v])
    f = ribs * np.clip(1 - np.abs(across) / half, 0, 1)[:, None]
    out = W.copy()
    out[bow] = new * (1 - f) + W[ribs_v[j]] * f
    return fx.clamp4(out)


def tune_bust(P, F, W, names, rig, s, Judge, min_gain):
    if not {"Breast_L", "Breast_R", "upperChest"} <= set(names):
        return W, {"chosen": "asIs", "reason": "no breast bones"}
    comp = fx.components(len(P), F)
    c = (rig.pos["Breast_L"] + rig.pos["Breast_R"]) / 2
    region = (np.abs(P[:, 0] - c[0]) < 0.17 * s) & (np.abs(P[:, 1] - c[1] + 0.02 * s) < 0.13 * s)
    skin, _ = main_part(comp, region, vertex_area(P, F))
    fold = FoldJudge(Judge(rig, P, F, names, comp, region, BUST_POSES + ("armsDown", "armsUp", "armsForward")), P, F, region)
    cost = {"asIs": fold.cost(W)[0]}
    rep, best = {"cost": cost}, []
    new, leaked = clean_bust(P, W, names, rig, s)
    if leaked:
        cost["noArmWeight"] = fold.cost(new)[0]
        if cost["noArmWeight"] <= 1.02 * cost["asIs"] + 1:
            W, best = new, ["noArmWeight"]
    new = bow_bridge(P, W, comp, skin, names, rig, s)
    if new is not None:
        base, cost["bowBridge"] = fold.cost(W)[0], fold.cost(new)[0]
        if cost["bowBridge"] <= min_gain * base:
            W = new
            best.append("bowBridge")
    rep["chosen"] = "+".join(best) or "asIs"
    return W, rep
