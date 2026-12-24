"""Measured recipe for a VRM 1.0 avatar: try each fix, measure it, keep it only if it helps.

    python scripts/recipe/recipe.py in.vrm out.vrm [--report r.json]
    python scripts/recipe/recipe.py --batch folder_in folder_out

Outfits differ too much for fixed switches: weights that save a bikini bow bend an armour
plate. Every weight fix is therefore a candidate, scored on the skinned mesh in stress poses
(audit.POSES). The unchanged mesh is always one of the candidates.
Needs Python and NumPy; with SciPy it also solves knees, elbows and armpits (hips with --elastic-hips). The input is never overwritten.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit as pa
import fixes as fx
import glb as pp
import joints as pj
from avatar import Unsupported
from hip_weights import balance_hips

UP, SIDE, FWD = pp.UP, pp.SIDE, pp.FWD
MIN_GAIN = 0.95   # a candidate must cut the cost by 5 % to replace the current weights
BAD_STRAIN = 1.0  # an edge twice as long (or half as long) as at rest
BAD_DRIFT = 0.010  # metres two touching parts may slide or part


def contacts(P, comp, region, reach=0.006):
    """Pairs (vertex, nearest vertex of another part) that touch at rest."""
    idx = np.where(region)[0]
    out = []
    for k in np.unique(comp[idx]):
        a, b = idx[comp[idx] == k], idx[comp[idx] != k]
        if not len(b):
            continue
        near = b[((P[b] > P[a].min(0) - reach) & (P[b] < P[a].max(0) + reach)).all(1)]
        if len(near):
            j, d = fx.nearest(P[a], P[near])
            out.append(np.c_[a, near[j]][d < reach])
    return np.unique(np.sort(np.vstack(out), axis=1), axis=0) if out else np.zeros((0, 2), int)


class Judge:
    """Cost of a set of body weights = badly strained edges + touching parts that separate."""

    def __init__(self, rig, P, F, names, comp, region, poses):
        E = fx.unique_edges(F)
        self.E = E[(E[:, 0] != E[:, 1]) & region[E].any(1)]
        self.C = contacts(P, comp, region)
        self.rig, self.P, self.names, self.poses = rig, P, names, poses

    def strain(self, W):
        return pa.strain(self.rig, self.P, W, self.names, self.E, self.poses)

    def drift(self, W):
        out = np.zeros(len(self.C))
        for k in self.poses:
            R, t = self.rig.transforms(self.names, pa.POSES[k])
            i, j = self.C.T
            # move i with both weight rows: the difference is pure separation, free of rotation
            M = np.einsum("vb,bij->vij", W[i] - W[j], R)
            out = np.maximum(out, np.linalg.norm(np.einsum("vij,vj->vi", M, self.P[i]) + (W[i] - W[j]) @ t, axis=1))
        return out

    def cost(self, W):
        return int((self.strain(W) > BAD_STRAIN).sum() + (self.drift(W) > BAD_DRIFT).sum())


def keep_rigid(judge, comp, old, new):
    """`new`, except on separate parts that it bends more than `old` did (plates, pouches, buckles)."""
    a, b = judge.strain(old), judge.strain(new)
    part = comp[judge.E[:, 0]]
    n = int(comp.max()) + 1
    cnt = np.maximum(np.bincount(part, minlength=n), 1)
    worse = np.bincount(part, b, n) / cnt > 1.05 * np.bincount(part, a, n) / cnt + 0.002
    out = new.copy()
    m = worse[comp]
    out[m] = old[m]
    return out


LIFTS = (0.0, 0.03, 0.045)  # outer end of the hips-to-thigh transition; higher leaves less hips on the thigh


def solve_hips(P, F, W, names, rig, s, lift=0.0):
    def blender(v):
        return np.asarray(v)[..., [0, 2, 1]] * [1, -1, 1]
    rows = [{names[j]: float(w[j]) for j in np.nonzero(w)[0]} for w in W]
    before = list(rows)
    balance_hips(blender(P), fx.unique_edges(F), rows, *(blender(rig.pos[k]) for k in ("hips", "upper_leg.L", "upper_leg.R")),
                 s * 1.65 / 1.72, outer_lift=lift)
    col = {k: i for i, k in enumerate(names)}
    out = W.copy()
    for i, (r, b) in enumerate(zip(rows, before)):
        if r is not b:
            out[i] = 0.0
            for k, v in r.items():
                out[i, col[k]] = v
    return out


def hip_skin(comp, region, P, x0):
    """The part that is really skin or trousers around both hips, or None (segmented armour)."""
    lab, cnt = np.unique(comp[region], return_counts=True)
    k = lab[cnt.argmax()]
    x = P[(comp == k) & region, SIDE] - x0
    ok = cnt.max() >= 0.35 * cnt.sum() and min((x > 0.03).mean(), (x < -0.03).mean()) > 0.2
    return k if ok else None


def tune_hips(P, F, W, names, rig, s, solver=True, bows=True, source=None):
    """Best of {as is, hip solver, bows on skin, both}. Returns (weights, report). Positions in glTF axes.

    `source`: weights from before other edits. They compete too, so an edit that made things worse is undone.
    """
    needed = {"hips", "upper_leg.L", "upper_leg.R"}
    if not needed <= set(names):
        return W, {"chosen": "asIs", "reason": "missing hip bones"}
    comp = fx.components(len(P), F)
    hip = rig.pos["hips"]
    region = (P[:, UP] > hip[UP] - 0.24 * s) & (P[:, UP] < hip[UP] + 0.08 * s) & (np.abs(P[:, SIDE] - hip[SIDE]) < 0.25 * s)
    judge = Judge(rig, P, F, names, comp, region, pa.HIP_POSES)
    cand = {"asIs": W}
    if source is not None:
        # fade back to the edited weights towards the waist and the knees
        y = P[:, UP] - hip[UP]
        k = np.clip((0.10 * s - y) / (0.05 * s), 0, 1) * np.clip((y + 0.34 * s) / (0.08 * s), 0, 1)
        cand["source"] = fx.clamp4(W + (source - W) * k[:, None])
    if solver:
        for k in list(cand):
            for lift in LIFTS:
                name = ("" if k == "asIs" else k + "+") + "solver" + (f"Up{lift * 1000:.0f}" if lift else "")
                cand[name] = fx.clamp4(solve_hips(P, F, cand[k], names, rig, s, lift))
                cand[name + "KeepRigid"] = keep_rigid(judge, comp, cand[k], cand[name])
    skin = hip_skin(comp, region, P, hip[SIDE]) if bows else None
    if skin is not None:
        near = (P[:, UP] > hip[UP] - 0.20 * s) & (P[:, UP] < hip[UP] + 0.06 * s)
        for k in [k for k in cand if not k.endswith("KeepRigid")]:
            w = fx.clamp4(fx.wrap_shells_to_skin(P, F, cand[k], comp, skin, near, names.index("hips"))[0])
            cand[k + "+bows"] = keep_rigid(judge, comp, cand[k], w)
    layers = fx.Layers(P, F, region, 0.010 * s)
    cross = {k: layers.total(rig, w, names, [pa.POSES[p] for p in pa.HIP_POSES]) for k, w in cand.items()}
    cand = {k: w for k, w in cand.items() if cross[k] <= 1.1 * cross["asIs"] + 3}  # no lining through the trousers
    cost = {k: judge.cost(w) for k, w in cand.items()}
    best = min(cost, key=cost.get)
    if cost[best] > MIN_GAIN * cost["asIs"]:
        best = "asIs"
    elif "solver" in best:
        # About as good: prefer the one that puts less hips weight on the thighs.
        near = [k for k in cost if "solver" in k and cost[k] <= 1.15 * cost[best]]
        up = {k: max([v for v in LIFTS if v and f"Up{v * 1000:.0f}" in k] or [0.0]) for k in near}
        best = max(near, key=lambda k: (up[k], -cost[k]))
    return cand[best], {"chosen": best, "cost": cost, "layersCrossed": cross}


def poke_through(rig, ring, skin, up, poses):
    """Sectors of a collar where the skin or the Head neck comes out over it, at rest and in the poses.

    `ring` and `skin` are lists of (positions, weights, bone names); `up` is the neck axis.
    """
    up = up / np.linalg.norm(up)
    side = np.cross(up, (0.0, 0.0, 1.0))
    side /= np.linalg.norm(side)
    axes = np.array([up, side, np.cross(side, up)])
    rest = np.vstack([p for p, _, _ in ring])
    c = rest.mean(0)
    lo, hi = np.percentile((rest - c) @ up, (2, 98))
    n = 0
    for pose in ({}, *(pa.POSES[k] for k in poses)):
        moved = np.vstack([rig.skin(p, w, b, pose) for p, w, b in ring])
        mc = moved.mean(0)
        u, _, vt = np.linalg.svd((moved - mc).T @ (rest - c))  # undo the rigid motion of the collar
        R = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt
        tops = []
        for q in (moved, np.vstack([rig.skin(p, w, b, pose) for p, w, b in skin])):
            h, x, y = axes @ ((q - mc) @ R).T
            rad = np.hypot(x, y)
            ok = (h > lo) & (h < hi) & (rad < 0.12)
            cell = ((np.arctan2(y, x)[ok] + np.pi) / (2 * np.pi) * 35.999).astype(int) * 3 \
                + np.minimum((h[ok] - lo) / (hi - lo) * 3, 2).astype(int)
            top = np.full(108, np.nan)
            np.fmax.at(top, cell, rad[ok])
            tops.append(top)
        n += int((tops[1] > tops[0] + 0.0003).sum())
    return n


def tune_neck(P, F, W, names, rig, s, head):
    """Rigid collar, kept only if head turns do not get worse. Returns (W, headW or None, newP, report)."""
    if head is None or not {"neck", "head"} <= set(names) & set(head.names):
        return W, None, P, {"chosen": "noHeadMesh"}
    comp = fx.components(len(P), F)
    lab, cnt = np.unique(comp, return_counts=True)
    skin = lab[cnt.argmax()]
    r = fx.lock_neck_ring(P, W, names, comp, skin, rig.pos["neck"], rig.pos["head"], s, UP, SIDE, FWD,
                          head.P, head.W, head.names, head.moved)
    if not r:
        return W, None, P, {"chosen": "noCollar"}
    w, hw, info = r
    ring = info.pop("ring")
    region = (P[:, UP] > rig.pos["neck"][UP] - 0.08 * s)
    poses = ("headTurn", "headTilt")
    judge = Judge(rig, P, F, names, comp, region, poses)
    hE = fx.unique_edges(head.weld[head.F])
    hE = hE[hE[:, 0] != hE[:, 1]]

    newP, info["tuckedNeckVerts"] = fx.tuck_hidden_neck(P, comp, skin, ring, head.P, s, UP, SIDE, FWD)
    rm, sk = np.isin(np.arange(len(P)), ring), comp == skin

    def cost(p, bw, h):
        return {"strain": judge.cost(bw) + int((pa.strain(rig, head.P[head.first], h[head.first], head.names, hE, poses)
                                                > BAD_STRAIN).sum()),
                "pokeThrough": poke_through(rig, [(p[rm], bw[rm], names)], [(p[sk], bw[sk], names), (head.P, h, head.names)],
                                            rig.pos["head"] - rig.pos["neck"], poses)}
    w = fx.clamp4(w)
    c = {"asIs": cost(P, W, head.W), "rigidCollar": cost(newP, w, hw)}
    old, new = c["asIs"], c["rigidCollar"]
    # Skin over the collar is what one sees; strain in the neck hidden under it matters less.
    if not (new["pokeThrough"] < 0.85 * old["pokeThrough"]
            or (new["pokeThrough"] <= old["pokeThrough"] and new["strain"] < old["strain"])):
        return W, None, P, {"chosen": "asIs", "cost": c}
    return w, hw, newP, {"chosen": "rigidCollar", "cost": c, **info}


def run(src, dst, hip_pivot_mm=0.0, elastic_hips=False, jpeg=False, tuck_throat=False, body_only=False):
    if Path(src).resolve() == Path(dst).resolve():
        raise ValueError("dst must differ from src: never overwrite a stable version")
    before = pa.audit(src, body_only)
    g = pp.Glb(src, body_only)
    rep = {"meshes": g.parts, "helperNodesRemoved": pp.drop_helper_nodes(g.j)}
    if hip_pivot_mm:
        pp.lower_hip_pivot(g, pp.world_matrices(g.j), hip_pivot_mm / 1000.0)
    rep["hipPivotMm"] = hip_pivot_mm
    rig = pa.Rig.from_glb(g)
    s = pp.model_scale(*(pp.Mesh(g, k) if g.parts[k] else None for k in ("Body", "Hair", "Head")))
    rep["holesFilled"] = pp.fill_small_holes(g, "Body", s)
    body, hair, head = (pp.Mesh(g, k) if g.parts[k] else None for k in ("Body", "Hair", "Head"))

    body.F, rep["sliversFlipped"] = fx.flip_slivers(body.P, body.F)
    body.write_faces(body.F)
    for nm, m in (("body", body), ("hair", hair)):
        if m is None:
            continue
        N, rep[f"{nm}NormalsRepaired"] = fx.repair_normals(m.P, m.F, m.N, m.weld)
        m.write_normals(N)

    # Solve on position-welded vertices with averaged weights, so no UV seam can open.
    P, F = body.P[body.first], body.weld[body.F]
    W = np.zeros((len(P), body.W.shape[1]))
    np.add.at(W, body.weld, body.W)
    W = fx.clamp4(W)
    W, hw, newP, rep["neck"] = tune_neck(P, F, W, body.names, rig, s, head)
    if hw is not None:
        head.write_weights(hw)
        body.write_positions((newP - P)[body.weld])
    if tuck_throat and head is not None:
        newP, rep["throatVertsTucked"] = fx.tuck_throat(head.P, head.moved, body.P, rig.pos["neck"], rig.pos["head"], s)
        head.write_positions(newP - head.P)
    W, rep["hips"] = tune_hips(P, F, W, body.names, rig, s)
    W, rep["joints"] = pj.tune_joints(P, F, W, body.names, rig, s, Judge, keep_rigid, elastic_hips)
    W, rep["bust"] = pj.tune_bust(P, F, W, body.names, rig, s, Judge, MIN_GAIN)
    rep["bodyWeightsChanged"] = body.write_weights(W[body.weld])

    comp = fx.components(len(P), F)
    lab, cnt = np.unique(comp, return_counts=True)
    if hair is not None:
        mask, rep["buriedHairPiecesHidden"] = fx.buried_hair_components(
            hair.P[hair.first], hair.weld[hair.F], P, F[comp[F[:, 0]] == lab[cnt.argmax()]], s)
        hair.write_faces(hair.F, ~mask[hair.weld[hair.F][:, 0]])
    if jpeg:
        rep["texturesToJpeg"] = pp.jpeg_textures(g)
    g.save(dst)
    after = pa.audit(dst, body_only)
    rep["before"], rep["after"] = before, after
    rep["worse"] = [f"{k}.{p}" for k in ("stretchedEdges", "openSeamsMm", "layersCrossed") for p in after[k]
                    if after[k][p] > before[k][p] * 1.05 + 1]
    rep["checkByHand"] = [m for ok, m in (
        (not after.get("placeholderMeta"), "the VRM name, author and licence are still the exporter's placeholders"),
        (after["slivers"] == 0, f"{after['slivers']} triangles without area left"),
        (abs(after["minY"]) < 0.002, f"lowest point at {after['minY']} m instead of 0"),
        ("skipped" not in rep["joints"], "knees, elbows and armpits were skipped (pip install scipy)"),
        (not rep["worse"], "some pose got worse, see 'worse'"),
    ) if not ok]
    return rep


def summary(name, r):
    b, a = r["before"]["stretchedEdges"], r["after"]["stretchedEdges"]
    return (f"{name}: " + ", ".join(f"{k} {b[k]}->{a[k]}" for k in a if b[k] or a[k])
            + f" | hips={r['hips']['chosen']} neck={r['neck']['chosen']} bust={r['bust']['chosen']} "
            + "joints=" + (",".join(k for k, v in r["joints"].items() if isinstance(v, dict) and v["chosen"] != "asIs") or "asIs") + " | " + ("; ".join(r["checkByHand"]) or "ok"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src"); ap.add_argument("dst"); ap.add_argument("--report")
    ap.add_argument("--batch", action="store_true", help="src and dst are folders; reports are written next to each result")
    ap.add_argument("--hip-pivot-mm", type=float, default=0.0,
                    help="lower the upper_leg joints; cleaner sitting crease, but players without foot correction sink the feet")
    ap.add_argument("--elastic-hips", action="store_true",
                    help="also try the elastic solver on the hips; look at the character sitting, from behind, before keeping it")
    ap.add_argument("--tuck-throat", action="store_true", help="the throat comes out through a high collar: put it behind")
    ap.add_argument("--jpeg-textures", action="store_true", help="save PNG colour textures as JPEG (needs Pillow)")
    ap.add_argument("--body-only", action="store_true", help="go on although clothes are separate meshes (they are not changed)")
    a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else None)  # "--": run by Blender's Python
    if a.batch:
        out = Path(a.dst)
        if out.resolve() == Path(a.src).resolve():
            ap.error("use a different output folder")
        out.mkdir(parents=True, exist_ok=True)
        jobs = [(f, out / f.name, out / (f.name + ".json")) for f in sorted(Path(a.src).iterdir()) if f.suffix.lower() in (".vrm", ".glb")]
    else:
        jobs = [(Path(a.src), Path(a.dst), a.report and Path(a.report))]
    failed = 0
    for f, d, rp in jobs:
        try:
            r = run(f, d, a.hip_pivot_mm, a.elastic_hips, a.jpeg_textures, a.tuck_throat, a.body_only)
        except Unsupported as e:
            print(f"{f.name}: SKIPPED, {e}")
            failed += 1
            continue
        if rp:
            Path(rp).write_text(json.dumps(r, indent=2), encoding="utf-8")
        print(summary(f.name, r))
    raise SystemExit(1 if failed else 0)
