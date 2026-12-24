"""Measure how an exported VRM 1.0 avatar deforms (NumPy only, no Blender).

    python audit.py avatar.vrm [--json out.json]

Skins the mesh in a few stress poses and counts edges that stretch or seams that open.
The numbers are what recipe.py uses to keep a fix or throw it away.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import fixes as fx
import glb as pp

_X, _Y, _Z = (1, 0, 0), (0, 1, 0), (0, 0, 1)
# World axes with the character facing +Z (VRM 1.0), degrees. Children inherit.
POSES = {
    "sit": {"upper_leg.L": (_X, -88), "upper_leg.R": (_X, -88), "lower_leg.L": (_X, 88), "lower_leg.R": (_X, 88)},
    "stride": {"upper_leg.L": (_X, -45), "upper_leg.R": (_X, 25), "lower_leg.L": (_X, 25), "lower_leg.R": (_X, 20)},
    "squat": {"upper_leg.L": (_X, -105), "upper_leg.R": (_X, -105), "lower_leg.L": (_X, 110), "lower_leg.R": (_X, 110)},
    "headTurn": {"neck": (_Y, 15), "head": (_Y, 30)},
    "headTilt": {"neck": (_Z, 8), "head": (_X, -18)},
    "armsDown": {"upper_arm.L": (_Z, -70), "upper_arm.R": (_Z, 70)},
    "twist": {"spine": (_Y, 12), "chest": (_Y, 14)},
    "armsUp": {"upper_arm.L": (_Z, 60), "upper_arm.R": (_Z, -60)},
    "armsForward": {"upper_arm.L": (_Y, -80), "upper_arm.R": (_Y, 80)},
    "elbows": {"lower_arm.L": (_Y, -115), "lower_arm.R": (_Y, 115)},
    "knees": {"lower_leg.L": (_X, 120), "lower_leg.R": (_X, 120)},
    "legsApart": {"upper_leg.L": (_Z, 45), "upper_leg.R": (_Z, -45)},
    "arch": {"spine": (_X, -18), "chest": (_X, -18), "upperChest": (_X, -12)},
    "curl": {"spine": (_X, 22), "chest": (_X, 18), "upperChest": (_X, 12)},
    "bounce": {"Breast_L": (_X, -20), "Breast_R": (_X, 15)},
}
HIP_POSES = ("sit", "stride", "squat")
STRETCH = 3.0  # an edge this many times longer than at rest reads as a tear or a spike


def _rot(axis, deg):
    x, y, z = axis
    t = np.radians(deg)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], float)
    return np.eye(3) + np.sin(t) * k + (1 - np.cos(t)) * k @ k


class Rig:
    """Rest joint positions (glTF axes: +Y up, facing +Z) and parents, by bone name."""

    def __init__(self, pos, parent):
        self.pos, self.parent = pos, parent

    @classmethod
    def from_glb(cls, glb):
        nodes, wm = glb.j["nodes"], pp.world_matrices(glb.j)
        par = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
        return cls({n["name"]: wm[i][:3, 3] for i, n in enumerate(nodes) if n.get("name") and wm[i] is not None},
                   {n["name"]: nodes[par[i]].get("name") if i in par else None for i, n in enumerate(nodes) if n.get("name")})

    def transforms(self, names, pose):
        """Per bone (R, t) so that x' = R x + t, for world-space rest positions x."""
        done = {}

        def solve(b):
            if b is None or b not in self.pos:
                return np.eye(3), np.zeros(3)
            if b not in done:
                R, t = solve(self.parent.get(b))
                if b in pose:
                    r = R @ _rot(*pose[b])
                    p = R @ self.pos[b] + t
                    R, t = r, p - r @ self.pos[b]
                done[b] = (R, t)
            return done[b]
        s = [solve(b) for b in names]
        return np.array([a for a, _ in s]), np.array([b for _, b in s])

    def skin(self, P, W, names, pose):
        R, t = self.transforms(names, pose)
        return np.einsum("vb,bij,vj->vi", W, R, P, optimize=True) + W @ t


def edge_ratios(P, Q, E):
    rest = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1)
    return np.linalg.norm(Q[E[:, 0]] - Q[E[:, 1]], axis=1) / np.maximum(rest, 1e-4)


def strain(rig, P, W, names, E, poses=HIP_POSES):
    """Worst change of length per edge over the poses (0 = rigid)."""
    out = np.zeros(len(E))
    for k in poses:
        r = edge_ratios(P, rig.skin(P, W, names, POSES[k]), E)
        out = np.maximum(out, np.maximum(r, 1 / np.maximum(r, 0.05)) - 1)
    return out


def inseam_height(P, E, hip_x, joint_y, s):
    """Lowest connected bridge between both legs. Thighs that merely touch do not count."""
    a, b = P[E[:, 0]], P[E[:, 1]]
    y = (a[:, 1] + b[:, 1]) / 2
    m = ((a[:, 0] - hip_x) * (b[:, 0] - hip_x) <= 0) & (y > joint_y - 0.22 * s) & (y < joint_y + 0.02 * s)
    m &= 2 * np.abs(a[:, 0] - b[:, 0]) > np.linalg.norm(a - b, axis=1)
    return float(np.percentile(y[m], 3)) if m.sum() >= 6 else None


def audit(path, body_only=False):
    g = pp.Glb(path, body_only)
    rig = Rig.from_glb(g)
    body, hair, head = (pp.Mesh(g, k) if g.parts[k] else None for k in ("Body", "Hair", "Head"))
    s = pp.model_scale(body, hair, head)
    rep = {"file": Path(path).name, "height": round(float(1.65 * s), 3), "minY": round(float(body.P[:, 1].min()), 4)}
    rep["helperMeshes"] = [n["name"] for n in g.j["nodes"] if pp.is_helper(n)]
    rep["slivers"] = int((fx.triangle_heights(body.P, body.F) < 5e-5).sum())
    rep["invertedNormals"] = {k: int(len(fx.inverted_normals(m.P, m.F, m.N)[0])) for k, m in (("body", body), ("hair", hair)) if m}
    P, F, W = body.P[body.first], body.weld[body.F], body.W[body.first]
    E = fx.unique_edges(F)
    E = E[E[:, 0] != E[:, 1]]
    rep["stretchedEdges"], rep["openSeamsMm"], rep["layersCrossed"] = {}, {}, {}
    layers = fx.Layers(P, F, np.ones(len(P), bool), 0.010 * s)
    for k, pose in POSES.items():
        Q = rig.skin(body.P, body.W, body.names, pose)
        rep["stretchedEdges"][k] = int((edge_ratios(P, Q[body.first], E) > STRETCH).sum())
        rep["openSeamsMm"][k] = round(float(np.linalg.norm(Q - Q[body.first][body.weld], axis=1).max() * 1000), 1)
        rep["layersCrossed"][k] = layers.crossed(Q[body.first])
    ul = rig.pos["upper_leg.L"]
    seat = inseam_height(P, E, rig.pos["hips"][0], ul[1], s)
    rep["hipJointAboveInseamMm"] = None if seat is None else round((ul[1] - seat) * 1000)
    vrm = g.j.get("extensions", {}).get("VRMC_vrm", {}).get("meta")
    if vrm is not None:
        rep["placeholderMeta"] = "__CHARAKIT" in json.dumps(vrm)
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src"); ap.add_argument("--json"); ap.add_argument("--body-only", action="store_true")
    a = ap.parse_args()
    out = audit(a.src, a.body_only)
    print(json.dumps(out, indent=2))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=2), encoding="utf-8")
