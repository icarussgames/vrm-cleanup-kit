#!/usr/bin/env python3
"""VRM Cleanup Kit — Generalized Blender 5.x Post-Processing Engine.

Supports BOTH standalone `.vrm` files (imported/exported via the VRM Add-on for Blender)
and `.blend` files (including Charakuru working blends).

Usage:
  blender -b --disable-autoexec --python-exit-code 1 --python scripts/vrm_cleanup.py -- \\
      inspect --input avatar.vrm --out-json out/inspect.json

  blender -b --disable-autoexec --python-exit-code 1 --python scripts/vrm_cleanup.py -- \\
      apply --input avatar.vrm [--config examples/default_config.json] \\
      [--out-vrm out/clean.vrm] [--out-glb out/clean.glb] [--out-blend out/clean.blend] \\
      [--report out/report.json]

  blender -b --disable-autoexec --python-exit-code 1 --python scripts/vrm_cleanup.py -- \\
      convert --input avatar.vrm --out-vrm out/converted.vrm

  blender -b --disable-autoexec --python-exit-code 1 --python scripts/vrm_cleanup.py -- \\
      validate --input out/clean.blend --out-dir out/validation
"""
import argparse
import json
import math
import os
import sys
from collections import defaultdict, deque
from pathlib import Path

import bpy
import bmesh
import numpy as np
from mathutils import Euler, Quaternion, Vector
from mathutils.kdtree import KDTree


# ---------------------------------------------------------------------------
# Scene I/O (Standalone .vrm OR .blend)
# ---------------------------------------------------------------------------
def load_input_scene(input_path):
    p = os.path.abspath(input_path)
    if not os.path.isfile(p):
        raise FileNotFoundError(f"Input file not found: {p}")
    ext = os.path.splitext(p)[1].lower()
    if ext == ".blend":
        bpy.ops.wm.open_mainfile(filepath=p)
    elif ext == ".vrm":
        bpy.ops.wm.read_homefile(use_empty=True)
        if not hasattr(bpy.ops.import_scene, "vrm"):
            raise RuntimeError(
                "VRM Add-on for Blender is not enabled. Enable it in Blender Preferences "
                "and do NOT pass --factory-startup."
            )
        bpy.ops.import_scene.vrm(filepath=p)
    elif ext in (".glb", ".gltf"):
        bpy.ops.wm.read_homefile(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=p)
    else:
        raise ValueError(f"Unsupported input extension {ext!r}. Use .vrm, .blend, or .glb.")
    bpy.context.view_layer.update()


# ---------------------------------------------------------------------------
# Universal Humanoid Bone Resolver (VRM 1.0 -> VRM 0.x -> Common Aliases)
# ---------------------------------------------------------------------------
BONE_ALIASES = {
    "hips": ("hips", "pelvis", "j_bip_c_hips", "mixamorig:hips"),
    "spine": ("spine", "j_bip_c_spine", "mixamorig:spine"),
    "chest": ("chest", "spine1", "j_bip_c_chest", "mixamorig:spine1"),
    "upperChest": ("upperchest", "upper_chest", "spine2", "j_bip_c_upperchest", "mixamorig:spine2"),
    "neck": ("neck", "j_bip_c_neck", "mixamorig:neck"),
    "head": ("head", "j_bip_c_head", "mixamorig:head"),
    "shoulder.L": ("shoulder.l", "leftshoulder", "shoulder_l", "j_bip_l_shoulder", "mixamorig:leftshoulder"),
    "shoulder.R": ("shoulder.r", "rightshoulder", "shoulder_r", "j_bip_r_shoulder", "mixamorig:rightshoulder"),
    "upper_arm.L": ("upper_arm.l", "leftupperarm", "upperarm_l", "j_bip_l_upperarm", "mixamorig:leftarm"),
    "upper_arm.R": ("upper_arm.r", "rightupperarm", "upperarm_r", "j_bip_r_upperarm", "mixamorig:rightarm"),
    "lower_arm.L": ("lower_arm.l", "leftlowerarm", "lowerarm_l", "j_bip_l_lowerarm", "mixamorig:leftforearm"),
    "lower_arm.R": ("lower_arm.r", "rightlowerarm", "lowerarm_r", "j_bip_r_lowerarm", "mixamorig:rightforearm"),
    "hand.L": ("hand.l", "lefthand", "hand_l", "j_bip_l_hand", "mixamorig:lefthand"),
    "hand.R": ("hand.r", "righthand", "hand_r", "j_bip_r_hand", "mixamorig:righthand"),
    "upper_leg.L": ("upper_leg.l", "leftupperleg", "upperleg_l", "thigh.l", "j_bip_l_upperleg", "mixamorig:leftupleg"),
    "upper_leg.R": ("upper_leg.r", "rightupperleg", "upperleg_r", "thigh.r", "j_bip_r_upperleg", "mixamorig:rightupleg"),
    "lower_leg.L": ("lower_leg.l", "leftlowerleg", "lowerleg_l", "shin.l", "j_bip_l_lowerleg", "mixamorig:leftleg"),
    "lower_leg.R": ("lower_leg.r", "rightlowerleg", "lowerleg_r", "shin.r", "j_bip_r_lowerleg", "mixamorig:rightleg"),
    "foot.L": ("foot.l", "leftfoot", "foot_l", "j_bip_l_foot", "mixamorig:leftfoot"),
    "foot.R": ("foot.r", "rightfoot", "foot_r", "j_bip_r_foot", "mixamorig:rightfoot"),
}

VRM1_FIELD_MAP = {
    "hips": "hips",
    "spine": "spine",
    "chest": "chest",
    "upperChest": "upper_chest",
    "neck": "neck",
    "head": "head",
    "shoulder.L": "left_shoulder",
    "shoulder.R": "right_shoulder",
    "upper_arm.L": "left_upper_arm",
    "upper_arm.R": "right_upper_arm",
    "lower_arm.L": "left_lower_arm",
    "lower_arm.R": "right_lower_arm",
    "hand.L": "left_hand",
    "hand.R": "right_hand",
    "upper_leg.L": "left_upper_leg",
    "upper_leg.R": "right_upper_leg",
    "lower_leg.L": "left_lower_leg",
    "lower_leg.R": "right_lower_leg",
    "foot.L": "left_foot",
    "foot.R": "right_foot",
}


def resolve_bone_map(arm):
    """Map canonical keys (hips, upperChest, upper_arm.L, ...) to actual bone names on `arm`."""
    bmap = {}
    bone_names = {b.name for b in arm.data.bones}
    lower_lookup = {b.name.lower(): b.name for b in arm.data.bones}

    # 1. Try VRM 1.0 humanoid metadata
    ext = getattr(arm.data, "vrm_addon_extension", None)
    if ext is not None:
        v1 = getattr(ext, "vrm1", None)
        hb1 = getattr(getattr(v1, "humanoid", None), "human_bones", None) if v1 else None
        if hb1 is not None:
            for canon, field in VRM1_FIELD_MAP.items():
                slot = getattr(hb1, field, None)
                node = getattr(slot, "node", None) if slot else None
                bn = getattr(node, "bone_name", "") if node else ""
                if bn and bn in bone_names:
                    bmap[canon] = bn
        # 2. Try VRM 0.x humanoid metadata
        v0 = getattr(ext, "vrm0", None)
        hb0 = getattr(getattr(v0, "humanoid", None), "human_bones", None) if v0 else None
        if hb0 is not None:
            vrm0_to_canon = {
                "hips": "hips", "spine": "spine", "chest": "chest", "upperChest": "upperChest",
                "neck": "neck", "head": "head",
                "leftShoulder": "shoulder.L", "rightShoulder": "shoulder.R",
                "leftUpperArm": "upper_arm.L", "rightUpperArm": "upper_arm.R",
                "leftLowerArm": "lower_arm.L", "rightLowerArm": "lower_arm.R",
                "leftHand": "hand.L", "rightHand": "hand.R",
                "leftUpperLeg": "upper_leg.L", "rightUpperLeg": "upper_leg.R",
                "leftLowerLeg": "lower_leg.L", "rightLowerLeg": "lower_leg.R",
                "leftFoot": "foot.L", "rightFoot": "foot.R",
            }
            for item in hb0:
                canon = vrm0_to_canon.get(getattr(item, "bone", ""))
                bn = getattr(getattr(item, "node", None), "bone_name", "")
                if canon and canon not in bmap and bn in bone_names:
                    bmap[canon] = bn

    # 3. Alias fallback
    for canon, aliases in BONE_ALIASES.items():
        if canon in bmap:
            continue
        for al in aliases:
            if al in lower_lookup:
                bmap[canon] = lower_lookup[al]
                break
    return bmap


# ---------------------------------------------------------------------------
# Generic Geometry / Weight / Color Utilities
# ---------------------------------------------------------------------------
def get_world_verts(obj):
    mw = np.array(obj.matrix_world, dtype=np.float64)
    co = np.array([v.co[:] for v in obj.data.vertices], dtype=np.float64)
    return (co @ mw[:3, :3].T) + mw[:3, 3]


def smootherstep(e0, e1, x):
    span = e1 - e0
    if abs(span) < 1e-8:
        return np.where(x >= e1, 1.0, 0.0)
    t = np.clip((x - e0) / span, 0.0, 1.0)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def get_comps(obj):
    adj = defaultdict(set)
    for e in obj.data.edges:
        a, b = e.vertices[:]
        adj[a].add(b)
        adj[b].add(a)
    vis = set()
    comps = []
    for i in range(len(obj.data.vertices)):
        if i not in vis:
            c = []
            q = deque([i])
            vis.add(i)
            while q:
                u = q.popleft()
                c.append(u)
                for w in adj[u]:
                    if w not in vis:
                        vis.add(w)
                        q.append(w)
            comps.append(c)
    comps.sort(key=len, reverse=True)
    return comps, adj


def find_avatar_objects():
    arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    if not arm:
        raise RuntimeError("No Armature found in scene.")
    meshes = [
        o for o in bpy.data.objects
        if o.type == "MESH" and o.find_armature() == arm and not o.name.startswith("EA_")
    ]
    if not meshes:
        raise RuntimeError("No skinned avatar meshes found attached to Armature.")

    body = next((o for o in meshes if o.name.lower() == "body"), None)
    head = next((o for o in meshes if o.name.lower() in ("head", "face")), None)
    hair = next((o for o in meshes if o.name.lower() == "hair"), None)

    for o in meshes:
        nl = o.name.lower()
        if not body and ("body" in nl or "torso" in nl):
            body = o
        elif not head and ("head" in nl or "face" in nl):
            head = o
        elif not hair and "hair" in nl:
            hair = o

    # Fallback by shape keys (Head) and vertical span (Body)
    if not head:
        sk_meshes = [o for o in meshes if o.data.shape_keys and len(o.data.shape_keys.key_blocks) > 3]
        if sk_meshes:
            head = max(sk_meshes, key=lambda o: len(o.data.shape_keys.key_blocks))
    if not body:
        cands = [o for o in meshes if o != head and o != hair] or meshes
        body = max(cands, key=lambda o: float(np.ptp(get_world_verts(o)[:, 2])))

    return arm, body, head, hair, meshes


def bone_world(arm, bmap, canon_key, tail=False):
    bname = bmap.get(canon_key)
    if not bname:
        return None
    b = arm.data.bones.get(bname)
    if not b:
        return None
    return arm.matrix_world @ (b.tail_local if tail else b.head_local)


def load_weights(obj):
    vg_names = [g.name for g in obj.vertex_groups]
    W = []
    for v in obj.data.vertices:
        W.append({vg_names[g.group]: g.weight for g in v.groups if g.weight > 1e-6})
    return W


def normalize_clamp(wdict, max_inf=4, fallback_bone="hips"):
    items = [(k, v) for k, v in wdict.items() if v > 1e-5]
    if not items:
        return {fallback_bone: 1.0}
    items.sort(key=lambda kv: -kv[1])
    items = items[:max_inf]
    s = sum(v for _, v in items)
    return {k: v / s for k, v in items}


def write_weights(obj, W, fallback_bone="hips"):
    for d in W:
        for k in d:
            if k not in obj.vertex_groups:
                obj.vertex_groups.new(name=k)
    vg_index = {g.name: g.index for g in obj.vertex_groups}
    n = len(obj.data.vertices)
    for g in obj.vertex_groups:
        g.remove(range(n))
    over4 = bad_norm = 0
    for i, d in enumerate(W):
        nd = normalize_clamp(d, 4, fallback_bone)
        W[i] = nd
        if len(nd) > 4:
            over4 += 1
        if abs(sum(nd.values()) - 1.0) > 1e-3:
            bad_norm += 1
        for k, v in nd.items():
            if v > 1e-5:
                obj.vertex_groups[vg_index[k]].add([i], float(v), "REPLACE")
    return over4, bad_norm


FINGER_TOKENS = ("thumb", "index", "middle", "ring", "little", "toe")


def _is_finger_vert(wdict):
    return any(any(tok in k.lower() for tok in FINGER_TOKENS) and v > 0.15 for k, v in wdict.items())


def prune_micro_shards(body, max_verts=8):
    if body.data.shape_keys:
        return 0
    comps, _ = get_comps(body)
    tiny_v = {v for c in comps if len(c) <= max_verts for v in c}
    if not tiny_v:
        return 0
    bm = bmesh.new()
    bm.from_mesh(body.data)
    bm.verts.ensure_lookup_table()
    del_verts = [bm.verts[i] for i in tiny_v if i < len(bm.verts)]
    if del_verts:
        bmesh.ops.delete(bm, geom=del_verts, context="VERTS")
        bm.to_mesh(body.data)
        body.data.update()
    bm.free()
    return len(del_verts)


def weld_body_uv_splits(body, tol_m=0.00025):
    """Weld exact coincident UV-split vertices on Body (preserves per-loop UVs & materials)."""
    if body.data.shape_keys or tol_m <= 0:
        return {"mergedVerts": 0, "skipped": "has_shape_keys_or_disabled"}
    bm = bmesh.new()
    bm.from_mesh(body.data)
    v_before = len(bm.verts)
    b_before = sum(1 for e in bm.edges if e.is_boundary)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=tol_m)
    for f in bm.faces:
        f.smooth = True
    v_after = len(bm.verts)
    b_after = sum(1 for e in bm.edges if e.is_boundary)
    bm.to_mesh(body.data)
    body.data.update()
    bm.free()
    return {"mergedVerts": v_before - v_after, "boundaryBefore": b_before, "boundaryAfter": b_after}


def refine_coarse_hip_crease(body, arm, bmap, h_scale=1.0, max_edge_m=0.015, passes=2):
    """Locally subdivide overly coarse (>15mm) triangles in the hip-flexor/upper-thigh bend band."""
    if body.data.shape_keys is not None:
        return {"addedVerts": 0, "addedFaces": 0, "skipped": "hasShapeKeys"}
    hips_p = bone_world(arm, bmap, "hips")
    ul_l = bone_world(arm, bmap, "upper_leg.L")
    ul_r = bone_world(arm, bmap, "upper_leg.R")
    if not hips_p or not ul_l or not ul_r:
        return {"addedVerts": 0, "addedFaces": 0}
    hip_j_z = 0.5 * (float(ul_l.z) + float(ul_r.z))
    cx = float(hips_p.x)
    z_lo = hip_j_z - 0.19 * h_scale
    z_hi = float(hips_p.z) + 0.03 * h_scale
    ax_lim = 0.25 * h_scale
    thresh = max_edge_m * h_scale
    mw = body.matrix_world

    bm = bmesh.new()
    bm.from_mesh(body.data)
    v_before = len(bm.verts)
    f_before = len(bm.faces)
    total_split = 0

    for _ in range(max(1, passes)):
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        long_edges = []
        for e in bm.edges:
            p0 = mw @ e.verts[0].co
            p1 = mw @ e.verts[1].co
            zm = 0.5 * (p0.z + p1.z)
            if zm < z_lo or zm > z_hi:
                continue
            xm = 0.5 * (p0.x + p1.x)
            if abs(xm - cx) > ax_lim:
                continue
            if (p0 - p1).length > thresh:
                long_edges.append(e)
        if not long_edges:
            break
        total_split += len(long_edges)
        bmesh.ops.subdivide_edges(
            bm,
            edges=long_edges,
            cuts=1,
            smooth=0.0,
            use_grid_fill=True,
            quad_corner_type="STRAIGHT_CUT",
        )
        ngons = [f for f in bm.faces if len(f.verts) > 4]
        if ngons:
            bmesh.ops.triangulate(bm, faces=ngons)

    for f in bm.faces:
        f.smooth = True
    v_after = len(bm.verts)
    f_after = len(bm.faces)
    if v_after != v_before:
        bm.to_mesh(body.data)
        body.data.update()
    bm.free()
    return {
        "splitEdges": total_split,
        "addedVerts": v_after - v_before,
        "addedFaces": f_after - f_before,
    }


def lock_coincident_seams(bwv, W, tol_m=0.002, fallback_bone="hips"):
    n = len(bwv)
    if n == 0 or tol_m <= 0:
        return 0
    kd = KDTree(n)
    for i in range(n):
        kd.insert(bwv[i], i)
    kd.balance()

    parent = list(range(n))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        for _, j, _ in kd.find_range(bwv[i], tol_m):
            if j > i:
                union(i, j)

    clusters = defaultdict(list)
    for i in range(n):
        clusters[find(i)].append(i)

    locked = 0
    for grp in clusters.values():
        if len(grp) < 2:
            continue
        acc = defaultdict(float)
        inv = 1.0 / len(grp)
        for i in grp:
            for k, v in W[i].items():
                acc[k] += v * inv
        merged = normalize_clamp(dict(acc), 4, fallback_bone)
        for i in grp:
            W[i] = dict(merged)
        locked += 1
    return locked


def harmonize_overlapping_shells(bwv, W, adj, bmap, h_scale=1.0, radius_m=0.022, passes=7):
    """2-hop topological spatial harmonization to eliminate flaking between overlapping shells."""
    n = len(bwv)
    if n == 0 or passes <= 0 or radius_m <= 0:
        return {"coupledVerts": 0, "passes": 0}
    hips_b = bmap.get("hips", "hips")
    ul_l_b = bmap.get("upper_leg.L", "upper_leg.L")
    ul_r_b = bmap.get("upper_leg.R", "upper_leg.R")

    kd = KDTree(n)
    for i in range(n):
        kd.insert(bwv[i], i)
    kd.balance()

    rad = radius_m * h_scale
    sigma = rad * 0.42
    inv_2sig2 = 1.0 / max(1e-8, 2.0 * sigma * sigma)

    two_ring = []
    for i in range(n):
        s = set(adj[i])
        s.add(i)
        for nb in adj[i]:
            s.update(adj[nb])
        two_ring.append(s)

    cross_nbs = {}
    finger_mask = [_is_finger_vert(W[i]) for i in range(n)]
    for i in range(n):
        if finger_mask[i]:
            continue
        xi = bwv[i, 0]
        tr = two_ring[i]
        hits = []
        for _, j, d in kd.find_range(bwv[i], rad):
            if j in tr or finger_mask[j]:
                continue
            xj = bwv[j, 0]
            if (xi > 0.012 * h_scale and xj < -0.012 * h_scale) or (xi < -0.012 * h_scale and xj > 0.012 * h_scale):
                continue
            hits.append((j, math.exp(-(d * d) * inv_2sig2)))
        if hits:
            cross_nbs[i] = hits

    if not cross_nbs:
        return {"coupledVerts": 0, "passes": 0}

    active_set = set(cross_nbs.keys())
    skirt = {nb for i in active_set for nb in adj[i] if nb not in active_set and not finger_mask[nb]}
    work_verts = list(active_set | skirt)

    for _ in range(passes):
        W_next = {}
        for i in work_verts:
            cn = cross_nbs.get(i)
            inbs = [j for j in adj[i] if not finger_mask[j]]
            acc = defaultdict(float)
            if cn:
                w_self = 0.28
                w_cross = 0.56 if inbs else 0.72
                w_intra = 0.16 if inbs else 0.0
                for k, v in W[i].items():
                    acc[k] += v * w_self
                s_c = sum(wt for _, wt in cn)
                if s_c > 1e-8:
                    for j, wt in cn:
                        f = w_cross * (wt / s_c)
                        for k, v in W[j].items():
                            acc[k] += v * f
                if inbs and w_intra > 0:
                    inv = w_intra / len(inbs)
                    for j in inbs:
                        for k, v in W[j].items():
                            acc[k] += v * inv
            else:
                if not inbs:
                    continue
                for k, v in W[i].items():
                    acc[k] += v * 0.55
                inv = 0.45 / len(inbs)
                for j in inbs:
                    for k, v in W[j].items():
                        acc[k] += v * inv

            xi = bwv[i, 0]
            if xi > 0.008 * h_scale and ul_r_b in acc:
                acc[hips_b] += acc.pop(ul_r_b)
            elif xi < -0.008 * h_scale and ul_l_b in acc:
                acc[hips_b] += acc.pop(ul_l_b)
            W_next[i] = normalize_clamp(dict(acc), 4, hips_b)
        for i, d in W_next.items():
            W[i] = d

    return {"coupledVerts": len(cross_nbs), "skirtVerts": len(skirt), "passes": passes}


def count_weight_jumps(body, bwv, W, arm, bmap):
    hips_p = bone_world(arm, bmap, "hips")
    chest_p = bone_world(arm, bmap, "chest") or bone_world(arm, bmap, "spine")
    ua_l = bone_world(arm, bmap, "upper_arm.L")
    if not (hips_p and chest_p and ua_l):
        return {"waist": 0, "crotch": 0, "armpit": 0}
    hips_z, chest_z, sh_z, ua_x = hips_p.z, chest_p.z, ua_l.z, abs(ua_l.x)
    waist_j = crotch_j = armpit_j = 0
    for e in body.data.edges:
        a, b = e.vertices[:]
        zm = 0.5 * (bwv[a, 2] + bwv[b, 2])
        xm = 0.5 * (bwv[a, 0] + bwv[b, 0])
        da, db = W[a], W[b]
        mx = max(abs(da.get(k, 0.0) - db.get(k, 0.0)) for k in set(da) | set(db))
        if mx > 0.50:
            if (hips_z - 0.02) < zm < (chest_z + 0.14) and abs(xm) < 0.17:
                waist_j += 1
            if (hips_z - 0.25) < zm < (hips_z + 0.02) and abs(xm) < 0.13:
                crotch_j += 1
            if (sh_z - 0.22) < zm < (sh_z + 0.08) and (ua_x * 0.55) < abs(xm) < (ua_x + 0.15):
                armpit_j += 1
    return {"waist": waist_j, "crotch": crotch_j, "armpit": armpit_j}


# ---------------------------------------------------------------------------
# Color Space (sRGB <-> CIE Lab D65) + UV Rasterization
# ---------------------------------------------------------------------------
def srgb_to_lin(c):
    return np.where(c <= 0.04045, c / 12.92, ((np.clip(c, 0.0, 1.0) + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * (c ** (1.0 / 2.4)) - 0.055)


M_RGB2XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
], dtype=np.float32)
M_XYZ2RGB = np.linalg.inv(M_RGB2XYZ).astype(np.float32)
D65 = np.array([0.95047, 1.00000, 1.08883], dtype=np.float32)


def srgb_to_lab(rgb):
    lin = srgb_to_lin(rgb)
    xyz = lin @ M_RGB2XYZ.T
    t = xyz / D65
    d = 6.0 / 29.0
    f = np.where(t > d ** 3, np.cbrt(np.maximum(t, 0.0)), t / (3.0 * d * d) + 4.0 / 29.0)
    return np.stack([116.0 * f[..., 1] - 16.0, 500.0 * (f[..., 0] - f[..., 1]), 200.0 * (f[..., 1] - f[..., 2])], axis=-1)


def lab_to_srgb(lab):
    fy = (lab[..., 0] + 16.0) / 116.0
    fx = fy + lab[..., 1] / 500.0
    fz = fy - lab[..., 2] / 200.0
    d = 6.0 / 29.0
    def finv(f):
        return np.where(f > d, f ** 3, 3.0 * d * d * (f - 4.0 / 29.0))
    xyz = np.stack([finv(fx), finv(fy), finv(fz)], axis=-1) * D65
    return lin_to_srgb(xyz @ M_XYZ2RGB.T)


def rasterize_tris_mask(uv_tris, W, H):
    mask = np.zeros((H, W), dtype=bool)
    for tri in uv_tris:
        x0, y0 = tri[0][0] * (W - 1), tri[0][1] * (H - 1)
        x1, y1 = tri[1][0] * (W - 1), tri[1][1] * (H - 1)
        x2, y2 = tri[2][0] * (W - 1), tri[2][1] * (H - 1)
        ix0, ix1 = max(0, int(math.floor(min(x0, x1, x2)))), min(W - 1, int(math.ceil(max(x0, x1, x2))))
        iy0, iy1 = max(0, int(math.floor(min(y0, y1, y2)))), min(H - 1, int(math.ceil(max(y0, y1, y2))))
        if ix1 < ix0 or iy1 < iy0:
            continue
        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-8:
            continue
        xs = np.arange(ix0, ix1 + 1, dtype=np.float32) + 0.5
        ys = np.arange(iy0, iy1 + 1, dtype=np.float32) + 0.5
        gx, gy = np.meshgrid(xs, ys)
        w0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) / denom
        w1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) / denom
        w2 = 1.0 - w0 - w1
        mask[iy0:iy1 + 1, ix0:ix1 + 1] |= (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
    return mask


def dilate_into_margins(rgb, edited_mask, all_uv_mask, iters=4):
    H, W, _ = rgb.shape
    out = rgb.copy()
    filled = edited_mask.copy()
    margin = ~all_uv_mask
    for _ in range(iters):
        acc = np.zeros((H, W, 3), dtype=np.float32)
        cnt = np.zeros((H, W), dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            y0s, y1s = max(0, -dy), H - max(0, dy)
            x0s, x1s = max(0, -dx), W - max(0, dx)
            y0d, y1d = max(0, dy), H - max(0, -dy)
            x0d, x1d = max(0, dx), W - max(0, -dx)
            f = filled[y0s:y1s, x0s:x1s]
            acc[y0d:y1d, x0d:x1d] += np.where(f[:, :, None], out[y0s:y1s, x0s:x1s], 0.0)
            cnt[y0d:y1d, x0d:x1d] += f
        upd = (cnt > 0) & (~filled) & margin
        if not np.any(upd):
            break
        out[upd] = acc[upd] / cnt[upd, None]
        filled |= upd
    return out


def find_basecolor_image(obj, mat_idx=0):
    if not obj or mat_idx >= len(obj.data.materials):
        return None
    mat = obj.data.materials[mat_idx]
    if not mat:
        return None
    ext = getattr(mat, "vrm_addon_extension", None)
    if ext and getattr(ext, "mtoon1", None) and ext.mtoon1.enabled:
        tex = ext.mtoon1.pbr_metallic_roughness.base_color_texture.index.source
        if tex:
            return tex
    if mat.use_nodes and mat.node_tree:
        for n in mat.node_tree.nodes:
            if n.type == "TEX_IMAGE" and n.image:
                return n.image
    return None


def find_upper_body_mat_idx(body, bwv):
    if len(body.data.materials) <= 1:
        return 0
    z_by_mat = defaultdict(list)
    for poly in body.data.polygons:
        z_by_mat[poly.material_index].append(bwv[poly.vertices[0], 2])
    return max(z_by_mat.keys(), key=lambda mi: float(np.median(z_by_mat[mi])))


# ---------------------------------------------------------------------------
# Auto Landmark Detection
# ---------------------------------------------------------------------------
def detect_landmarks(arm, body, head, hair, all_meshes, bmap):
    bwv = get_world_verts(body)
    hwv = get_world_verts(head) if head else bwv
    min_z = float(min(get_world_verts(o)[:, 2].min() for o in all_meshes))
    max_z = float(max(get_world_verts(o)[:, 2].max() for o in all_meshes))
    height = max_z - min_z
    h_scale = height / 1.65

    hips_p = bone_world(arm, bmap, "hips")
    spine_p = bone_world(arm, bmap, "spine") or hips_p
    chest_p = bone_world(arm, bmap, "chest") or spine_p
    uch_p = bone_world(arm, bmap, "upperChest") or bone_world(arm, bmap, "chest", True) or chest_p
    uch_t = bone_world(arm, bmap, "upperChest", True) or bone_world(arm, bmap, "neck") or uch_p
    neck_p = bone_world(arm, bmap, "neck") or uch_t
    head_p = bone_world(arm, bmap, "head") or neck_p
    ua_l = bone_world(arm, bmap, "upper_arm.L")
    ua_r = bone_world(arm, bmap, "upper_arm.R")
    ul_l, ll_l, ft_l = bone_world(arm, bmap, "upper_leg.L"), bone_world(arm, bmap, "lower_leg.L"), bone_world(arm, bmap, "foot.L")
    ul_r, ll_r, ft_r = bone_world(arm, bmap, "upper_leg.R"), bone_world(arm, bmap, "lower_leg.R"), bone_world(arm, bmap, "foot.R")

    def leg_ang(p0, p1):
        if not (p0 and p1):
            return 0.0
        d = p1 - p0
        return math.degrees(math.atan2(d.x, -d.z))

    ul_l_deg, ll_l_deg = leg_ang(ul_l, ll_l), leg_ang(ll_l, ft_l)
    ul_r_deg, ll_r_deg = leg_ang(ul_r, ll_r), leg_ang(ll_r, ft_r)
    avg_ul_out = 0.5 * (ul_l_deg - ul_r_deg)
    avg_ll_out = 0.5 * (ll_l_deg - ll_r_deg)

    # Detect Bust & Glute apexes (Blender Z-up: +X=Left, -Y=Front, +Y=Back)
    z_bust_lo = float(chest_p.z - 0.01 * h_scale)
    z_bust_hi = float(min(neck_p.z - 0.04 * h_scale, uch_t.z + 0.03 * h_scale))
    y_chest_ref = float(uch_p.y)
    bust_apex = {}
    for side, sgn in (("L", +1.0), ("R", -1.0)):
        m = (
            (bwv[:, 0] * sgn > 0.022 * h_scale) & (bwv[:, 0] * sgn < 0.135 * h_scale)
            & (bwv[:, 2] >= z_bust_lo) & (bwv[:, 2] <= z_bust_hi)
            & (bwv[:, 1] < y_chest_ref - 0.025 * h_scale)
        )
        if np.any(m):
            sub = bwv[m]
            bust_apex[side] = sub[np.argsort(sub[:, 1])[:min(6, len(sub))]].mean(axis=0)
        else:
            bust_apex[side] = np.array([sgn * 0.068 * h_scale, y_chest_ref - 0.10 * h_scale, 0.5 * (z_bust_lo + z_bust_hi)])

    z_glute_lo, z_glute_hi = float(hips_p.z - 0.17 * h_scale), float(hips_p.z + 0.06 * h_scale)
    y_hips_ref = float(hips_p.y)
    glute_apex = {}
    for side, sgn in (("L", +1.0), ("R", -1.0)):
        m = (
            (bwv[:, 0] * sgn > 0.018 * h_scale) & (bwv[:, 0] * sgn < 0.150 * h_scale)
            & (bwv[:, 2] >= z_glute_lo) & (bwv[:, 2] <= z_glute_hi)
            & (bwv[:, 1] > y_hips_ref + 0.030 * h_scale)
        )
        if np.any(m):
            sub = bwv[m]
            glute_apex[side] = sub[np.argsort(-sub[:, 1])[:min(6, len(sub))]].mean(axis=0)
        else:
            glute_apex[side] = np.array([sgn * 0.070 * h_scale, y_hips_ref + 0.11 * h_scale, hips_p.z - 0.05 * h_scale])

    neck_verts = bwv[(bwv[:, 2] > neck_p.z - 0.06 * h_scale) & (np.abs(bwv[:, 0]) < 0.075 * h_scale)]
    neck_top_z = float(neck_verts[:, 2].max()) if len(neck_verts) else float(head_p.z)
    head_front = hwv[hwv[:, 1] < head_p.y - 0.02 * h_scale]
    head_chin_z = float(head_front[:, 2].min()) if len(head_front) else float(hwv[:, 2].min())

    sb = arm.data.vrm_addon_extension.spring_bone1 if hasattr(arm.data, "vrm_addon_extension") else None
    existing_springs = [s.vrm_name for s in sb.springs] if sb else []

    b_l_base = [float(bust_apex["L"][0] * 0.84), float(bust_apex["L"][1] + 0.092 * h_scale), float(bust_apex["L"][2] + 0.005 * h_scale)]
    b_l_tip  = [float(bust_apex["L"][0]),        float(bust_apex["L"][1] - 0.004 * h_scale), float(bust_apex["L"][2])]
    g_l_base = [float(glute_apex["L"][0] * 0.90), float(glute_apex["L"][1] - 0.105 * h_scale), float(glute_apex["L"][2] + 0.006 * h_scale)]
    g_l_tip  = [float(glute_apex["L"][0]),        float(glute_apex["L"][1] + 0.004 * h_scale), float(glute_apex["L"][2])]

    need_leg_fix = abs(avg_ul_out) > 2.8 or abs(avg_ll_out) > 3.5
    sug_upper = round(max(0.0, min(5.5, avg_ul_out - 1.5)), 1) if need_leg_fix else 0.0
    sug_lower = round(max(0.0, min(11.0, -(avg_ll_out) + sug_upper)), 1) if need_leg_fix else 0.0

    W = load_weights(body)
    jumps = count_weight_jumps(body, bwv, W, arm, bmap)

    return {
        "meshes": {"body": body.name, "head": head.name if head else None, "hair": hair.name if hair else None},
        "resolvedBones": bmap,
        "bounds": {"minZ": round(min_z, 5), "maxZ": round(max_z, 5), "height": round(height, 5), "hScale": round(h_scale, 4)},
        "counts": {
            "bodyVerts": len(body.data.vertices),
            "bodyTris": sum(len(p.vertices) - 2 for p in body.data.polygons),
            "headVerts": len(head.data.vertices) if head else 0,
            "headShapeKeys": len(head.data.shape_keys.key_blocks) if (head and head.data.shape_keys) else 0,
            "hairVerts": len(hair.data.vertices) if hair else 0,
            "bones": len(arm.data.bones),
        },
        "legAngles": {"upperL": round(ul_l_deg, 2), "lowerL": round(ll_l_deg, 2), "upperR": round(ul_r_deg, 2), "lowerR": round(ll_r_deg, 2)},
        "neck": {"bodyNeckTopZ": round(neck_top_z, 4), "headChinZ": round(head_chin_z, 4)},
        "bustApex": {"L": [round(float(v), 4) for v in bust_apex["L"]], "R": [round(float(v), 4) for v in bust_apex["R"]]},
        "gluteApex": {"L": [round(float(v), 4) for v in glute_apex["L"]], "R": [round(float(v), 4) for v in glute_apex["R"]]},
        "existingSprings": existing_springs,
        "weightJumpsBefore": jumps,
        "defaults": {
            "topology": {
                "pruneMicroShardsMaxVerts": 8,
                "weldUvSplitsMm": 0.25,
                "shellHarmonizeRadiusMm": 22.0,
                "shellHarmonizePasses": 7,
                "coincidentSeamLockMm": 2.0,
            },
            "armpits": {"enabled": True, "diagSlope": 0.34, "blendWidth": round(0.115 * h_scale, 4), "smoothPasses": 6, "bustGuard": True, "stripHeadNeck": True},
            "waist": {"enabled": True, "beltZ": round(float(hips_p.z + 0.025 * h_scale), 4), "bandWidth": round(0.170 * h_scale, 4), "smoothPasses": 4},
            # Off: scripts/recipe solves the hips better from the exported weights
            "crotch": {"enabled": False, "iterations": 18, "weldMm": 2.5},
            "legStraighten": {"enabled": need_leg_fix, "upperInwardDeg": sug_upper, "lowerOutwardDeg": sug_lower},
            "neck": {"cleanShoulderWeights": True, "extEnabled": (body != head), "extHeightMm": 27.0, "forwardSlopeMm": -9.5, "taperTip": 0.48, "neckTaperPct": 0.0, "headSkirtTuckMm": 0.0},
            "skinMatch": {"enabled": (head is not None and head != body), "strength": 0.85, "maxLShift": 10.0, "microGrain": 0.45, "dilatePx": 4, "blushRejectPercentile": 55, "repairSideSeams": True},
            "heightScale": {"enabled": False, "targetHeightM": round(height, 3)},
            "springs": {
                "breasts": {
                    "enabled": True, "mirror": True,
                    "baseL": [round(v, 4) for v in b_l_base], "tipL": [round(v, 4) for v in b_l_tip],
                    "baseR": [round(-b_l_base[0], 4), round(b_l_base[1], 4), round(b_l_base[2], 4)],
                    "tipR": [round(-b_l_tip[0], 4), round(b_l_tip[1], 4), round(b_l_tip[2], 4)],
                    "radiiMm": [round(82.0 * h_scale, 1), round(92.0 * h_scale, 1), round(84.0 * h_scale, 1)],
                    "peakWeight": 0.90, "stiffness": 1.25, "dragForce": 0.14, "gravityPower": 0.07, "hitRadius": 0.024,
                },
                "glutes": {
                    "enabled": True, "mirror": True,
                    "baseL": [round(v, 4) for v in g_l_base], "tipL": [round(v, 4) for v in g_l_tip],
                    "baseR": [round(-g_l_base[0], 4), round(g_l_base[1], 4), round(g_l_base[2], 4)],
                    "tipR": [round(-g_l_tip[0], 4), round(g_l_tip[1], 4), round(g_l_tip[2], 4)],
                    "radiiMm": [round(92.0 * h_scale, 1), round(90.0 * h_scale, 1), round(108.0 * h_scale, 1)],
                    "peakWeight": 0.86, "stiffness": 1.55, "dragForce": 0.16, "gravityPower": 0.06, "hitRadius": 0.024,
                },
            },
        },
    }


# ---------------------------------------------------------------------------
# Full Parameterized Cleanup Pipeline
# ---------------------------------------------------------------------------
def export_vrm(out_vrm, arm, all_meshes):
    if not hasattr(bpy.ops.export_scene, "vrm"):
        raise RuntimeError("VRM Add-on export operator not found.")
    os.makedirs(os.path.dirname(os.path.abspath(out_vrm)), exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True)
    for o in all_meshes:
        o.select_set(True)
    bpy.ops.export_scene.vrm(filepath=os.path.abspath(out_vrm), export_invisibles=False, export_only_selections=True)


def apply_cleanup(config, out_vrm=None, out_glb=None, out_blend=None, report_path=None):
    arm, body, head, hair, all_meshes = find_avatar_objects()
    bmap = resolve_bone_map(arm)
    lm = detect_landmarks(arm, body, head, hair, all_meshes, bmap)
    defaults = lm["defaults"]

    def cfg(section, key):
        return config.get(section, {}).get(key, defaults[section][key])

    def bn(canon):
        return bmap.get(canon, canon)

    hips_b, spine_b, chest_b = bn("hips"), bn("spine"), bn("chest")
    uch_b = bmap.get("upperChest") or chest_b
    neck_b, head_b = bn("neck"), bn("head")
    sh_l_b, sh_r_b = bn("shoulder.L"), bn("shoulder.R")
    ua_l_b, ua_r_b = bn("upper_arm.L"), bn("upper_arm.R")
    la_l_b, la_r_b = bn("lower_arm.L"), bn("lower_arm.R")
    ul_l_b, ul_r_b = bn("upper_leg.L"), bn("upper_leg.R")

    h_scale = lm["bounds"]["hScale"]
    head_verts_orig = len(head.data.vertices) if head else 0
    head_sk_orig = len(head.data.shape_keys.key_blocks) if (head and head.data.shape_keys) else 0

    # Stage 1: Body topological cleanup (UV-preserving coincident weld FIRST so glTF/VRM
    # UV islands reunite with the main mesh before pruning truly detached floating shards)
    weld_res = weld_body_uv_splits(body, tol_m=float(cfg("topology", "weldUvSplitsMm")) / 1000.0)
    pruned_micro = prune_micro_shards(body, max_verts=int(cfg("topology", "pruneMicroShardsMaxVerts")))
    hip_refine_res = refine_coarse_hip_crease(body, arm, bmap, h_scale=h_scale) if cfg("crotch", "enabled") else {"addedVerts": 0, "addedFaces": 0}

    bwv = get_world_verts(body)
    comps, adj = get_comps(body)
    comp_of = {v: ci for ci, c in enumerate(comps) for v in c}

    W = load_weights(body)
    jumps_before = count_weight_jumps(body, bwv, W, arm, bmap)
    report = {
        "meshes": lm["meshes"],
        "steps": {
            "microShardPrune": {"removedVerts": pruned_micro},
            "uvSplitWeld": weld_res,
            "hipCreaseRefine": hip_refine_res,
        },
        "before": {"weightJumps": jumps_before, "height": lm["bounds"]["height"]},
    }

    amw = arm.matrix_world
    ua_l = bone_world(arm, bmap, "upper_arm.L")
    ua_r = bone_world(arm, bmap, "upper_arm.R")
    hips_p = bone_world(arm, bmap, "hips")
    chest_p = bone_world(arm, bmap, "chest") or bone_world(arm, bmap, "spine")
    uch_p = bone_world(arm, bmap, "upperChest") or chest_p
    neck_p = bone_world(arm, bmap, "neck") or uch_p
    head_p = bone_world(arm, bmap, "head") or neck_p

    # Stage 2.1: Armpits & Shoulders + Active Bust/Neck Zero-Bleed Purge
    if cfg("armpits", "enabled") and ua_l and ua_r:
        diag_slope = float(cfg("armpits", "diagSlope"))
        blend_w = float(cfg("armpits", "blendWidth"))
        sm_passes = int(cfg("armpits", "smoothPasses"))
        bust_guard = bool(cfg("armpits", "bustGuard"))
        strip_hn = bool(cfg("armpits", "stripHeadNeck"))

        joint_z = float(ua_l.z)
        joint_x_l, joint_x_r = abs(float(ua_l.x)), abs(float(ua_r.x))
        y_chest_ref = float(uch_p.y)
        ax_min = max(0.064 * h_scale, min(joint_x_l, joint_x_r) * 0.52)
        ax_max = max(joint_x_l, joint_x_r) + 0.16 * h_scale
        z_lo, z_hi = joint_z - 0.24 * h_scale, joint_z + 0.08 * h_scale

        b_x_mid = 0.5 * (abs(lm["bustApex"]["L"][0]) + abs(lm["bustApex"]["R"][0]))
        b_y = min(lm["bustApex"]["L"][1], lm["bustApex"]["R"][1])
        b_z = 0.5 * (lm["bustApex"]["L"][2] + lm["bustApex"]["R"][2])
        b_z_top = max(b_z + 0.072 * h_scale, joint_z - 0.016 * h_scale)
        front_full_y = max(b_y + 0.055 * h_scale, y_chest_ref - 0.032 * h_scale)
        sh_arm_bones = (sh_l_b, sh_r_b, ua_l_b, ua_r_b)

        def bust_exclusion(x, y, z):
            if not bust_guard:
                return 0.0
            ax = abs(x)
            front_g = float(smootherstep(y_chest_ref - 0.005 * h_scale, front_full_y, y))
            lat_outer = max(b_x_mid + 0.058 * h_scale, min(joint_x_l, joint_x_r) * 0.94)
            lat_g = float(smootherstep(lat_outer + 0.028 * h_scale, lat_outer - 0.014 * h_scale, ax))
            z_g = float(smootherstep(b_z - 0.115 * h_scale, b_z - 0.065 * h_scale, z)) * float(smootherstep(b_z_top + 0.030 * h_scale, b_z_top - 0.012 * h_scale, z))
            return front_g * lat_g * z_g

        def neck_exclusion(x, y, z):
            return float(smootherstep(0.088 * h_scale, 0.056 * h_scale, abs(x))) * float(smootherstep(float(neck_p.z) - 0.075 * h_scale, float(neck_p.z) - 0.025 * h_scale, z))

        if strip_hn:
            for i in range(len(W)):
                x, _, _ = bwv[i]
                if abs(x) > 0.085 * h_scale:
                    leaked = W[i].pop(head_b, 0.0) + W[i].pop(neck_b, 0.0)
                    if leaked > 0:
                        tgt = uch_b if abs(x) < 0.115 * h_scale else (sh_l_b if x > 0 else sh_r_b)
                        W[i][tgt] = W[i].get(tgt, 0.0) + leaked

        purged_bust = purged_neck = 0
        for i in range(len(W)):
            x, y, z = bwv[i]
            b_ex, n_ex = bust_exclusion(x, y, z), neck_exclusion(x, y, z)
            ex = max(b_ex, n_ex)
            if ex <= 1e-4:
                continue
            leaked_tot = 0.0
            for b in sh_arm_bones:
                wb = W[i].get(b, 0.0)
                if wb > 1e-5:
                    rm = wb * ex
                    W[i][b] = wb - rm
                    if W[i][b] <= 1e-5:
                        W[i].pop(b, None)
                    leaked_tot += rm
            if leaked_tot > 1e-5:
                if n_ex > b_ex and z > float(neck_p.z) - 0.02 * h_scale:
                    W[i][neck_b] = W[i].get(neck_b, 0.0) + leaked_tot
                    purged_neck += 1
                else:
                    W[i][uch_b] = W[i].get(uch_b, 0.0) + leaked_tot
                    purged_bust += 1

        armpit_verts = []
        for i in range(len(W)):
            x, y, z = bwv[i]
            ax = abs(x)
            if ax < ax_min or ax > ax_max or z < z_lo or z > z_hi:
                continue
            b_ex, n_ex = bust_exclusion(x, y, z), neck_exclusion(x, y, z)
            ex = max(b_ex, n_ex)
            alpha = (
                (1.0 - ex)
                * float(smootherstep(ax_min, ax_min + 0.034 * h_scale, ax))
                * float(smootherstep(ax_max, ax_max - 0.042 * h_scale, ax))
                * float(smootherstep(z_lo, z_lo + 0.055 * h_scale, z))
                * float(smootherstep(z_hi, z_hi - 0.032 * h_scale, z))
            )
            if alpha < 1e-4:
                continue
            armpit_verts.append(i)
            is_l = x > 0
            sh_b, ua_b, la_b = (sh_l_b, ua_l_b, la_l_b) if is_l else (sh_r_b, ua_r_b, la_r_b)
            jx = joint_x_l if is_l else joint_x_r
            w_la = W[i].get(la_b, 0.0)
            budget = 1.0 - w_la
            if budget <= 1e-4:
                continue
            dz_below = max(0.0, joint_z - z)
            u_arm = ax - (jx + diag_slope * dz_below)
            v_arm_mask = float(smootherstep(joint_z - 0.135 * h_scale, joint_z - 0.055 * h_scale, z)) if ax < jx + 0.04 * h_scale else 1.0
            w_ua_raw = float(smootherstep(-blend_w * 0.40, blend_w * 0.60, u_arm)) * v_arm_mask * (1.0 - b_ex)
            sh_lat = float(smootherstep(ax_min + 0.008 * h_scale, jx * 0.92, ax))
            sh_vert = float(smootherstep(joint_z - 0.115 * h_scale, joint_z - 0.040 * h_scale, z))
            sh_front = 1.0 - 0.85 * float(smootherstep(y_chest_ref - 0.010 * h_scale, b_y + 0.065 * h_scale, y)) * float(smootherstep(joint_z - 0.015 * h_scale, joint_z - 0.075 * h_scale, z))
            w_sh_raw = sh_lat * (1.0 - w_ua_raw) * sh_vert * sh_front * (1.0 - ex) * 0.72
            w_torso_raw = max(0.0, 1.0 - w_ua_raw - w_sh_raw)
            tgt_d = {}
            if w_la > 1e-5:
                tgt_d[la_b] = w_la
            if w_ua_raw * budget > 1e-5:
                tgt_d[ua_b] = w_ua_raw * budget
            if w_sh_raw * budget > 1e-5:
                tgt_d[sh_b] = w_sh_raw * budget
            if w_torso_raw * budget > 1e-5:
                tgt_d[uch_b] = w_torso_raw * budget
            bl = defaultdict(float)
            for k, v in W[i].items():
                bl[k] += v * (1.0 - alpha)
            for k, v in tgt_d.items():
                bl[k] += v * alpha
            W[i] = dict(bl)

        if sm_passes > 0 and armpit_verts:
            ap_set = set(armpit_verts)
            ap_border = {nb for i in armpit_verts for nb in adj[i] if nb not in ap_set and bust_exclusion(*bwv[nb]) < 0.75 and neck_exclusion(*bwv[nb]) < 0.75}
            sm_list = list(ap_set | ap_border)
            sm_set = set(sm_list)
            ap_nbs = {i: [j for j in adj[i] if j in sm_set] for i in sm_list}
            for _ in range(sm_passes):
                W_next = {}
                for i in sm_list:
                    nbs = ap_nbs[i]
                    if not nbs:
                        continue
                    acc = defaultdict(float)
                    for k, v in W[i].items():
                        acc[k] += v * 0.48
                    inv = 0.52 / len(nbs)
                    for j in nbs:
                        for k, v in W[j].items():
                            acc[k] += v * inv
                    ex = max(bust_exclusion(*bwv[i]), neck_exclusion(*bwv[i]))
                    if ex > 1e-4:
                        leaked = 0.0
                        for b in sh_arm_bones:
                            wb = acc.get(b, 0.0)
                            if wb > 1e-5:
                                rm = wb * ex
                                acc[b] = wb - rm
                                leaked += rm
                        if leaked > 1e-5:
                            acc[uch_b] += leaked
                    W_next[i] = dict(acc)
                for i, d in W_next.items():
                    W[i] = d

        for i in range(len(W)):
            x, y, z = bwv[i]
            b_ex, n_ex = bust_exclusion(x, y, z), neck_exclusion(x, y, z)
            ex = max(b_ex, n_ex)
            if ex > 0.25:
                leaked = 0.0
                for b in sh_arm_bones:
                    wb = W[i].get(b, 0.0)
                    if wb > 1e-5:
                        rm = wb * ex
                        W[i][b] = wb - rm
                        if W[i][b] <= 1e-5:
                            W[i].pop(b, None)
                        leaked += rm
                if leaked > 1e-5:
                    tgt = neck_b if (n_ex > b_ex and z > float(neck_p.z) - 0.02 * h_scale) else uch_b
                    W[i][tgt] = W[i].get(tgt, 0.0) + leaked

        report["steps"]["armpits"] = {"enabled": True, "affectedVerts": len(armpit_verts), "purgedBustVerts": purged_bust, "purgedNeckVerts": purged_neck}

    # Stage 2.2: C² Continuous Waist / Spine Partition
    if cfg("waist", "enabled") and hips_p and chest_p:
        belt_z = float(cfg("waist", "beltZ"))
        band_w = float(cfg("waist", "bandWidth"))
        w_passes = int(cfg("waist", "smoothPasses"))
        spine_chain = list(dict.fromkeys([hips_b, spine_b, chest_b, uch_b]))
        z_waist_lo, z_waist_hi = belt_z - 0.07 * h_scale, float(neck_p.z - 0.02 * h_scale)
        waist_verts = []
        for i in range(len(W)):
            z = bwv[i, 2]
            if z < z_waist_lo or z > z_waist_hi:
                continue
            S = sum(W[i].get(b, 0.0) for b in spine_chain)
            if S <= 1e-5:
                continue
            waist_verts.append(i)
            for b in spine_chain:
                W[i].pop(b, None)
            p1 = float(smootherstep(belt_z,                 belt_z + band_w,        z))
            p2 = float(smootherstep(belt_z + band_w * 0.40, belt_z + band_w * 1.45, z))
            p3 = float(smootherstep(belt_z + band_w * 0.85, belt_z + band_w * 1.90, z))
            for b, val in ((hips_b, S * (1.0 - p1)), (spine_b, S * max(0.0, p1 - p2)), (chest_b, S * max(0.0, p2 - p3)), (uch_b, S * p3)):
                if val > 1e-5:
                    W[i][b] = W[i].get(b, 0.0) + val

        if w_passes > 0 and waist_verts:
            mid_verts = [i for i in waist_verts if (belt_z - 0.02 * h_scale) < bwv[i, 2] < (float(chest_p.z) + 0.05 * h_scale) and abs(bwv[i, 0]) < 0.16 * h_scale]
            mid_set = set(mid_verts)
            mid_nbs = {i: [j for j in adj[i] if j in mid_set] for i in mid_verts}
            for _ in range(w_passes):
                W_next = {}
                for i in mid_verts:
                    nbs = mid_nbs[i]
                    if not nbs:
                        continue
                    acc = defaultdict(float)
                    for k, v in W[i].items():
                        acc[k] += v * 0.50
                    inv = 0.50 / len(nbs)
                    for j in nbs:
                        for k, v in W[j].items():
                            acc[k] += v * inv
                    W_next[i] = dict(acc)
                for i, d in W_next.items():
                    W[i] = d
        report["steps"]["waist"] = {"enabled": True, "affectedVerts": len(waist_verts), "beltZ": round(belt_z, 4)}

    # Stage 2.3a: Continuous C² Inguinal Hips <-> Upper-Leg Field + Coupled Crotch Smoothing
    ul_l_p = bone_world(arm, bmap, "upper_leg.L")
    ul_r_p = bone_world(arm, bmap, "upper_leg.R")
    hip_j_z = 0.5 * (float(ul_l_p.z) + float(ul_r_p.z)) if (ul_l_p and ul_r_p) else ((float(hips_p.z) - 0.04 * h_scale) if hips_p else 0.9)
    crotch_z = hip_j_z - 0.072 * h_scale
    if hips_p:
        mid_slices = []
        for z_probe in np.linspace(hip_j_z, hip_j_z - 0.16 * h_scale, 25):
            cnt = int(np.sum((np.abs(bwv[:, 2] - z_probe) < 0.008 * h_scale) & (np.abs(bwv[:, 0]) < 0.016 * h_scale)))
            mid_slices.append((float(z_probe), cnt))
        max_mid = max((c for _, c in mid_slices), default=0)
        if max_mid >= 20:
            thresh = max(12, int(max_mid * 0.08))
            last_dense = crotch_z
            for zp, cnt in mid_slices:
                if cnt >= thresh:
                    last_dense = zp
                elif zp < last_dense - 0.015 * h_scale:
                    break
            crotch_z = last_dense

    cx_hip = float(hips_p.x) if hips_p else 0.0

    def _inguinal_hinge_z(x, y):
        ax = abs(x - cx_hip)
        hy = float(hips_p.y) if hips_p else 0.0
        front_t = float(smootherstep(hy + 0.040 * h_scale, hy - 0.040 * h_scale, y))
        rise_f = max(0.085 * h_scale, (hip_j_z - crotch_z) + 0.014 * h_scale)
        rise_b = max(0.060 * h_scale, (hip_j_z - crotch_z) - 0.006 * h_scale)
        z_front = crotch_z - 0.006 * h_scale + rise_f * float(smootherstep(0.024 * h_scale, 0.125 * h_scale, ax))
        z_back = crotch_z + 0.004 * h_scale + rise_b * float(smootherstep(0.024 * h_scale, 0.140 * h_scale, ax))
        return front_t * z_front + (1.0 - front_t) * z_back

    def _inguinal_band(x, y):
        ax = abs(x - cx_hip)
        hy = float(hips_p.y) if hips_p else 0.0
        front_t = float(smootherstep(hy + 0.035 * h_scale, hy - 0.035 * h_scale, y))
        b_front = (0.024 + 0.022 * float(smootherstep(0.032 * h_scale, 0.095 * h_scale, ax))) * h_scale
        b_back = (0.042 + 0.034 * float(smootherstep(0.028 * h_scale, 0.090 * h_scale, ax))) * h_scale
        return front_t * b_front + (1.0 - front_t) * b_back

    def _pelvic_front_anchor(x, y, z):
        ax = abs(x - cx_hip)
        hy = float(hips_p.y) if hips_p else 0.0
        hz = float(hips_p.z) if hips_p else (hip_j_z + 0.04 * h_scale)
        front_t = float(smootherstep(hy + 0.015 * h_scale, hy - 0.025 * h_scale, y))
        pubis = (
            front_t
            * float(smootherstep(0.048 * h_scale, 0.024 * h_scale, ax))
            * float(smootherstep(crotch_z - 0.002 * h_scale, crotch_z + 0.020 * h_scale, z))
        )
        z_top_lo = hz - 0.036 * h_scale + 0.044 * h_scale * float(smootherstep(0.055 * h_scale, 0.140 * h_scale, ax))
        belly_ceil = front_t * float(smootherstep(z_top_lo, z_top_lo + 0.036 * h_scale, z))
        return 1.0 - (1.0 - pubis) * (1.0 - belly_ceil)

    def _thigh_hips_floor(x, y):
        ax = abs(x - cx_hip)
        hy = float(hips_p.y) if hips_p else 0.0
        is_f = y < hy
        lat_t = float(smootherstep(0.032 * h_scale, 0.085 * h_scale, ax))
        z_lo = crotch_z - ((0.036 + 0.024 * lat_t) if is_f else (0.044 + 0.022 * lat_t)) * h_scale
        return z_lo, z_lo + 0.038 * h_scale

    if cfg("crotch", "enabled") and hips_p:
        c_iters = min(6, max(2, int(cfg("crotch", "iterations")) // 3))
        weld_m = float(cfg("crotch", "weldMm")) / 1000.0
        z_cr_lo, z_cr_hi = crotch_z - 0.22 * h_scale, float(hips_p.z) + 0.08 * h_scale
        pelvic_verts = []
        crotch_sub = (hips_b, ul_l_b, ul_r_b)
        for i in range(len(W)):
            x, y, z = bwv[i]
            ax = abs(x - cx_hip)
            if z < z_cr_lo or z > z_cr_hi or ax > 0.25 * h_scale:
                continue
            S = sum(W[i].get(b, 0.0) for b in crotch_sub)
            if S < 1e-4:
                continue
            pelvic_verts.append(i)
            z_h = _inguinal_hinge_z(x, y)
            hb = _inguinal_band(x, y)
            w_hips_raw = float(smootherstep(z_h - hb, z_h + hb, z))
            mid_bridge = (
                float(smootherstep(0.024 * h_scale, 0.005 * h_scale, ax))
                * float(smootherstep(crotch_z - 0.012 * h_scale, crotch_z + 0.020 * h_scale, z))
            )
            p_anc = _pelvic_front_anchor(x, y, z)
            w_h = 1.0 - (1.0 - w_hips_raw) * (1.0 - mid_bridge * 0.88) * (1.0 - p_anc)
            z_fl_lo, z_fl_hi = _thigh_hips_floor(x, y)
            if z < z_fl_hi:
                w_h *= (1.0 - float(smootherstep(z_fl_hi, z_fl_lo, z)))
            w_h = max(0.0, min(1.0, w_h))
            w_l = max(0.0, 1.0 - w_h)
            nd = dict(W[i])
            for b in crotch_sub:
                nd.pop(b, None)
            if w_h * S > 1e-5:
                nd[hips_b] = w_h * S
            if w_l * S > 1e-5:
                dx = x - cx_hip
                if z < crotch_z - 0.004 * h_scale:
                    nd[ul_l_b if dx >= 0.0 else ul_r_b] = w_l * S
                elif dx > 0.005 * h_scale:
                    nd[ul_l_b] = w_l * S
                elif dx < -0.005 * h_scale:
                    nd[ul_r_b] = w_l * S
                else:
                    nd[ul_l_b] = 0.5 * w_l * S
                    nd[ul_r_b] = 0.5 * w_l * S
            W[i] = nd

        band_verts = [
            i for i in pelvic_verts
            if abs(bwv[i, 2] - _inguinal_hinge_z(bwv[i, 0], bwv[i, 1])) < _inguinal_band(bwv[i, 0], bwv[i, 1]) * 1.15
        ]
        band_set = set(band_verts)
        pelvic_nbs = {
            i: set(
                j for j in adj[i]
                if j in band_set
                and not (bwv[i, 2] < crotch_z and bwv[j, 2] < crotch_z and (bwv[i, 0] * bwv[j, 0]) < 0.0)
            )
            for i in band_verts
        }
        if band_verts:
            p_pts = bwv[band_verts]
            for va in band_verts:
                ca = comp_of[va]
                d2 = ((p_pts - bwv[va]) ** 2).sum(axis=1)
                for idx_b in np.where((d2 > 0) & (d2 < weld_m ** 2))[0]:
                    vb = band_verts[int(idx_b)]
                    if comp_of[vb] != ca:
                        if bwv[va, 2] < crotch_z and bwv[vb, 2] < crotch_z and (bwv[va, 0] * bwv[vb, 0]) < 0.0:
                            continue
                        pelvic_nbs[va].add(vb)
                        pelvic_nbs[vb].add(va)
            for _ in range(c_iters):
                W_upd = {}
                for i in band_verts:
                    nbs = pelvic_nbs[i]
                    if not nbs:
                        continue
                    S = sum(W[i].get(b, 0.0) for b in crotch_sub)
                    if S < 1e-4:
                        continue
                    acc = {b: W[i].get(b, 0.0) * 0.55 for b in crotch_sub}
                    inv = 0.45 / len(nbs)
                    for j in nbs:
                        Sj = sum(W[j].get(b, 0.0) for b in crotch_sub)
                        if Sj < 1e-4:
                            continue
                        for b in crotch_sub:
                            acc[b] += (W[j].get(b, 0.0) / Sj) * S * inv
                    x, y, z = bwv[i]
                    if z < crotch_z - 0.004 * h_scale:
                        if x >= 0.0:
                            acc[ul_l_b] += acc[ul_r_b]
                            acc[ul_r_b] = 0.0
                        else:
                            acc[ul_r_b] += acc[ul_l_b]
                            acc[ul_l_b] = 0.0
                    elif x > 0.006 * h_scale:
                        acc[hips_b] += acc[ul_r_b]
                        acc[ul_r_b] = 0.0
                    elif x < -0.006 * h_scale:
                        acc[hips_b] += acc[ul_l_b]
                        acc[ul_l_b] = 0.0
                    p_anc = _pelvic_front_anchor(x, y, z)
                    if p_anc > 1e-4:
                        min_h = p_anc * S
                        if acc[hips_b] < min_h:
                            legs_tot = acc[ul_l_b] + acc[ul_r_b]
                            if legs_tot > 1e-6:
                                take = min(min_h - acc[hips_b], legs_tot)
                                acc[hips_b] += take
                                sc_l = (legs_tot - take) / legs_tot
                                acc[ul_l_b] *= sc_l
                                acc[ul_r_b] *= sc_l
                    nd = dict(W[i])
                    for b in crotch_sub:
                        if acc[b] > 1e-5:
                            nd[b] = acc[b]
                        else:
                            nd.pop(b, None)
                    W_upd[i] = nd
                for i, d in W_upd.items():
                    W[i] = d
        report["steps"]["crotch"] = {"enabled": True, "affectedVerts": len(pelvic_verts), "bandVerts": len(band_verts), "crotchZ": round(crotch_z, 4), "iterations": c_iters}

    # Clean neck shoulder weights with smooth radial C² blend (no rectangular step at |x|=7.7 cm!)
    if cfg("neck", "cleanShoulderWeights") and neck_p and head_p:
        z_nk_lo, z_nk_hi = float(neck_p.z) - 0.055 * h_scale, float(head_p.z) + 0.06 * h_scale
        nk_cleaned = 0
        for i in range(len(W)):
            x, _, z = bwv[i]
            ax = abs(x)
            if z < z_nk_lo - 0.020 * h_scale or z > z_nk_hi or ax > 0.095 * h_scale:
                continue
            alpha_x = float(smootherstep(0.090 * h_scale, 0.052 * h_scale, ax))
            alpha_z = float(smootherstep(z_nk_lo - 0.018 * h_scale, z_nk_lo + 0.020 * h_scale, z))
            alpha = alpha_x * alpha_z
            if alpha <= 1e-4:
                continue
            t_un = float(smootherstep(z_nk_lo, float(neck_p.z), z))
            t_nh = float(smootherstep(float(neck_p.z), float(head_p.z) + 0.015 * h_scale, z))
            w_uc = 1.0 - t_un
            w_hd = t_un * (0.72 * t_nh)
            tgt = {uch_b: w_uc, neck_b: max(0.0, 1.0 - w_uc - w_hd), head_b: w_hd}
            bl = defaultdict(float)
            for k, v in W[i].items():
                bl[k] += v * (1.0 - alpha)
            for k, v in tgt.items():
                if v > 1e-5:
                    bl[k] += v * alpha
            W[i] = dict(bl)
            nk_cleaned += 1
        report["steps"]["neckCleanWeights"] = {"cleanedVerts": nk_cleaned}

    # 2-hop topological cross-shell harmonization + final anatomical zero-bleed guards + coincident seam lock
    shell_res = harmonize_overlapping_shells(
        bwv, W, adj, bmap, h_scale=h_scale,
        radius_m=float(cfg("topology", "shellHarmonizeRadiusMm")) / 1000.0,
        passes=int(cfg("topology", "shellHarmonizePasses")),
    )
    if neck_p and hips_p and chest_p:
        z_nk_base = float(neck_p.z) - 0.055 * h_scale
        z_leg_top = float(hips_p.z) + 0.045 * h_scale
        z_chest_lim = float(chest_p.z)
        for i in range(len(W)):
            x, _, z = bwv[i]
            ax = abs(x)
            nk_out = max(
                float(smootherstep(z_nk_base + 0.012 * h_scale, z_nk_base - 0.015 * h_scale, z)),
                float(smootherstep(0.068 * h_scale, 0.088 * h_scale, ax)),
            )
            if nk_out > 1e-4:
                leaked_nk = 0.0
                for b in (neck_b, head_b):
                    wb = W[i].get(b, 0.0)
                    if wb > 1e-5:
                        rm = wb * nk_out
                        W[i][b] = wb - rm
                        if W[i][b] <= 1e-5:
                            W[i].pop(b, None)
                        leaked_nk += rm
                if leaked_nk > 1e-5:
                    W[i][uch_b] = W[i].get(uch_b, 0.0) + leaked_nk

            if ax < 0.075 * h_scale and z > float(neck_p.z) - 0.055 * h_scale:
                sh_nk = float(smootherstep(0.075 * h_scale, 0.055 * h_scale, ax)) * float(smootherstep(float(neck_p.z) - 0.055 * h_scale, float(neck_p.z) - 0.025 * h_scale, z))
                if sh_nk > 1e-4:
                    leaked_sh = 0.0
                    for b in (sh_l_b, sh_r_b, ua_l_b, ua_r_b):
                        wb = W[i].get(b, 0.0)
                        if wb > 1e-5:
                            rm = wb * sh_nk
                            W[i][b] = wb - rm
                            if W[i][b] <= 1e-5:
                                W[i].pop(b, None)
                            leaked_sh += rm
                    if leaked_sh > 1e-5:
                        tgt = neck_b if z > float(neck_p.z) - 0.02 * h_scale else uch_b
                        W[i][tgt] = W[i].get(tgt, 0.0) + leaked_sh

            if z > z_leg_top - 0.025 * h_scale:
                leg_hi = float(smootherstep(z_leg_top - 0.025 * h_scale, z_leg_top + 0.015 * h_scale, z))
                if leg_hi > 1e-4:
                    leaked_leg = 0.0
                    for b in (ul_l_b, ul_r_b):
                        wb = W[i].get(b, 0.0)
                        if wb > 1e-5:
                            rm = wb * leg_hi
                            W[i][b] = wb - rm
                            if W[i][b] <= 1e-5:
                                W[i].pop(b, None)
                            leaked_leg += rm
                    if leaked_leg > 1e-5:
                        W[i][hips_b] = W[i].get(hips_b, 0.0) + leaked_leg

            if z < crotch_z - 0.004 * h_scale:
                if x >= 0.0 and ul_r_b in W[i]:
                    W[i][ul_l_b] = W[i].get(ul_l_b, 0.0) + W[i].pop(ul_r_b)
                elif x < 0.0 and ul_l_b in W[i]:
                    W[i][ul_r_b] = W[i].get(ul_r_b, 0.0) + W[i].pop(ul_l_b)
            elif x > 0.006 * h_scale and ul_r_b in W[i]:
                W[i][hips_b] = W[i].get(hips_b, 0.0) + W[i].pop(ul_r_b)
            elif x < -0.006 * h_scale and ul_l_b in W[i]:
                W[i][hips_b] = W[i].get(hips_b, 0.0) + W[i].pop(ul_l_b)

            p_anc_post = _pelvic_front_anchor(x, bwv[i, 1], z)
            if p_anc_post > 1e-4:
                leaked_pub = 0.0
                for b in (ul_l_b, ul_r_b):
                    wb = W[i].get(b, 0.0)
                    if wb > 1e-5:
                        rm = wb * p_anc_post
                        W[i][b] = wb - rm
                        if W[i][b] <= 1e-5:
                            W[i].pop(b, None)
                        leaked_pub += rm
                if leaked_pub > 1e-5:
                    W[i][hips_b] = W[i].get(hips_b, 0.0) + leaked_pub

            if z > z_chest_lim - 0.015 * h_scale and hips_b in W[i]:
                hp_hi = float(smootherstep(z_chest_lim - 0.015 * h_scale, z_chest_lim + 0.015 * h_scale, z))
                if hp_hi > 1e-4:
                    rm = W[i][hips_b] * hp_hi
                    W[i][hips_b] -= rm
                    if W[i][hips_b] <= 1e-5:
                        W[i].pop(hips_b, None)
                    W[i][spine_b] = W[i].get(spine_b, 0.0) + rm

            z_floor_lo, z_floor_hi = _thigh_hips_floor(x, bwv[i, 1])
            if z < z_floor_hi and hips_b in W[i]:
                hp_lo = float(smootherstep(z_floor_hi, z_floor_lo, z))
                if hp_lo > 1e-4:
                    rm = W[i][hips_b] * hp_lo
                    W[i][hips_b] -= rm
                    if W[i][hips_b] <= 1e-5:
                        W[i].pop(hips_b, None)
                    tgt_leg = ul_l_b if (x - cx_hip) >= 0 else ul_r_b
                    W[i][tgt_leg] = W[i].get(tgt_leg, 0.0) + rm

    if hips_p:
        crotch_sub_p = (hips_b, ul_l_b, ul_r_b)
        ing_polish_verts = [
            i for i in range(len(W))
            if abs(bwv[i, 0] - cx_hip) < 0.24 * h_scale
            and abs(bwv[i, 2] - _inguinal_hinge_z(bwv[i, 0], bwv[i, 1])) < _inguinal_band(bwv[i, 0], bwv[i, 1]) * 1.35
            and sum(W[i].get(b, 0.0) for b in crotch_sub_p) > 1e-4
        ]
        ing_set = set(ing_polish_verts)
        for _ in range(4):
            W_upd = {}
            for i in ing_polish_verts:
                x, y, z = bwv[i]
                dx = x - cx_hip
                nbs = [
                    j for j in adj[i]
                    if j in ing_set
                    and not (z < crotch_z and bwv[j, 2] < crotch_z and (dx * (bwv[j, 0] - cx_hip)) < 0.0)
                ]
                if not nbs:
                    continue
                S = sum(W[i].get(b, 0.0) for b in crotch_sub_p)
                if S < 1e-4:
                    continue
                acc = {b: W[i].get(b, 0.0) * 0.50 for b in crotch_sub_p}
                inv = 0.50 / len(nbs)
                for j in nbs:
                    Sj = sum(W[j].get(b, 0.0) for b in crotch_sub_p)
                    if Sj < 1e-4:
                        continue
                    for b in crotch_sub_p:
                        acc[b] += (W[j].get(b, 0.0) / Sj) * S * inv
                if z < crotch_z - 0.004 * h_scale:
                    if dx >= 0.0:
                        acc[ul_l_b] += acc[ul_r_b]
                        acc[ul_r_b] = 0.0
                    else:
                        acc[ul_r_b] += acc[ul_l_b]
                        acc[ul_l_b] = 0.0
                elif dx > 0.006 * h_scale:
                    acc[hips_b] += acc[ul_r_b]
                    acc[ul_r_b] = 0.0
                elif dx < -0.006 * h_scale:
                    acc[hips_b] += acc[ul_l_b]
                    acc[ul_l_b] = 0.0
                pa_i = _pelvic_front_anchor(x, y, z)
                if pa_i > 1e-4 and acc[hips_b] < pa_i * S:
                    lt = acc[ul_l_b] + acc[ul_r_b]
                    if lt > 1e-6:
                        tk = min(pa_i * S - acc[hips_b], lt)
                        acc[hips_b] += tk
                        sc_l = (lt - tk) / lt
                        acc[ul_l_b] *= sc_l
                        acc[ul_r_b] *= sc_l
                z_fl_lo, z_fl_hi = _thigh_hips_floor(x, y)
                if z < z_fl_hi and acc[hips_b] > 1e-5:
                    rm = acc[hips_b] * float(smootherstep(z_fl_hi, z_fl_lo, z))
                    acc[hips_b] -= rm
                    acc[ul_l_b if dx >= 0.0 else ul_r_b] += rm
                nd = dict(W[i])
                for b in crotch_sub_p:
                    if acc[b] > 1e-5:
                        nd[b] = acc[b]
                    else:
                        nd.pop(b, None)
                W_upd[i] = nd
            for i, d in W_upd.items():
                W[i] = d

    # Distal Joint Polish: Wrists (lower_arm<->hand), Neck collar, Foot<->Toes, & Inner Crotch Fork
    wrist_verts_tot = 0
    for side in ("L", "R"):
        la_b, hd_b = bn(f"lower_arm.{side}"), bn(f"hand.{side}")
        hp_w = bone_world(arm, bmap, f"hand.{side}")
        ep_w = bone_world(arm, bmap, f"lower_arm.{side}")
        if not (hp_w and ep_w):
            continue
        arm_dir = (hp_w - ep_w)
        if arm_dir.length < 1e-4:
            continue
        arm_dir = np.array(arm_dir.normalized(), dtype=np.float64)
        hp_np = np.array(hp_w, dtype=np.float64)
        w_band = []
        for i in range(len(W)):
            S = W[i].get(la_b, 0.0) + W[i].get(hd_b, 0.0)
            if S < 1e-4:
                continue
            s_proj = float(np.dot(bwv[i] - hp_np, arm_dir))
            if s_proj > 0.038 * h_scale:
                continue
            w_alpha = float(smootherstep(0.038 * h_scale, 0.022 * h_scale, s_proj))
            if w_alpha <= 1e-4:
                continue
            t_hand = float(smootherstep(-0.035 * h_scale, 0.020 * h_scale, s_proj))
            cur_h = W[i].get(hd_b, 0.0) / S
            new_h = cur_h * (1.0 - w_alpha) + t_hand * w_alpha
            new_l = max(0.0, 1.0 - new_h)
            nd = dict(W[i])
            if new_h * S > 1e-5: nd[hd_b] = new_h * S
            else: nd.pop(hd_b, None)
            if new_l * S > 1e-5: nd[la_b] = new_l * S
            else: nd.pop(la_b, None)
            W[i] = nd
            if s_proj >= -0.050 * h_scale:
                w_band.append(i)
        w_set = set(w_band)
        for _ in range(3):
            W_upd = {}
            for i in w_band:
                if _is_finger_vert(W[i]):
                    continue
                nbs = [j for j in adj[i] if j in w_set and not _is_finger_vert(W[j])]
                if not nbs:
                    continue
                S = W[i].get(la_b, 0.0) + W[i].get(hd_b, 0.0)
                if S < 1e-4:
                    continue
                acc_h = (W[i].get(hd_b, 0.0) / S) * 0.50
                cnt = 0
                for j in nbs:
                    Sj = W[j].get(la_b, 0.0) + W[j].get(hd_b, 0.0)
                    if Sj > 1e-4:
                        acc_h += (W[j].get(hd_b, 0.0) / Sj) * 0.50 / len(nbs)
                        cnt += 1
                if cnt == 0:
                    continue
                nd = dict(W[i])
                nh, nl = min(1.0, max(0.0, acc_h)) * S, max(0.0, 1.0 - min(1.0, max(0.0, acc_h))) * S
                if nh > 1e-5: nd[hd_b] = nh
                else: nd.pop(hd_b, None)
                if nl > 1e-5: nd[la_b] = nl
                else: nd.pop(la_b, None)
                W_upd[i] = nd
            for i, d in W_upd.items():
                W[i] = d
        wrist_verts_tot += len(w_band)

    collar_verts = []
    if neck_p:
        z_nk_base_c = float(neck_p.z) - 0.055 * h_scale
        collar_verts = [
            i for i in range(len(W))
            if (z_nk_base_c - 0.025 * h_scale) < bwv[i, 2] < (float(neck_p.z) + 0.04 * h_scale)
            and abs(bwv[i, 0]) < 0.095 * h_scale
        ]
        collar_set = set(collar_verts)
        for _ in range(3):
            W_upd = {}
            for i in collar_verts:
                nbs = [j for j in adj[i] if j in collar_set]
                if not nbs:
                    continue
                acc = defaultdict(float)
                for k, v in W[i].items():
                    acc[k] += v * 0.50
                inv = 0.50 / len(nbs)
                for j in nbs:
                    for k, v in W[j].items():
                        acc[k] += v * inv
                ax = abs(bwv[i, 0])
                if ax > 0.086 * h_scale:
                    leaked = acc.pop(neck_b, 0.0) + acc.pop(head_b, 0.0)
                    if leaked > 1e-5:
                        acc[uch_b] += leaked
                r_nk = math.hypot(bwv[i, 0] - float(neck_p.x), bwv[i, 1] - float(neck_p.y))
                if r_nk < 0.076 * h_scale and bwv[i, 2] > float(neck_p.z) - 0.025 * h_scale:
                    rm_s = float(smootherstep(0.076 * h_scale, 0.068 * h_scale, r_nk))
                    leaked_s = 0.0
                    for b in (sh_l_b, sh_r_b, ua_l_b, ua_r_b):
                        wb = acc.get(b, 0.0)
                        if wb > 1e-5:
                            rm = wb * rm_s
                            acc[b] = wb - rm
                            if acc[b] <= 1e-5:
                                acc.pop(b, None)
                            leaked_s += rm
                    if leaked_s > 1e-5:
                        acc[neck_b] += leaked_s
                W_upd[i] = dict(acc)
            for i, d in W_upd.items():
                W[i] = d

    foot_verts_tot = 0
    for side, sgn in (("L", +1), ("R", -1)):
        ft_b = bn(f"foot.{side}")
        toes_b = next((b.name for b in arm.data.bones if "toe" in b.name.lower() and (b.name.endswith(f".{side}") or b.name.endswith(f"_{side}") or (side == "L" and "left" in b.name.lower()) or (side == "R" and "right" in b.name.lower()))), None)
        if not toes_b:
            continue
        ft_p = bone_world(arm, bmap, f"foot.{side}")
        tb_obj = arm.data.bones.get(toes_b)
        to_p = (arm.matrix_world @ tb_obj.head_local) if tb_obj else None
        to_tail = (arm.matrix_world @ tb_obj.tail_local) if tb_obj else None
        if not (ft_p and to_p):
            continue
        fwd_xy = Vector((to_tail.x - to_p.x, to_tail.y - to_p.y, 0.0)) if to_tail else Vector((0.0, 0.0, 0.0))
        if fwd_xy.length < 1e-4:
            fwd_xy = Vector((to_p.x - ft_p.x, to_p.y - ft_p.y, 0.0))
        if fwd_xy.length < 1e-4:
            continue
        fwd_xy.normalize()
        ft_band = []
        d_toe_map = {}
        z_toe_max = float(to_p.z) + 0.060 * h_scale
        z_toe_full = float(to_p.z) + 0.024 * h_scale
        for i in range(len(W)):
            if bwv[i, 0] * sgn < 0.0:
                continue
            S = W[i].get(ft_b, 0.0) + W[i].get(toes_b, 0.0)
            if S < 1e-4:
                continue
            d_toe = (bwv[i, 0] - float(to_p.x)) * fwd_xy.x + (bwv[i, 1] - float(to_p.y)) * fwd_xy.y
            d_toe_map[i] = d_toe
            z_mask = float(smootherstep(z_toe_max, z_toe_full, bwv[i, 2]))
            t_toe = float(smootherstep(-0.036 * h_scale, 0.042 * h_scale, d_toe)) * z_mask
            nd = dict(W[i])
            if t_toe * S > 1e-5: nd[toes_b] = t_toe * S
            else: nd.pop(toes_b, None)
            if (1.0 - t_toe) * S > 1e-5: nd[ft_b] = (1.0 - t_toe) * S
            else: nd.pop(ft_b, None)
            W[i] = nd
            foot_verts_tot += 1
            if -0.042 * h_scale <= d_toe <= 0.056 * h_scale and bwv[i, 2] <= z_toe_max + 0.015 * h_scale:
                ft_band.append(i)
        ft_set = set(ft_band)
        for _ in range(2):
            W_upd = {}
            for i in ft_band:
                if d_toe_map[i] < -0.036 * h_scale or bwv[i, 2] > z_toe_max:
                    continue
                nbs = [j for j in adj[i] if j in ft_set]
                if not nbs:
                    continue
                S = W[i].get(ft_b, 0.0) + W[i].get(toes_b, 0.0)
                if S < 1e-4:
                    continue
                acc_t = (W[i].get(toes_b, 0.0) / S) * 0.50
                cnt = 0
                for j in nbs:
                    Sj = W[j].get(ft_b, 0.0) + W[j].get(toes_b, 0.0)
                    if Sj > 1e-4:
                        acc_t += (W[j].get(toes_b, 0.0) / Sj) * 0.50 / len(nbs)
                        cnt += 1
                if cnt == 0:
                    continue
                z_mask = float(smootherstep(z_toe_max, z_toe_full, bwv[i, 2]))
                nt = min(1.0, max(0.0, acc_t * z_mask)) * S
                nf = max(0.0, S - nt)
                nd = dict(W[i])
                if nt > 1e-5: nd[toes_b] = nt
                else: nd.pop(toes_b, None)
                if nf > 1e-5: nd[ft_b] = nf
                else: nd.pop(ft_b, None)
                W_upd[i] = nd
            for i, d in W_upd.items():
                W[i] = d

    fork_verts = []
    if hips_p:
        fork_verts = [
            i for i in range(len(W))
            if abs(bwv[i, 0]) < 0.042 * h_scale
            and (crotch_z - 0.045 * h_scale) < bwv[i, 2] < (crotch_z + 0.025 * h_scale)
        ]
        fork_set = set(fork_verts)
        for _ in range(3):
            W_upd = {}
            for i in fork_verts:
                x, y, z = bwv[i]
                nbs = [
                    j for j in adj[i]
                    if j in fork_set
                    and not (z < crotch_z and bwv[j, 2] < crotch_z and (x * bwv[j, 0]) < 0.0)
                ]
                if not nbs:
                    continue
                S = W[i].get(hips_b, 0.0) + W[i].get(ul_l_b, 0.0) + W[i].get(ul_r_b, 0.0)
                if S < 1e-4:
                    continue
                acc = {b: W[i].get(b, 0.0) * 0.50 for b in (hips_b, ul_l_b, ul_r_b)}
                inv = 0.50 / len(nbs)
                for j in nbs:
                    Sj = W[j].get(hips_b, 0.0) + W[j].get(ul_l_b, 0.0) + W[j].get(ul_r_b, 0.0)
                    if Sj < 1e-4:
                        continue
                    for b in (hips_b, ul_l_b, ul_r_b):
                        acc[b] += (W[j].get(b, 0.0) / Sj) * S * inv
                if z < crotch_z - 0.004 * h_scale:
                    if x >= 0.0:
                        acc[ul_l_b] += acc[ul_r_b]
                        acc[ul_r_b] = 0.0
                    else:
                        acc[ul_r_b] += acc[ul_l_b]
                        acc[ul_l_b] = 0.0
                elif x > 0.006 * h_scale:
                    acc[hips_b] += acc[ul_r_b]
                    acc[ul_r_b] = 0.0
                elif x < -0.006 * h_scale:
                    acc[hips_b] += acc[ul_l_b]
                    acc[ul_l_b] = 0.0
                p_anc_f = _pelvic_front_anchor(x, y, z)
                if p_anc_f > 1e-4:
                    min_h = p_anc_f * S
                    if acc[hips_b] < min_h:
                        legs_tot = acc[ul_l_b] + acc[ul_r_b]
                        if legs_tot > 1e-6:
                            take = min(min_h - acc[hips_b], legs_tot)
                            acc[hips_b] += take
                            sc_l = (legs_tot - take) / legs_tot
                            acc[ul_l_b] *= sc_l
                            acc[ul_r_b] *= sc_l
                z_lim_lo, z_lim_hi = _thigh_hips_floor(x, y)
                if z < z_lim_hi and acc[hips_b] > 1e-5:
                    rm = acc[hips_b] * float(smootherstep(z_lim_hi, z_lim_lo, z))
                    acc[hips_b] -= rm
                    acc[ul_l_b if (x - cx_hip) >= 0 else ul_r_b] += rm
                nd = dict(W[i])
                for b in (hips_b, ul_l_b, ul_r_b):
                    if acc[b] > 1e-5: nd[b] = acc[b]
                    else: nd.pop(b, None)
                W_upd[i] = nd
            for i, d in W_upd.items():
                W[i] = d

    report["steps"]["distalPolish"] = {
        "wristVerts": wrist_verts_tot,
        "collarVerts": len(collar_verts),
        "footToesVerts": foot_verts_tot,
        "crotchForkVerts": len(fork_verts),
    }

    seam_tol = float(cfg("topology", "coincidentSeamLockMm")) / 1000.0
    locked_pre = lock_coincident_seams(bwv, W, tol_m=seam_tol, fallback_bone=hips_b)
    report["steps"]["shellHarmonize"] = {**shell_res, "lockedCoincidentClusters": locked_pre}
    over4, bad_norm = write_weights(body, W, fallback_bone=hips_b)

    # Stage 2.3b: Optional Rest Pose Leg Straightening (Body only, flat soles)
    if cfg("legStraighten", "enabled") and not body.data.shape_keys:
        u_deg = float(cfg("legStraighten", "upperInwardDeg"))
        l_deg = float(cfg("legStraighten", "lowerOutwardDeg"))
        ll_l_b, ll_r_b = bn("lower_leg.L"), bn("lower_leg.R")
        ft_l_b, ft_r_b = bn("foot.L"), bn("foot.R")
        if (abs(u_deg) > 0.05 or abs(l_deg) > 0.05) and all(b in arm.pose.bones for b in (ul_l_b, ll_l_b, ft_l_b, ul_r_b, ll_r_b, ft_r_b)):
            f_deg = l_deg - u_deg
            def set_wrot(bname, deg):
                pb, b = arm.pose.bones[bname], arm.data.bones[bname]
                rm = (amw @ b.matrix_local).to_3x3()
                pb.rotation_mode = "QUATERNION"
                pb.rotation_quaternion = (rm.inverted() @ Euler([math.radians(a) for a in deg], "XYZ").to_matrix() @ rm).to_quaternion()

            bpy.ops.object.mode_set(mode="OBJECT")
            for pb in arm.pose.bones:
                pb.rotation_mode = "QUATERNION"
                pb.rotation_quaternion = Quaternion((1, 0, 0, 0))
                pb.location = Vector((0, 0, 0))
            set_wrot(ul_l_b, (0, +u_deg, 0)); set_wrot(ll_l_b, (0, -l_deg, 0)); set_wrot(ft_l_b, (0, +f_deg, 0))
            set_wrot(ul_r_b, (0, -u_deg, 0)); set_wrot(ll_r_b, (0, +l_deg, 0)); set_wrot(ft_r_b, (0, -f_deg, 0))
            bpy.context.view_layer.update()

            deps = bpy.context.evaluated_depsgraph_get()
            posed_verts = np.array([(body.matrix_world @ v.co)[:] for v in body.evaluated_get(deps).data.vertices])
            arm_mod = next(m for m in body.modifiers if m.type == "ARMATURE")
            arm_mod_name = arm_mod.name
            bpy.ops.object.select_all(action="DESELECT")
            body.select_set(True); bpy.context.view_layer.objects.active = body
            bpy.ops.object.modifier_apply(modifier=arm_mod_name)
            bpy.ops.object.select_all(action="DESELECT")
            arm.select_set(True); bpy.context.view_layer.objects.active = arm
            bpy.ops.object.mode_set(mode="POSE"); bpy.ops.pose.armature_apply(selected=False); bpy.ops.object.mode_set(mode="OBJECT")
            new_mod = body.modifiers.new(name=arm_mod_name, type="ARMATURE")
            new_mod.object = arm; new_mod.use_vertex_groups = True
            bpy.context.view_layer.update()
            bake_err = float(np.max(np.linalg.norm(get_world_verts(body) - posed_verts, axis=1)))
            report["steps"]["legStraighten"] = {"enabled": True, "upperDeg": u_deg, "lowerDeg": l_deg, "bakeErrM": round(bake_err, 7)}
            bwv = get_world_verts(body)

    # Stage 2.4: Neck Taper / 4-Ring Skull Extension / Head Lower-Skirt Tuck
    neck_taper_pct = float(cfg("neck", "neckTaperPct"))
    if abs(neck_taper_pct) > 0.2 and neck_p and not body.data.shape_keys:
        bwv = get_world_verts(body)
        mw_mat, mw_inv = body.matrix_world, body.matrix_world.inverted()
        z_t_lo, z_t_hi = float(neck_p.z) - 0.04 * h_scale, lm["neck"]["bodyNeckTopZ"]
        nk_pts = bwv[(bwv[:, 2] >= z_t_lo) & (np.abs(bwv[:, 0]) < 0.075 * h_scale)]
        if len(nk_pts) > 10:
            ctr_x, ctr_y = float(nk_pts[:, 0].mean()), float(nk_pts[:, 1].mean())
            scale_rad = 1.0 - (neck_taper_pct / 100.0)
            for v in body.data.vertices:
                p = mw_mat @ v.co
                if p.z > z_t_lo and abs(p.x - ctr_x) < 0.08 * h_scale:
                    sf = 1.0 + (scale_rad - 1.0) * float(smootherstep(z_t_lo, z_t_hi, p.z))
                    v.co = mw_inv @ Vector((ctr_x + (p.x - ctr_x) * sf, ctr_y + (p.y - ctr_y) * sf, p.z))
            body.data.update()
            report["steps"]["neckTaper"] = {"taperPct": neck_taper_pct}

    if cfg("neck", "extEnabled") and head and head != body and not body.data.shape_keys and neck_p:
        ext_h = float(cfg("neck", "extHeightMm")) / 1000.0
        fwd_y = float(cfg("neck", "forwardSlopeMm")) / 1000.0
        taper_tip = float(cfg("neck", "taperTip"))
        bwv = get_world_verts(body)
        vg_index = {g.name: g.index for g in body.vertex_groups}
        nk_gid, hd_gid = vg_index.get(neck_b), vg_index.get(head_b)

        bm = bmesh.new(); bm.from_mesh(body.data)
        bm.verts.ensure_lookup_table(); bm.edges.ensure_lookup_table(); bm.faces.ensure_lookup_table()
        uv_layer, deform_layer = bm.loops.layers.uv.active, bm.verts.layers.deform.active
        mw_mat, mw_inv = body.matrix_world, body.matrix_world.inverted()
        n_rot = mw_mat.to_3x3().normalized()
        nk_sub = bwv[(bwv[:, 2] > float(neck_p.z) - 0.05 * h_scale) & (np.abs(bwv[:, 0]) < 0.075 * h_scale), 2]
        neck_top_z = float(nk_sub.max()) if len(nk_sub) else float(head_p.z)
        head_chin_z = lm["neck"]["headChinZ"]
        if neck_top_z > head_chin_z + 0.045 * h_scale:
            report["steps"]["neckExtension"] = {
                "enabled": True,
                "skipped": "already_extended_inside_skull",
                "neckTopZ": round(neck_top_z, 4),
                "headChinZ": round(head_chin_z, 4),
            }
            bm.free()
        else:
            cap_faces = [
                f for f in bm.faces
                if (mw_mat @ f.calc_center_median()).z > neck_top_z - 0.012 * h_scale
                and abs((mw_mat @ f.calc_center_median()).x) < 0.068 * h_scale
                and (n_rot @ f.normal).z > 0.55
            ]
            if cap_faces:
                bmesh.ops.delete(bm, geom=cap_faces, context="FACES_ONLY")
                bm.verts.ensure_lookup_table(); bm.edges.ensure_lookup_table()

            rim_edges = [
                e for e in bm.edges
                if e.is_boundary
                and (mw_mat @ e.verts[0].co).z > neck_top_z - 0.018 * h_scale
                and (mw_mat @ e.verts[1].co).z > neck_top_z - 0.018 * h_scale
                and abs((mw_mat @ e.verts[0].co).x) < 0.072 * h_scale
                and abs((mw_mat @ e.verts[1].co).x) < 0.072 * h_scale
            ]
            if len(rim_edges) >= 6:
                rim_verts = list({v for e in rim_edges for v in e.verts})
                rim_ctr = sum((mw_mat @ v.co for v in rim_verts), Vector((0, 0, 0))) / len(rim_verts)
                rim_uv = {}
                if uv_layer:
                    for v in rim_verts:
                        uvs = [l[uv_layer].uv.copy() for l in v.link_loops]
                        rim_uv[v] = sum(uvs, Vector((0, 0))) / len(uvs) if uvs else Vector((0.5, 0.5))
                r_scales = [1.0 - (1.0 - taper_tip) * k for k in (0.10, 0.30, 0.62, 1.0)]
                ring_specs = [
                    (ext_h * 0.25, fwd_y * 0.25, r_scales[0], 0.45, 0.55),
                    (ext_h * 0.50, fwd_y * 0.50, r_scales[1], 0.18, 0.82),
                    (ext_h * 0.75, fwd_y * 0.75, r_scales[2], 0.00, 1.00),
                    (ext_h * 1.00, fwd_y * 1.00, r_scales[3], 0.00, 1.00),
                ]
                cur_edges = rim_edges
                orig_of = {v: v for v in rim_verts}
                neck_mat_idx = rim_edges[0].link_faces[0].material_index if rim_edges[0].link_faces else 0
                for dz, dy, rscale, wn, wh in ring_specs:
                    res = bmesh.ops.extrude_edge_only(bm, edges=cur_edges)
                    geom = res["geom"]
                    new_verts = [g for g in geom if isinstance(g, bmesh.types.BMVert)]
                    new_edges = [g for g in geom if isinstance(g, bmesh.types.BMEdge)]
                    new_faces = [g for g in geom if isinstance(g, bmesh.types.BMFace)]
                    new_vset = set(new_verts)
                    for v_new in new_verts:
                        v_old = next((e.other_vert(v_new) for e in v_new.link_edges if e.other_vert(v_new) not in new_vset and e.other_vert(v_new) in orig_of), None)
                        if v_old is not None:
                            v_orig = orig_of[v_old]
                            orig_of[v_new] = v_orig
                            p0 = mw_mat @ v_orig.co
                            rad_v = Vector((p0.x - rim_ctr.x, p0.y - rim_ctr.y, 0.0)) * rscale
                            v_new.co = mw_inv @ Vector((rim_ctr.x + rad_v.x, rim_ctr.y + rad_v.y + dy, p0.z + dz))
                            if deform_layer:
                                dvert = v_new[deform_layer]; dvert.clear()
                                if wn > 1e-5 and nk_gid is not None:
                                    dvert[nk_gid] = wn
                                if wh > 1e-5 and hd_gid is not None:
                                    dvert[hd_gid] = wh
                    for f in new_faces:
                        f.material_index = neck_mat_idx; f.smooth = True
                        if uv_layer:
                            for l in f.loops:
                                vo = orig_of.get(l.vert)
                                if vo in rim_uv:
                                    l[uv_layer].uv = rim_uv[vo].copy()
                    cur_edges = [e for e in new_edges if e.verts[0] in new_vset and e.verts[1] in new_vset]
                cap_res = bmesh.ops.contextual_create(bm, geom=cur_edges)
                for f in cap_res.get("faces", []):
                    f.material_index = neck_mat_idx; f.smooth = True
                    if uv_layer:
                        for l in f.loops:
                            vo = orig_of.get(l.vert)
                            if vo in rim_uv:
                                l[uv_layer].uv = rim_uv[vo].copy()
                bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
                bm.to_mesh(body.data); body.data.update()
                report["steps"]["neckExtension"] = {"enabled": True, "rimEdges": len(rim_edges), "removedCapFaces": len(cap_faces), "extHeightMm": ext_h * 1000.0}
            bm.free()

    tuck_mm = float(cfg("neck", "headSkirtTuckMm"))
    if tuck_mm > 0.5 and head and head.data.shape_keys and neck_p and head_p:
        hwv = get_world_verts(head)
        hmw, hmwi = head.matrix_world, head.matrix_world.inverted()
        basis_kb = head.data.shape_keys.key_blocks[0]
        ea_kbs = list(head.data.shape_keys.key_blocks)[1:]
        chin_cut = lm["neck"]["headChinZ"] + 0.004 * h_scale
        tuck_m = tuck_mm / 1000.0
        tucked = 0
        for i in range(len(head.data.vertices)):
            p = hwv[i]
            if p[2] > chin_cut or p[1] < float(head_p.y) - 0.03 * h_scale:
                continue
            if ea_kbs and max((kb.data[i].co - basis_kb.data[i].co).length for kb in ea_kbs) > 1e-4:
                continue
            rad = Vector((p[0] - float(neck_p.x), p[1] - float(neck_p.y), 0.0))
            if rad.length < 0.01:
                continue
            delta_w = -rad.normalized() * min(tuck_m, rad.length * 0.55)
            for kb in head.data.shape_keys.key_blocks:
                kb.data[i].co = hmwi @ ((hmw @ kb.data[i].co) + delta_w)
            head.data.vertices[i].co = basis_kb.data[i].co.copy()
            tucked += 1
        head.data.update()
        report["steps"]["headSkirtTuck"] = {"tuckMm": tuck_mm, "tuckedVerts": tucked}

    # Stage 2.5: Blush-Rejected CIE Lab Skin Tone Match
    if cfg("skinMatch", "enabled") and head and head != body and head_p:
        strength = float(cfg("skinMatch", "strength"))
        max_l_shift = float(cfg("skinMatch", "maxLShift"))
        grain_amp = float(cfg("skinMatch", "microGrain"))
        dil_px = int(cfg("skinMatch", "dilatePx"))
        blush_pct = float(cfg("skinMatch", "blushRejectPercentile"))

        bwv, hwv = get_world_verts(body), get_world_verts(head)
        head_img = find_basecolor_image(head, 0)
        ub_mi = find_upper_body_mat_idx(body, bwv)
        ub_img = find_basecolor_image(body, ub_mi)

        if head_img and ub_img and head_img != ub_img and strength > 1e-3:
            HW, HH = head_img.size[0], head_img.size[1]
            head_px = np.array(head_img.pixels[:], dtype=np.float32).reshape(HH, HW, 4)
            head.data.calc_loop_triangles()
            h_uv = head.data.uv_layers.active.data
            h_comps, _ = get_comps(head)
            h_skin_set = set(h_comps[0])
            hc_x, hc_y, hc_z = float(head_p.x), float(head_p.y), float(head_p.z)
            face_tris = [
                [h_uv[li].uv[:] for li in tri.loops]
                for tri in head.data.loop_triangles
                if all(v in h_skin_set for v in tri.vertices)
                and (ctr := hwv[list(tri.vertices)].mean(axis=0))[1] < hc_y - 0.015 * h_scale
                and (hc_z - 0.02 * h_scale) < ctr[2] < (hc_z + 0.13 * h_scale)
                and abs(ctr[0] - hc_x) < 0.065 * h_scale
            ]
            face_mask = rasterize_tris_mask(face_tris, HW, HH)
            if np.any(face_mask):
                face_lab = srgb_to_lab(head_px[face_mask, :3])
                clean_f = (face_lab[:, 0] > 42) & (face_lab[:, 0] < 95) & (face_lab[:, 1] > 1) & (face_lab[:, 1] < 22) & (face_lab[:, 2] > 2) & (face_lab[:, 2] < 26)
                if clean_f.sum() > 80:
                    fl_clean = face_lab[clean_f]
                    a_cut = float(np.percentile(fl_clean[:, 1], blush_pct))
                    neutral_f = fl_clean[fl_clean[:, 1] <= a_cut]
                    target_lab = np.median(neutral_f if len(neutral_f) > 50 else fl_clean, axis=0)

                    UW, UH = ub_img.size[0], ub_img.size[1]
                    ub_px = np.array(ub_img.pixels[:], dtype=np.float32).reshape(UH, UW, 4)
                    ub_rgb = ub_px[:, :, :3].copy()
                    body.data.calc_loop_triangles()
                    b_uv = body.data.uv_layers.active.data
                    ub_all_tris = [[b_uv[li].uv[:] for li in tri.loops] for tri in body.data.loop_triangles if tri.material_index == ub_mi]
                    ub_all_mask = rasterize_tris_mask(ub_all_tris, UW, UH)

                    px_rgb = ub_rgb[ub_all_mask]
                    px_lab = srgb_to_lab(px_rgb)
                    cmax, cmin = px_rgb.max(axis=1), px_rgb.min(axis=1)
                    sat = np.where(cmax > 1e-5, (cmax - cmin) / np.maximum(cmax, 1e-5), 0.0)
                    ab_dist = np.sqrt((px_lab[:, 1] - target_lab[1]) ** 2 + (px_lab[:, 2] - target_lab[2]) ** 2)
                    w_skin = (
                        smootherstep(0.085, 0.145, sat)
                        * (1.0 - smootherstep(0.42, 0.55, sat))
                        * (1.0 - smootherstep(10.0, 19.0, ab_dist))
                        * smootherstep(35.0, 50.0, px_lab[:, 0])
                        * (1.0 - smootherstep(91.0, 96.0, px_lab[:, 0]))
                    )
                    clean_b = w_skin > 0.75
                    if clean_b.sum() > 250:
                        src_med = np.median(px_lab[clean_b], axis=0)
                        de_before = float(np.linalg.norm(src_med - target_lab))
                        delta = (target_lab - src_med) * strength
                        delta[0] = float(np.clip(delta[0], -max_l_shift, max_l_shift))
                        hi_guard = 1.0 - 0.45 * smootherstep(85.0, 95.0, px_lab[:, 0])
                        new_lab = px_lab.copy()
                        new_lab[:, 0] += w_skin * delta[0] * hi_guard
                        new_lab[:, 1] += w_skin * delta[1]
                        new_lab[:, 2] += w_skin * delta[2]
                        if grain_amp > 1e-3:
                            rng = np.random.default_rng(42)
                            n_px = len(px_lab)
                            new_lab[:, 0] += w_skin * rng.normal(0.0, grain_amp, n_px)
                            new_lab[:, 1] += w_skin * rng.normal(0.0, grain_amp * 0.28, n_px)
                            new_lab[:, 2] += w_skin * rng.normal(0.0, grain_amp * 0.28, n_px)
                        new_rgb = lab_to_srgb(new_lab)
                        ub_rgb[ub_all_mask] = new_rgb
                        edited_m = np.zeros((UH, UW), dtype=bool)
                        edited_m[ub_all_mask] = w_skin > 0.05
                        if dil_px > 0:
                            ub_rgb = dilate_into_margins(ub_rgb, edited_m, ub_all_mask, iters=dil_px)
                        ub_px[:, :, :3] = np.clip(ub_rgb, 0.0, 1.0)
                        ub_img.pixels.foreach_set(ub_px.ravel())
                        ub_img.update(); ub_img.pack()
                        de_after = float(np.linalg.norm(np.median(srgb_to_lab(new_rgb)[clean_b], axis=0) - target_lab))
                        extra_mats = []
                        seen_imgs = {head_img, ub_img}
                        for mi in range(len(body.data.materials)):
                            if mi == ub_mi:
                                continue
                            m_img = find_basecolor_image(body, mi)
                            if not m_img or m_img in seen_imgs:
                                continue
                            seen_imgs.add(m_img)
                            MW, MH = m_img.size[0], m_img.size[1]
                            m_tris = [[b_uv[li].uv[:] for li in tri.loops] for tri in body.data.loop_triangles if tri.material_index == mi]
                            if not m_tris:
                                continue
                            m_mask = rasterize_tris_mask(m_tris, MW, MH)
                            if not np.any(m_mask):
                                continue
                            m_px = np.array(m_img.pixels[:], dtype=np.float32).reshape(MH, MW, 4)
                            m_rgb = m_px[:, :, :3].copy()
                            m_prgb = m_rgb[m_mask]
                            m_plab = srgb_to_lab(m_prgb)
                            mcmax, mcmin = m_prgb.max(axis=1), m_prgb.min(axis=1)
                            msat = np.where(mcmax > 1e-5, (mcmax - mcmin) / np.maximum(mcmax, 1e-5), 0.0)
                            mab_dist = np.sqrt((m_plab[:, 1] - target_lab[1]) ** 2 + (m_plab[:, 2] - target_lab[2]) ** 2)
                            mw_skin = (
                                smootherstep(0.085, 0.145, msat)
                                * (1.0 - smootherstep(0.42, 0.55, msat))
                                * (1.0 - smootherstep(10.0, 19.0, mab_dist))
                                * smootherstep(35.0, 50.0, m_plab[:, 0])
                                * (1.0 - smootherstep(91.0, 96.0, m_plab[:, 0]))
                            )
                            m_clean = mw_skin > 0.75
                            if int(m_clean.sum()) <= 250:
                                continue
                            m_hi_guard = 1.0 - 0.45 * smootherstep(85.0, 95.0, m_plab[:, 0])
                            m_new_lab = m_plab.copy()
                            m_new_lab[:, 0] += mw_skin * delta[0] * m_hi_guard
                            m_new_lab[:, 1] += mw_skin * delta[1]
                            m_new_lab[:, 2] += mw_skin * delta[2]
                            if grain_amp > 1e-3:
                                rng_m = np.random.default_rng(43 + mi)
                                nm = len(m_plab)
                                m_new_lab[:, 0] += mw_skin * rng_m.normal(0.0, grain_amp, nm)
                                m_new_lab[:, 1] += mw_skin * rng_m.normal(0.0, grain_amp * 0.28, nm)
                                m_new_lab[:, 2] += mw_skin * rng_m.normal(0.0, grain_amp * 0.28, nm)
                            m_new_rgb = lab_to_srgb(m_new_lab)
                            m_rgb[m_mask] = m_new_rgb
                            m_edited = np.zeros((MH, MW), dtype=bool)
                            m_edited[m_mask] = mw_skin > 0.05
                            if dil_px > 0:
                                m_rgb = dilate_into_margins(m_rgb, m_edited, m_mask, iters=dil_px)
                            m_px[:, :, :3] = np.clip(m_rgb, 0.0, 1.0)
                            m_img.pixels.foreach_set(m_px.ravel())
                            m_img.update(); m_img.pack()
                            m_after = np.median(srgb_to_lab(m_new_rgb)[m_clean], axis=0)
                            extra_mats.append({
                                "image": m_img.name,
                                "matchedPx": int(m_clean.sum()),
                                "dEAfter": round(float(np.linalg.norm(m_after - target_lab)), 2),
                            })
                        report["steps"]["skinMatch"] = {
                            "enabled": True,
                            "dEBefore": round(de_before, 2),
                            "dEAfter": round(de_after, 2),
                            "matchedPx": int(clean_b.sum()),
                            "extraMaterials": extra_mats,
                        }
                    if cfg("skinMatch", "repairSideSeams") is not False:
                        n_rot_s = body.matrix_world.to_3x3().normalized()
                        v_ny = np.array([abs((n_rot_s @ v.normal).normalized().y) for v in body.data.vertices], dtype=np.float32)

                        def _rasterize_ny(tris_uv_ny, W_r, H_r):
                            val_img = np.ones((H_r, W_r), dtype=np.float32)
                            cov_m = np.zeros((H_r, W_r), dtype=bool)
                            for (u0, v0, s0), (u1, v1, s1), (u2, v2, s2) in tris_uv_ny:
                                x0, y0 = u0 * (W_r - 1), v0 * (H_r - 1)
                                x1, y1 = u1 * (W_r - 1), v1 * (H_r - 1)
                                x2, y2 = u2 * (W_r - 1), v2 * (H_r - 1)
                                xmin = max(0, int(np.floor(min(x0, x1, x2))))
                                xmax = min(W_r - 1, int(np.ceil(max(x0, x1, x2))))
                                ymin = max(0, int(np.floor(min(y0, y1, y2))))
                                ymax = min(H_r - 1, int(np.ceil(max(y0, y1, y2))))
                                if xmax < xmin or ymax < ymin: continue
                                denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
                                if abs(denom) < 1e-8: continue
                                inv_d = 1.0 / denom
                                xs = np.arange(xmin, xmax + 1, dtype=np.float32)[None, :]
                                ys = np.arange(ymin, ymax + 1, dtype=np.float32)[:, None]
                                w0 = ((y1 - y2) * (xs - x2) + (x2 - x1) * (ys - y2)) * inv_d
                                w1 = ((y2 - y0) * (xs - x2) + (x0 - x2) * (ys - y2)) * inv_d
                                w2 = 1.0 - w0 - w1
                                inside = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
                                if not np.any(inside): continue
                                sub_v = val_img[ymin:ymax+1, xmin:xmax+1]
                                sub_c = cov_m[ymin:ymax+1, xmin:xmax+1]
                                interp = w0 * s0 + w1 * s1 + w2 * s2
                                sub_v[inside] = np.where(sub_c[inside], np.minimum(sub_v[inside], interp[inside]), interp[inside])
                                sub_c[inside] = True
                            return val_img, cov_m

                        def _box_blur_3x(arr, r):
                            out = arr.astype(np.float32, copy=True)
                            r = int(r)
                            if r < 1: return out
                            k = 2 * r + 1
                            for _ in range(3):
                                p = np.pad(out, ((0, 0), (r, r)), mode="edge")
                                c = np.pad(np.cumsum(p, axis=1, dtype=np.float64), ((0, 0), (1, 0)), mode="constant")
                                out = ((c[:, k:] - c[:, :-k]) / k).astype(np.float32)
                                p = np.pad(out, ((r, r), (0, 0)), mode="edge")
                                c = np.pad(np.cumsum(p, axis=0, dtype=np.float64), ((1, 0), (0, 0)), mode="constant")
                                out = ((c[k:, :] - c[:-k, :]) / k).astype(np.float32)
                            return out

                        def _fast_blur(arr, rad_4k):
                            Hs, Ws = arr.shape
                            step = 4 if (Hs >= 2048 and Ws >= 2048) else 1
                            if step > 1:
                                hs, ws = Hs // step, Ws // step
                                small = arr[:hs*step, :ws*step].reshape(hs, step, ws, step).mean(axis=(1, 3))
                                b = _box_blur_3x(small, max(1, int(round(rad_4k / step))))
                                y_s = np.linspace(0, hs - 1, Hs, dtype=np.float32)
                                x_s = np.linspace(0, ws - 1, Ws, dtype=np.float32)
                                yi0 = np.floor(y_s).astype(np.int32); yi1 = np.minimum(yi0 + 1, hs - 1)
                                wy = (y_s - yi0)[:, None]
                                tmp = b[yi0, :] * (1.0 - wy) + b[yi1, :] * wy
                                xi0 = np.floor(x_s).astype(np.int32); xi1 = np.minimum(xi0 + 1, ws - 1)
                                wx = (x_s - xi0)[None, :]
                                return tmp[:, xi0] * (1.0 - wx) + tmp[:, xi1] * wx
                            return _box_blur_3x(arr, rad_4k)

                        seam_rep = []
                        seen_s_imgs = {head_img}
                        for mi in range(len(body.data.materials)):
                            m_img = find_basecolor_image(body, mi)
                            if not m_img or m_img in seen_s_imgs: continue
                            seen_s_imgs.add(m_img)
                            MW, MH = m_img.size[0], m_img.size[1]
                            tris_ny = [
                                (
                                    (b_uv[tri.loops[0]].uv[0], b_uv[tri.loops[0]].uv[1], float(v_ny[tri.vertices[0]])),
                                    (b_uv[tri.loops[1]].uv[0], b_uv[tri.loops[1]].uv[1], float(v_ny[tri.vertices[1]])),
                                    (b_uv[tri.loops[2]].uv[0], b_uv[tri.loops[2]].uv[1], float(v_ny[tri.vertices[2]])),
                                )
                                for tri in body.data.loop_triangles if tri.material_index == mi
                            ]
                            if not tris_ny: continue
                            ny_map, cov_m = _rasterize_ny(tris_ny, MW, MH)
                            if not np.any(cov_m): continue
                            m_px = np.array(m_img.pixels[:], dtype=np.float32).reshape(MH, MW, 4)
                            m_rgb = m_px[:, :, :3].copy()
                            prgb = m_rgb[cov_m]
                            plab = srgb_to_lab(prgb)
                            pny = ny_map[cov_m]
                            mcmax, mcmin = prgb.max(axis=1), prgb.min(axis=1)
                            psat = np.where(mcmax > 1e-5, (mcmax - mcmin) / np.maximum(mcmax, 1e-5), 0.0)
                            fb_clean = (
                                (pny > 0.65)
                                & (plab[:, 0] > 62) & (plab[:, 0] < 95)
                                & (plab[:, 1] > 3) & (plab[:, 1] < 16)
                                & (plab[:, 2] > 2) & (plab[:, 2] < 16)
                                & (psat > 0.08) & (psat < 0.42)
                            )
                            if int(fb_clean.sum()) < 500: continue
                            ref_lab = np.median(plab[fb_clean], axis=0)
                            hue_deg = np.degrees(np.arctan2(plab[:, 2], np.maximum(plab[:, 1], 0.1)))
                            excess_a = plab[:, 1] - ref_lab[1]
                            excess_b = plab[:, 2] - ref_lab[2]
                            g_ny = 1.0 - smootherstep(0.18, 0.78, pny)
                            g_red_spill = smootherstep(6.5, 13.0, excess_a) * (1.0 - smootherstep(0.50, 0.92, pny))
                            g_geo = np.maximum(g_ny, g_red_spill)
                            g_hue = smootherstep(12.0, 22.0, hue_deg) * (1.0 - smootherstep(48.0, 58.0, hue_deg))
                            g_lum = smootherstep(32.0, 46.0, plab[:, 0]) * (1.0 - smootherstep(91.0, 96.0, plab[:, 0]))
                            g_sat = 1.0 - smootherstep(0.62, 0.78, psat)
                            g_chroma = smootherstep(1.8, 6.5, excess_a)
                            w_seam = g_geo * g_hue * g_lum * g_sat * g_chroma
                            n_seam = int((w_seam > 0.15).sum())
                            if n_seam < 500: continue
                            new_lab = plab.copy()
                            new_lab[:, 1] = plab[:, 1] - w_seam * (excess_a * 0.94)
                            new_lab[:, 2] = plab[:, 2] - w_seam * (excess_b * 0.94)
                            nat_L = ref_lab[0] - 2.0 * g_ny
                            l_deficit = np.maximum(0.0, nat_L - plab[:, 0])
                            l_str = np.clip(w_seam * smootherstep(1.8, 7.5, excess_a) * 0.90, 0.0, 0.94)
                            new_lab[:, 0] = plab[:, 0] + l_str * l_deficit
                            full_lab = np.zeros((MH, MW, 3), dtype=np.float32)
                            full_lab[cov_m] = new_lab
                            skin_val_2d = np.zeros((MH, MW), dtype=np.float32)
                            skin_ok = g_hue * g_lum * g_sat * (1.0 - smootherstep(48.0, 56.0, hue_deg))
                            skin_val_2d[cov_m] = np.where((skin_ok > 0.5) | fb_clean, 1.0, 0.0)
                            den = _fast_blur(skin_val_2d, 24.0)
                            core_w = np.zeros((MH, MW), dtype=np.float32)
                            core_w[cov_m] = w_seam * (1.0 - smootherstep(0.10, 0.48, pny)) * 0.72
                            ok_den = den > 0.25
                            for ch in range(3):
                                num = _fast_blur(full_lab[:, :, ch] * skin_val_2d, 24.0)
                                sm_ch = np.where(ok_den, num / np.maximum(den, 1e-4), full_lab[:, :, ch])
                                full_lab[:, :, ch] = full_lab[:, :, ch] * (1.0 - core_w) + sm_ch * core_w
                            rep_lab = full_lab[cov_m]
                            if grain_amp > 1e-3:
                                rng_s = np.random.default_rng(77 + mi)
                                rep_lab[:, 0] += w_seam * rng_s.normal(0.0, min(0.35, grain_amp), len(rep_lab))
                            m_rgb[cov_m] = lab_to_srgb(rep_lab)
                            ed_m = np.zeros((MH, MW), dtype=bool)
                            ed_m[cov_m] = w_seam > 0.05
                            if dil_px > 0:
                                m_rgb = dilate_into_margins(m_rgb, ed_m, cov_m, iters=max(dil_px, 6))
                            m_px[:, :, :3] = np.clip(m_rgb, 0.0, 1.0)
                            m_img.pixels.foreach_set(m_px.ravel())
                            m_img.update(); m_img.pack()
                            seam_rep.append({"image": m_img.name, "repairedPx": n_seam})
                        if seam_rep and isinstance(report["steps"].get("skinMatch"), dict):
                            report["steps"]["skinMatch"]["sideSeamRepair"] = seam_rep

    # Stage 2.6: Floor Alignment (minZ = 0.00000) & Optional Canonical Height Scale
    scale_factor = 1.0
    z_shift_origin = 0.0
    cur_min_z = float(min(get_world_verts(o)[:, 2].min() for o in all_meshes))
    cur_max_z = float(max(get_world_verts(o)[:, 2].max() for o in all_meshes))
    cur_h = cur_max_z - cur_min_z
    S = (float(cfg("heightScale", "targetHeightM")) / cur_h) if cfg("heightScale", "enabled") else 1.0

    if abs(S - 1.0) > 1e-4 or abs(cur_min_z) > 1e-4:
        scale_factor = S
        z_shift_origin = cur_min_z
        P0 = Vector((0.0, 0.0, cur_min_z))
        def map_w(v3):
            return (v3 - P0) * S

        bpy.ops.object.mode_set(mode="OBJECT")
        bpy.ops.object.select_all(action="DESELECT")
        arm.select_set(True); bpy.context.view_layer.objects.active = arm
        bpy.ops.object.mode_set(mode="EDIT")
        amw_inv = arm.matrix_world.inverted()
        for eb in arm.data.edit_bones:
            eb.head = amw_inv @ map_w(arm.matrix_world @ eb.head)
            eb.tail = amw_inv @ map_w(arm.matrix_world @ eb.tail)
        bpy.ops.object.mode_set(mode="OBJECT")

        for mobj in all_meshes:
            mw, mwi = mobj.matrix_world, mobj.matrix_world.inverted()
            if mobj.data.shape_keys:
                for kb in mobj.data.shape_keys.key_blocks:
                    for v in kb.data:
                        v.co = mwi @ map_w(mw @ v.co)
                for v in mobj.data.vertices:
                    v.co = mobj.data.shape_keys.key_blocks[0].data[v.index].co.copy()
            else:
                for v in mobj.data.vertices:
                    v.co = mwi @ map_w(mw @ v.co)
            mobj.data.update()

        for o in bpy.data.objects:
            if o.name == "EA_MaskSkin" and o.type == "MESH":
                mw, mwi = o.matrix_world, o.matrix_world.inverted()
                if o.data.shape_keys:
                    for kb in o.data.shape_keys.key_blocks:
                        for v in kb.data:
                            v.co = mwi @ map_w(mw @ v.co)
                    for v in o.data.vertices:
                        v.co = o.data.shape_keys.key_blocks[0].data[v.index].co.copy()
                else:
                    for v in o.data.vertices:
                        v.co = mwi @ map_w(mw @ v.co)
                o.data.update()
            elif (o.name.startswith("EA_MaskPoint_") or o.name.startswith("EA_MaskFollower_")) and o.type == "EMPTY":
                o.location = map_w(o.location)

        if abs(S - 1.0) > 1e-4 and hasattr(arm.data, "vrm_addon_extension"):
            sb = arm.data.vrm_addon_extension.spring_bone1
            for col in sb.colliders:
                if col.shape_type == "Sphere":
                    col.shape.sphere.offset = tuple(c * S for c in col.shape.sphere.offset)
                    col.shape.sphere.radius *= S
                elif col.shape_type == "Capsule":
                    col.shape.capsule.offset = tuple(c * S for c in col.shape.capsule.offset)
                    col.shape.capsule.tail = tuple(c * S for c in col.shape.capsule.tail)
                    col.shape.capsule.radius *= S
        bpy.context.view_layer.update()

    final_min_z = float(min(get_world_verts(o)[:, 2].min() for o in all_meshes))
    final_max_z = float(max(get_world_verts(o)[:, 2].max() for o in all_meshes))
    report["steps"]["heightScale"] = {"enabled": bool(cfg("heightScale", "enabled")), "scale": round(scale_factor, 6), "minZ": round(final_min_z, 6), "height": round(final_max_z - final_min_z, 5)}

    # Stage 2.7: Breast & Glute Elastic SpringBones
    sp_cfg = config.get("springs", {})
    br_cfg = {**defaults["springs"]["breasts"], **sp_cfg.get("breasts", {})}
    gl_cfg = {**defaults["springs"]["glutes"], **sp_cfg.get("glutes", {})}

    def scale_pt(pt):
        return Vector((pt[0] * scale_factor, pt[1] * scale_factor, (pt[2] - z_shift_origin) * scale_factor))

    spring_specs = []
    if br_cfg.get("enabled", True):
        bL_h, bL_t = scale_pt(br_cfg["baseL"]), scale_pt(br_cfg["tipL"])
        bR_h, bR_t = (Vector((-bL_h.x, bL_h.y, bL_h.z)), Vector((-bL_t.x, bL_t.y, bL_t.z))) if br_cfg.get("mirror", True) else (scale_pt(br_cfg["baseR"]), scale_pt(br_cfg["tipR"]))
        r_m = [v / 1000.0 * scale_factor for v in br_cfg["radiiMm"]]
        br_cbias = float(br_cfg.get("centerBias", 0.28))
        br_plat = float(br_cfg.get("plateau", 0.24))
        spring_specs.append(("Breast_L", uch_b, bL_h, bL_t, bL_t.lerp(bL_h, br_cbias), r_m, float(br_cfg["peakWeight"]), br_plat, float(br_cfg["stiffness"]), float(br_cfg["dragForce"]), float(br_cfg["gravityPower"]), float(br_cfg["hitRadius"]), +1))
        spring_specs.append(("Breast_R", uch_b, bR_h, bR_t, bR_t.lerp(bR_h, br_cbias), r_m, float(br_cfg["peakWeight"]), br_plat, float(br_cfg["stiffness"]), float(br_cfg["dragForce"]), float(br_cfg["gravityPower"]), float(br_cfg["hitRadius"]), -1))

    if gl_cfg.get("enabled", True):
        gL_h, gL_t = scale_pt(gl_cfg["baseL"]), scale_pt(gl_cfg["tipL"])
        gR_h, gR_t = (Vector((-gL_h.x, gL_h.y, gL_h.z)), Vector((-gL_t.x, gL_t.y, gL_t.z))) if gl_cfg.get("mirror", True) else (scale_pt(gl_cfg["baseR"]), scale_pt(gl_cfg["tipR"]))
        r_m = [v / 1000.0 * scale_factor for v in gl_cfg["radiiMm"]]
        gl_cbias = float(gl_cfg.get("centerBias", 0.26))
        gl_plat = float(gl_cfg.get("plateau", 0.24))
        spring_specs.append(("Glute_L", hips_b, gL_h, gL_t, gL_t.lerp(gL_h, gl_cbias), r_m, float(gl_cfg["peakWeight"]), gl_plat, float(gl_cfg["stiffness"]), float(gl_cfg["dragForce"]), float(gl_cfg["gravityPower"]), float(gl_cfg["hitRadius"]), +1))
        spring_specs.append(("Glute_R", hips_b, gR_h, gR_t, gR_t.lerp(gR_h, gl_cbias), r_m, float(gl_cfg["peakWeight"]), gl_plat, float(gl_cfg["stiffness"]), float(gl_cfg["dragForce"]), float(gl_cfg["gravityPower"]), float(gl_cfg["hitRadius"]), -1))

    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True); bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    amw_inv = arm.matrix_world.inverted()
    for old_b in ("Breast_L", "Breast_R", "Glute_L", "Glute_R"):
        for nm in (old_b, old_b + "_End", old_b + "_CharakitEnd"):
            if nm in arm.data.edit_bones:
                arm.data.edit_bones.remove(arm.data.edit_bones[nm])

    end_suffix = "_CharakitEnd" if "charakit_spring_plan_v1" in arm else "_End"
    for bname, par_name, hw, tw, *_ in spring_specs:
        par = arm.data.edit_bones.get(par_name) or arm.data.edit_bones.get(chest_b)
        eb = arm.data.edit_bones.new(bname)
        eb.head, eb.tail = amw_inv @ hw, amw_inv @ tw
        if (eb.tail - eb.head).length < 0.01:
            eb.tail = eb.head + Vector((0, -0.05 if "Breast" in bname else 0.05, 0))
        eb.parent = par; eb.use_connect = False; eb.use_deform = True
        end_eb = arm.data.edit_bones.new(bname + end_suffix)
        end_eb.head = eb.tail
        end_eb.tail = eb.tail + (eb.tail - eb.head).normalized() * 0.012
        end_eb.parent = eb; end_eb.use_connect = True; end_eb.use_deform = False
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()

    bwv = get_world_verts(body)
    W = load_weights(body)
    for i in range(len(W)):
        for old_b in ("Breast_L", "Breast_R", "Glute_L", "Glute_R"):
            W[i].pop(old_b, None)

    spring_counts = {}
    for bname, _, hw, tw, ctr, radii, peak, plat, stiff, drag, grav, hrad, sgn in spring_specs:
        is_breast = "Breast" in bname
        affected = 0
        for i in range(len(W)):
            p = bwv[i]
            if p[0] * sgn < 0.008 * scale_factor:
                continue
            if is_breast and p[1] > hw.y + 0.015 * scale_factor:
                continue
            if (not is_breast) and p[1] < hw.y - 0.015 * scale_factor:
                continue
            r = math.sqrt(((p[0] - ctr.x) / max(1e-4, radii[0])) ** 2 + ((p[1] - ctr.y) / max(1e-4, radii[1])) ** 2 + ((p[2] - ctr.z) / max(1e-4, radii[2])) ** 2)
            if r >= 1.0:
                continue
            w_sp = peak * (1.0 - float(smootherstep(plat, 1.0, r)))
            if is_breast and plat > 0.30:
                m_x = float(smootherstep(0.006 * scale_factor, 0.022 * scale_factor, p[0] * sgn))
                y_wall = hw.y + 0.008 * scale_factor - 0.036 * scale_factor * float(smootherstep(ctr.z - 0.32 * radii[2], ctr.z - 0.85 * radii[2], p[2]))
                m_y = float(smootherstep(y_wall, y_wall - 0.028 * scale_factor, p[1]))
                w_sp *= m_x * m_y
            if w_sp <= 1e-4:
                continue
            base_d = dict(W[i])
            base_d.pop(bname, None)
            if is_breast and w_sp > 0.04:
                purge_a = float(smootherstep(0.03, 0.14, w_sp))
                leaked_sh = 0.0
                for sb_n in (sh_l_b, sh_r_b, ua_l_b, ua_r_b):
                    wb = base_d.get(sb_n, 0.0)
                    if wb > 1e-5:
                        rm = wb * purge_a
                        base_d[sb_n] = wb - rm
                        if base_d[sb_n] <= 1e-5:
                            base_d.pop(sb_n, None)
                        leaked_sh += rm
                if leaked_sh > 1e-5:
                    base_d[uch_b] = base_d.get(uch_b, 0.0) + leaked_sh
            cur = sorted([(k, v) for k, v in base_d.items() if v > 1e-5], key=lambda kv: -kv[1])[:3]
            s_cur = sum(v for _, v in cur)
            nd = {bname: w_sp}
            if s_cur > 1e-6:
                for k, v in cur:
                    nd[k] = (v / s_cur) * (1.0 - w_sp)
            W[i] = nd
            affected += 1
        spring_counts[bname] = affected

    # 2-pass outer rim smoothing on spring channels + final coincident seam lock
    _, adj_post = get_comps(body)
    sp_names = [spec[0] for spec in spring_specs]
    if sp_names:
        sp_active = [i for i in range(len(W)) if any(b in W[i] for b in sp_names)]
        sp_ring = set(sp_active) | {nb for i in sp_active for nb in adj_post[i]}
        for _ in range(2):
            W_upd = {}
            for i in sp_ring:
                nbs = adj_post[i]
                if not nbs:
                    continue
                for b in sp_names:
                    sgn = +1 if b.endswith("_L") else -1
                    if bwv[i, 0] * sgn < 0.008 * scale_factor:
                        continue
                    w0 = W[i].get(b, 0.0)
                    avg_nb = sum(W[j].get(b, 0.0) for j in nbs) / len(nbs)
                    if w0 > 1e-4 or avg_nb > 0.04:
                        blend = 0.20 if w0 > 0.65 else 0.42
                        wn = w0 * (1.0 - blend) + avg_nb * blend
                        if wn > 1e-4:
                            cur_base = dict(W_upd.get(i, W[i]))
                            cur_base.pop(b, None)
                            if "Breast" in b and wn > 0.04:
                                pa = float(smootherstep(0.03, 0.14, wn))
                                lk = 0.0
                                for sbn in (sh_l_b, sh_r_b, ua_l_b, ua_r_b):
                                    wb = cur_base.get(sbn, 0.0)
                                    if wb > 1e-5:
                                        rm = wb * pa
                                        cur_base[sbn] = wb - rm
                                        if cur_base[sbn] <= 1e-5:
                                            cur_base.pop(sbn, None)
                                        lk += rm
                                if lk > 1e-5:
                                    cur_base[uch_b] = cur_base.get(uch_b, 0.0) + lk
                            others = sorted([(k, v) for k, v in cur_base.items() if v > 1e-5], key=lambda kv: -kv[1])[:3]
                            so = sum(v for _, v in others)
                            nd = {b: wn}
                            if so > 1e-6:
                                for k, v in others:
                                    nd[k] = (v / so) * (1.0 - wn)
                            W_upd[i] = nd
            for i, d in W_upd.items():
                W[i] = d

    br_l_spec = next((s for s in spring_specs if s[0] == "Breast_L"), None)
    br_r_spec = next((s for s in spring_specs if s[0] == "Breast_R"), None)
    if br_l_spec and br_r_spec:
        _, _, hw_l, tw_l, ctr_l, rad_l, pk_l, *_ = br_l_spec
        y_span_f = max(0.020 * scale_factor, float(ctr_l.y) - float(tw_l.y))
        y_sternum_cut = float(ctr_l.y) - 0.58 * y_span_f
        y_bridge_full = float(ctr_l.y) - 0.70 * y_span_f
        z_br_lo = float(ctr_l.z) - 0.85 * rad_l[2]
        z_br_hi = float(ctr_l.z) + 0.35 * rad_l[2]
        x_attach = 0.032 * (h_scale * scale_factor)
        x_outer = 0.038 * (h_scale * scale_factor)
        x_cross = 0.0215 * (h_scale * scale_factor)
        cup_ws = [
            W[i].get("Breast_L", 0.0) + W[i].get("Breast_R", 0.0)
            for i in range(len(W))
            if (x_attach * 0.92) <= abs(bwv[i, 0]) <= (x_outer + 0.008 * scale_factor)
            and bwv[i, 1] < y_sternum_cut
            and z_br_lo <= bwv[i, 2] <= z_br_hi
            and (W[i].get("Breast_L", 0.0) + W[i].get("Breast_R", 0.0)) > 0.25
        ]
        w_anchor = float(np.median(cup_ws)) if cup_ws else min(pk_l, 0.82)
        w_anchor = min(pk_l, max(0.35, w_anchor))
        for i in range(len(W)):
            x, y, z = bwv[i]
            if abs(x) >= x_outer or y >= y_sternum_cut or z < z_br_lo or z > z_br_hi:
                continue
            alpha_y = float(smootherstep(y_sternum_cut, y_bridge_full, y))
            alpha_x = float(smootherstep(x_outer, x_attach * 0.90, abs(x)))
            a_br = alpha_y * alpha_x
            if a_br <= 1e-4:
                continue
            w_tot = w_anchor * alpha_y
            t_l = max(0.0, min(1.0, (x + x_cross) / (2.0 * x_cross)))
            new_bl = W[i].get("Breast_L", 0.0) * (1.0 - a_br) + (w_tot * t_l) * a_br
            new_br = W[i].get("Breast_R", 0.0) * (1.0 - a_br) + (w_tot * (1.0 - t_l)) * a_br
            rem = max(0.0, 1.0 - new_bl - new_br)
            others = sorted([(k, v) for k, v in W[i].items() if k not in ("Breast_L", "Breast_R") and v > 1e-5], key=lambda kv: -kv[1])[:2]
            so = sum(v for _, v in others)
            nd = {}
            if new_bl > 1e-5: nd["Breast_L"] = new_bl
            if new_br > 1e-5: nd["Breast_R"] = new_br
            if rem > 1e-5:
                if so > 1e-6:
                    for k, v in others:
                        nd[k] = (v / so) * rem
                else:
                    nd[uch_b] = rem
            W[i] = nd

    lock_coincident_seams(bwv, W, tol_m=seam_tol * scale_factor, fallback_bone=hips_b)
    over4, bad_norm = write_weights(body, W, fallback_bone=hips_b)
    jumps_after = count_weight_jumps(body, bwv, W, arm, bmap)

    if hasattr(arm.data, "vrm_addon_extension"):
        sb = arm.data.vrm_addon_extension.spring_bone1
        for old_b in ("Breast_L", "Breast_R", "Glute_L", "Glute_R"):
            for idx in reversed(range(len(sb.springs))):
                if sb.springs[idx].vrm_name == old_b:
                    sb.springs.remove(idx)
        active_chains = []
        for bname, _, hw, tw, ctr, radii, peak, plat, stiff, drag, grav, hrad, sgn in spring_specs:
            if spring_counts.get(bname, 0) == 0:
                continue
            sp = sb.springs.add()
            sp.vrm_name = bname
            for jbone in (bname, bname + end_suffix):
                j = sp.joints.add()
                j.node.bone_name = jbone
                j.stiffness, j.drag_force, j.gravity_power, j.hit_radius = stiff, drag, grav, hrad
                j.gravity_dir = (0.0, 0.0, -1.0)
            active_chains.append(bname)
        if "charakit_spring_plan_v1" in arm:
            plan = json.loads(arm.get("charakit_spring_plan_v1", '{"version":1,"targets":[]}'))
            plan["targets"] = [t for t in plan["targets"] if t.get("mesh") != body.name]
            if active_chains:
                plan["targets"].append({"mesh": body.name, "source": "body", "mode": "spring", "chains": active_chains})
            arm["charakit_spring_plan_v1"] = json.dumps(plan)
        report["steps"]["springs"] = {"affectedVerts": spring_counts, "activeBodyChains": active_chains, "allSpringChains": [s.vrm_name for s in sb.springs]}

    # Final safety assertions & clean rest pose
    if head:
        assert len(head.data.vertices) == head_verts_orig, "Head vertex count changed!"
        assert (len(head.data.shape_keys.key_blocks) if head.data.shape_keys else 0) == head_sk_orig, "Head shape keys changed!"

    bpy.ops.object.mode_set(mode="OBJECT")
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = Quaternion((1, 0, 0, 0))
        pb.location = Vector((0, 0, 0))
    for o in all_meshes:
        o.hide_viewport = False
        o.hide_render = False
    bpy.context.view_layer.update()

    # Outputs (non-destructive)
    if out_blend:
        os.makedirs(os.path.dirname(os.path.abspath(out_blend)), exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out_blend))
    if out_vrm:
        export_vrm(out_vrm, arm, all_meshes)
    if out_glb:
        os.makedirs(os.path.dirname(os.path.abspath(out_glb)), exist_ok=True)
        bpy.ops.object.select_all(action="DESELECT")
        arm.select_set(True)
        for o in all_meshes:
            o.select_set(True)
        bpy.ops.export_scene.gltf(filepath=os.path.abspath(out_glb), export_format="GLB", use_selection=True, export_morph=True, export_skins=True, export_animations=False)

    report["after"] = {
        "weightJumps": jumps_after,
        "over4": over4,
        "badNorm": bad_norm,
        "height": round(final_max_z - final_min_z, 5),
        "minZ": round(final_min_z, 6),
        "headVerts": head_verts_orig,
        "headShapeKeys": head_sk_orig,
    }
    if report_path:
        os.makedirs(os.path.dirname(os.path.abspath(report_path)), exist_ok=True)
        Path(report_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("VRM_CLEANUP_APPLY_OK", json.dumps(report["after"]))


# ---------------------------------------------------------------------------
# 8-Pose Multi-Angle Studio Validation Renderer
# ---------------------------------------------------------------------------
def run_validation(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    arm, body, head, hair, all_meshes = find_avatar_objects()
    bmap = resolve_bone_map(arm)
    amw = arm.matrix_world

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    if not scene.world:
        scene.world = bpy.data.worlds.new("World")
    if scene.world.node_tree is None:
        scene.world.use_nodes = True
    wn = scene.world.node_tree.nodes; wn.clear()
    bg = wn.new("ShaderNodeBackground")
    bg.inputs[0].default_value = (0.76, 0.77, 0.80, 1.0)
    bg.inputs[1].default_value = 0.90
    out_w = wn.new("ShaderNodeOutputWorld")
    scene.world.node_tree.links.new(bg.outputs[0], out_w.inputs[0])

    for o in list(bpy.data.objects):
        if o.type in ("LIGHT", "CAMERA"):
            bpy.data.objects.remove(o, do_unlink=True)
    for nm, rot, en in (("Key", (55, 0, -25), 1.35), ("Fill", (60, 0, 155), 0.90)):
        ld = bpy.data.lights.new(nm, type="SUN"); ld.energy = en
        lo = bpy.data.objects.new(nm, ld); lo.rotation_euler = tuple(math.radians(a) for a in rot)
        scene.collection.objects.link(lo)

    cam_d = bpy.data.cameras.new("DiagCam"); cam_d.type = "ORTHO"
    cam_o = bpy.data.objects.new("DiagCam", cam_d)
    scene.collection.objects.link(cam_o); scene.camera = cam_o
    scene.render.resolution_x, scene.render.resolution_y = 512, 640
    scene.render.image_settings.file_format = "PNG"

    def aim(pos, target, scale):
        cam_o.location = Vector(pos)
        cam_o.rotation_euler = (Vector(target) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()
        cam_d.ortho_scale = scale

    def reset_pose():
        for pb in arm.pose.bones:
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = Quaternion((1, 0, 0, 0))
            pb.location = Vector((0, 0, 0))

    def pose_world(canon, deg):
        bname = bmap.get(canon)
        if not bname:
            return
        pb, b = arm.pose.bones.get(bname), arm.data.bones.get(bname)
        if not (pb and b):
            return
        rm = (amw @ b.matrix_local).to_3x3()
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (rm.inverted() @ Euler([math.radians(a) for a in deg], "XYZ").to_matrix() @ rm).to_quaternion()

    hips_z = float(bone_world(arm, bmap, "hips").z)
    chest_z = float((bone_world(arm, bmap, "chest") or bone_world(arm, bmap, "spine")).z)
    neck_z = float(bone_world(arm, bmap, "neck").z)
    head_z = float(bone_world(arm, bmap, "head").z)
    all_pts = np.vstack([get_world_verts(o) for o in all_meshes])
    h = float(all_pts[:, 2].max() - all_pts[:, 2].min())

    rendered = []
    def shot(fname, pos, target, sc):
        fp = os.path.join(out_dir, fname)
        aim(pos, target, sc)
        scene.render.filepath = fp
        bpy.ops.render.render(write_still=True)
        rendered.append(fp)

    reset_pose(); pose_world("upper_arm.L", (0, 70, -10)); pose_world("upper_arm.R", (0, -70, 10)); bpy.context.view_layer.update()
    shot("01_armpits_front.png", (0, -2.2, chest_z + 0.08), (0, 0, chest_z + 0.08), h * 0.42)
    shot("02_armpits_back.png",  (0,  2.2, chest_z + 0.08), (0, 0, chest_z + 0.08), h * 0.42)

    reset_pose(); pose_world("hips", (0, 0, 14)); pose_world("spine", (0, 0, -10)); pose_world("chest", (0, 0, -10)); pose_world("upperChest", (0, 0, -10))
    pose_world("upper_arm.L", (0, 62, 0)); pose_world("upper_arm.R", (0, -62, 0)); pose_world("upper_leg.L", (22, 0, 0)); pose_world("upper_leg.R", (-18, 0, 0)); bpy.context.view_layer.update()
    shot("03_waist_twist.png", (0, -2.2, hips_z + 0.14), (0, 0, hips_z + 0.14), h * 0.45)

    reset_pose(); pose_world("upper_leg.L", (32, 0, 0)); pose_world("lower_leg.L", (-18, 0, 0)); pose_world("upper_leg.R", (-26, 0, 0)); pose_world("lower_leg.R", (-12, 0, 0)); bpy.context.view_layer.update()
    shot("04_crotch_stride.png", (0.9, -2.0, hips_z - 0.12), (0, 0, hips_z - 0.12), h * 0.45)

    reset_pose()
    if hair:
        hair.hide_render = True
    pose_world("neck", (0, 0, 15)); pose_world("head", (-10, 12, 25)); bpy.context.view_layer.update()
    shot("05_neck_turn_nohair.png", (1.0, -1.8, neck_z + 0.04), (0, 0, neck_z + 0.04), h * 0.24)

    reset_pose()
    if hair:
        hair.hide_render = False
    bpy.context.view_layer.update()
    shot("06_hairline_34.png", (0.45, -2.0, head_z + 0.02), (0, 0, head_z + 0.02), h * 0.26)
    shot("07_side_flank.png",  (2.2,   0.0, hips_z + 0.15), (0, 0, hips_z + 0.15), h * 0.55)
    shot("08_back_glutes.png", (0.0,   2.2, hips_z + 0.10), (0, 0, hips_z + 0.10), h * 0.52)

    Path(os.path.join(out_dir, "validation_images.json")).write_text(json.dumps({"rendered": rendered}, indent=2), encoding="utf-8")
    print("VRM_CLEANUP_VALIDATE_OK", len(rendered))


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(prog="vrm_cleanup.py", description="VRM 1.0 / Charakuru Blender 5.x Cleanup Engine")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect landmarks and emit calibrated defaults JSON")
    p_ins.add_argument("--input", required=True, help="Input .vrm, .blend, or .glb")
    p_ins.add_argument("--out-json", required=True, help="Output inspect JSON path")

    p_app = sub.add_parser("apply", help="Apply cleanup recipe non-destructively")
    p_app.add_argument("--input", required=True, help="Immutable source .vrm or .blend")
    p_app.add_argument("--config", default=None, help="Optional JSON config (defaults to auto-detected recipe)")
    p_app.add_argument("--out-vrm", default=None, help="Export cleaned .vrm")
    p_app.add_argument("--out-glb", default=None, help="Export cleaned .glb")
    p_app.add_argument("--out-blend", default=None, help="Save cleaned .blend")
    p_app.add_argument("--report", default=None, help="Save metrics report JSON")

    p_con = sub.add_parser("convert", help="Import and export only: puts the mesh in the rest pose of the skeleton")
    p_con.add_argument("--input", required=True, help="Input .vrm, .blend, or .glb")
    p_con.add_argument("--out-vrm", required=True, help="Output .vrm")

    p_val = sub.add_parser("validate", help="Render 8 diagnostic studio poses")
    p_val.add_argument("--input", required=True, help="Cleaned .vrm or .blend")
    p_val.add_argument("--out-dir", required=True, help="Directory for diagnostic PNGs")

    args = parser.parse_args(argv)
    load_input_scene(args.input)

    if args.cmd == "inspect":
        arm, body, head, hair, all_meshes = find_avatar_objects()
        bmap = resolve_bone_map(arm)
        data = detect_landmarks(arm, body, head, hair, all_meshes, bmap)
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        Path(args.out_json).write_text(json.dumps(data, indent=2), encoding="utf-8")
        print("VRM_CLEANUP_INSPECT_OK", args.out_json)
    elif args.cmd == "apply":
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8")) if args.config else {}
        apply_cleanup(cfg, out_vrm=args.out_vrm, out_glb=args.out_glb, out_blend=args.out_blend, report_path=args.report)
    elif args.cmd == "convert":
        arm, _, _, _, all_meshes = find_avatar_objects()
        export_vrm(args.out_vrm, arm, all_meshes)
    elif args.cmd == "validate":
        run_validation(args.out_dir)


if __name__ == "__main__":
    main()
