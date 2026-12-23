#!/usr/bin/env python3
"""VRM Cleanup Kit — Full-Body Weight Bleed Auditor & Heatmap Renderer.

Audits any `.vrm`, `.blend`, or `.glb` avatar for:
  - VRM 1.0 skinning compliance (<= 4 influences, 1.0 normalization, 0 unskinned)
  - 20+ anatomical out-of-zone weight bleed checks (shoulders/arms in bust/neck,
    neck on lateral shoulders, upper_leg cross-midline/above-pelvis, hips bleed,
    distal limb bleed, SpringBone midline/side purity, Head/Hair purity)
  - Optional 10–12 panel weight-heatmap PNG renders (zero PIL dependency)

Usage:
  blender -b --disable-autoexec --python-exit-code 1 --python scripts/audit_weights.py -- \\
      --input out/clean.blend --out-json out/audit.json [--heatmaps out/heatmaps] [--strict]
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

# Allow importing shared universal resolvers from sibling vrm_cleanup.py
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from vrm_cleanup import (  # noqa: E402
    bone_world,
    find_avatar_objects,
    get_world_verts,
    load_input_scene,
    load_weights,
    resolve_bone_map,
)


def _metric(W, bone_name, mask, threshold=0.05):
    if not bone_name:
        return {"bone": None, "vertsOver001": 0, "vertsOverThresh": 0, "maxWeight": 0.0, "threshold": threshold}
    idxs = np.where(mask)[0]
    over001 = 0
    over_th = 0
    mx = 0.0
    for i in idxs:
        w = W[int(i)].get(bone_name, 0.0)
        if w > 0.01:
            over001 += 1
        if w > threshold:
            over_th += 1
        if w > mx:
            mx = w
    return {
        "bone": bone_name,
        "vertsOver001": int(over001),
        "vertsOverThresh": int(over_th),
        "maxWeight": round(float(mx), 4),
        "threshold": threshold,
    }


def run_audit(arm, body, head, hair, all_meshes, bmap):
    bwv = get_world_verts(body)
    W = load_weights(body)
    all_pts = np.vstack([get_world_verts(o) for o in all_meshes])
    height = float(all_pts[:, 2].max() - all_pts[:, 2].min())
    hs = height / 1.72 if height > 0.5 else 1.0

    over4 = sum(1 for d in W if len(d) > 4)
    unskinned = sum(1 for d in W if len(d) == 0)
    bad_norm = sum(1 for d in W if len(d) > 0 and abs(sum(d.values()) - 1.0) > 1e-3)

    def _bz(key, default):
        v = bone_world(arm, bmap, key)
        return float(v.z) if v is not None else default

    def _bv(key, default):
        v = bone_world(arm, bmap, key)
        return v if v is not None else Vector(default)

    hips_v = _bv("hips", (0.0, 0.0, height * 0.53))
    chest_v = _bv("chest", (0.0, 0.0, height * 0.67))
    uch_v = _bv("upperChest", (0.0, 0.0, height * 0.75))
    neck_v = _bv("neck", (0.0, 0.0, height * 0.83))
    shL_v = _bv("shoulder.L", (0.06 * hs, 0.0, height * 0.80))
    shR_v = _bv("shoulder.R", (-0.06 * hs, 0.0, height * 0.80))
    kneeL_v = _bv("lower_leg.L", (0.08 * hs, 0.0, height * 0.28))
    footL_v = _bv("foot.L", (0.08 * hs, 0.0, height * 0.05))

    x = bwv[:, 0]
    y = bwv[:, 1]
    z = bwv[:, 2]
    ax = np.abs(x)

    # Bust zone: union of Breast_L/R weighted verts (if present) and anatomical front-chest volume
    has_breast_l = any("Breast_L" in d for d in W)
    has_breast_r = any("Breast_R" in d for d in W)
    has_glute_l = any("Glute_L" in d for d in W)
    has_glute_r = any("Glute_R" in d for d in W)

    sh_z_avg = 0.5 * (float(shL_v.z) + float(shR_v.z))
    if has_breast_l or has_breast_r:
        bust_mask = np.array([(d.get("Breast_L", 0.0) + d.get("Breast_R", 0.0)) > 0.05 for d in W], dtype=bool)
    else:
        bust_mask = (
            (z >= float(chest_v.z) - 0.05 * hs)
            & (z <= sh_z_avg - 0.04 * hs)
            & (y < float(chest_v.y) - 0.06 * hs)
            & (ax < 0.13 * hs)
        )

    front_chest_mask = (
        (ax < 0.075 * hs)
        & (y < float(chest_v.y) - 0.03 * hs)
        & (z >= float(chest_v.z) - 0.05 * hs)
        & (z <= sh_z_avg - 0.025 * hs)
    )
    neck_cyl_mask = (
        (z >= float(neck_v.z) - 0.015 * hs)
        & (np.hypot(x, y - float(neck_v.y)) < 0.068 * hs)
    )
    lateral_shoulder_mask = (ax > 0.090 * hs) & (z < float(neck_v.z) + 0.04 * hs)
    below_collar_mask = z < float(uch_v.z) - 0.035 * hs

    ulL_v = _bv("upper_leg.L", (0.09 * hs, 0.0, height * 0.50))
    ulR_v = _bv("upper_leg.R", (-0.09 * hs, 0.0, height * 0.50))
    hip_j_z = 0.5 * (float(ulL_v.z) + float(ulR_v.z))
    crotch_z = hip_j_z - 0.072 * hs
    mid_slices = []
    for z_probe in np.linspace(hip_j_z, hip_j_z - 0.16 * hs, 25):
        cnt = int(np.sum((np.abs(z - z_probe) < 0.008 * hs) & (ax < 0.016 * hs)))
        mid_slices.append((float(z_probe), cnt))
    max_mid = max((c for _, c in mid_slices), default=0)
    if max_mid >= 20:
        th_c = max(12, int(max_mid * 0.08))
        last_dense = crotch_z
        for zp, cnt in mid_slices:
            if cnt >= th_c:
                last_dense = zp
            elif zp < last_dense - 0.015 * hs:
                break
        crotch_z = last_dense

    mid_thigh_z = 0.5 * (float(hips_v.z) + float(kneeL_v.z))

    checks = []

    def add_check(cid, severity, desc, m, fail_max_thresh=None):
        th = m["threshold"] if fail_max_thresh is None else fail_max_thresh
        failed = (m["vertsOverThresh"] > 0) if fail_max_thresh is None else (m["maxWeight"] > th)
        checks.append({
            "id": cid,
            "severity": severity,
            "status": "FAIL" if failed else "PASS",
            "description": desc,
            **m,
        })

    # Compliance checks
    checks.append({
        "id": "vrm_max_4_influences",
        "severity": "critical",
        "status": "FAIL" if over4 > 0 else "PASS",
        "description": "Vertices with > 4 bone influences on Body",
        "count": int(over4),
    })
    checks.append({
        "id": "vrm_weight_normalization",
        "severity": "critical",
        "status": "FAIL" if (bad_norm > 0 or unskinned > 0) else "PASS",
        "description": "Vertices with unnormalized (!= 1.0) or zero weights on Body",
        "badNorm": int(bad_norm),
        "unskinned": int(unskinned),
    })

    # Shoulder & Upper Arm bleed
    for side, sgn in (("L", +1), ("R", -1)):
        sh_b = bmap.get(f"shoulder.{side}")
        ua_b = bmap.get(f"upper_arm.{side}")
        la_b = bmap.get(f"lower_arm.{side}")
        wrong_side = (x * sgn) < (-0.015 * hs)

        add_check(f"shoulder_{side}_in_bust", "critical", f"shoulder.{side} bleed inside bust volume", _metric(W, sh_b, bust_mask, 0.05))
        add_check(f"upper_arm_{side}_in_bust", "critical", f"upper_arm.{side} bleed inside bust volume", _metric(W, ua_b, bust_mask, 0.05))
        add_check(f"shoulder_{side}_in_neck", "critical", f"shoulder.{side} bleed in neck cylinder", _metric(W, sh_b, neck_cyl_mask, 0.05))
        add_check(f"shoulder_{side}_front_chest", "warning", f"shoulder.{side} bleed in medial front chest", _metric(W, sh_b, front_chest_mask, 0.05))
        add_check(f"shoulder_{side}_cross_midline", "critical", f"shoulder.{side} bleed across X=0 midline", _metric(W, sh_b, wrong_side, 0.05))
        add_check(f"upper_arm_{side}_cross_midline", "critical", f"upper_arm.{side} bleed across X=0 midline", _metric(W, ua_b, wrong_side, 0.05))
        add_check(f"lower_arm_{side}_on_torso", "warning", f"lower_arm.{side} bleed onto torso (|X|<14 cm)", _metric(W, la_b, ax < 0.14 * hs, 0.05))

    # Neck & Head bleed on Body
    neck_b = bmap.get("neck")
    head_b = bmap.get("head")
    add_check("neck_on_lateral_shoulders", "critical", "neck bleed onto lateral shoulders (|X|>9 cm)", _metric(W, neck_b, lateral_shoulder_mask, 0.08))
    add_check("neck_below_collar", "warning", "neck bleed below upperChest collar", _metric(W, neck_b, below_collar_mask, 0.05))
    add_check("head_low_on_body", "warning", "head bleed on Body below neck base", _metric(W, head_b, z < float(neck_v.z) - 0.015 * hs, 0.05))

    # Pelvis & Legs bleed + front pubic triangle groin shear
    hips_b = bmap.get("hips")
    hips_upper_thigh_mask = np.where(y < float(hips_v.y), z < crotch_z - 0.025 * hs, z < crotch_z - 0.042 * hs)
    front_pubis_mask = (
        (np.abs(x - float(hips_v.x)) < 0.036 * hs)
        & (y < float(hips_v.y) - 0.018 * hs)
        & (z >= crotch_z + 0.020 * hs)
        & (z <= hip_j_z + 0.015 * hs)
    )
    add_check("hips_above_chest", "warning", "hips bleed above chest level", _metric(W, hips_b, z > float(chest_v.z) + 0.02 * hs, 0.05))
    add_check("hips_on_upper_thigh", "critical", "hips bleed down onto free upper thigh shaft", _metric(W, hips_b, hips_upper_thigh_mask, 0.05))
    add_check("hips_below_mid_thigh", "warning", "hips bleed below mid-thigh", _metric(W, hips_b, z < mid_thigh_z - 0.05 * hs, 0.05))

    for side, sgn in (("L", +1), ("R", -1)):
        ul_b = bmap.get(f"upper_leg.{side}")
        ll_b = bmap.get(f"lower_leg.{side}")
        ft_b = bmap.get(f"foot.{side}")
        tol_mid = np.where(z < crotch_z - 0.005 * hs, 0.002 * hs, 0.012 * hs)
        add_check(f"upper_leg_{side}_front_pubis", "critical", f"upper_leg.{side} bleed onto front pubic triangle (groin shear)", _metric(W, ul_b, front_pubis_mask, 0.25))
        add_check(f"upper_leg_{side}_cross_midline", "critical", f"upper_leg.{side} bleed across X=0 midline", _metric(W, ul_b, ((x - float(hips_v.x)) * sgn) < -tol_mid, 0.05))
        add_check(f"upper_leg_{side}_above_pelvis", "critical", f"upper_leg.{side} bleed above pelvis crest", _metric(W, ul_b, z > float(hips_v.z) + 0.065 * hs, 0.05))
        add_check(f"lower_leg_{side}_above_midthigh", "warning", f"lower_leg.{side} bleed above mid-thigh", _metric(W, ll_b, z > mid_thigh_z + 0.03 * hs, 0.05))
        add_check(f"foot_{side}_above_ankle", "warning", f"foot.{side} bleed above ankle", _metric(W, ft_b, z > float(footL_v.z) + 0.14 * hs, 0.05))

    # SpringBone channel purity (when present)
    if has_breast_l:
        add_check("Breast_L_cross_midline", "critical", "Breast_L bleed onto right breast (X < -2.2 cm)", _metric(W, "Breast_L", x < -0.022 * hs, 0.02))
        add_check("Breast_L_on_back", "critical", "Breast_L bleed onto back surface", _metric(W, "Breast_L", y > float(chest_v.y) + 0.02 * hs, 0.02))
    if has_breast_r:
        add_check("Breast_R_cross_midline", "critical", "Breast_R bleed onto left breast (X > +2.2 cm)", _metric(W, "Breast_R", x > 0.022 * hs, 0.02))
        add_check("Breast_R_on_back", "critical", "Breast_R bleed onto back surface", _metric(W, "Breast_R", y > float(chest_v.y) + 0.02 * hs, 0.02))
    if has_glute_l:
        add_check("Glute_L_cross_midline", "critical", "Glute_L bleed onto right side (X < 0)", _metric(W, "Glute_L", x < 0.0, 0.02))
        add_check("Glute_L_on_front", "critical", "Glute_L bleed onto front surface", _metric(W, "Glute_L", y < float(hips_v.y) - 0.02 * hs, 0.02))
    if has_glute_r:
        add_check("Glute_R_cross_midline", "critical", "Glute_R bleed onto left side (X > 0)", _metric(W, "Glute_R", x > 0.0, 0.02))
        add_check("Glute_R_on_front", "critical", "Glute_R bleed onto front surface", _metric(W, "Glute_R", y < float(hips_v.y) - 0.02 * hs, 0.02))

    # Separate Head / Hair mesh purity
    extra_meshes = {}
    if head and head != body:
        Wh = load_weights(head)
        allowed = {head_b, neck_b}
        bad_v = 0
        bad_max = 0.0
        bad_bones = set()
        for d in Wh:
            for k, v in d.items():
                kl = k.lower()
                if k not in allowed and not any(tok in kl for tok in ("head", "neck", "eye", "jaw", "hair")) and v > 0.02:
                    bad_v += 1
                    bad_max = max(bad_max, v)
                    bad_bones.add(k)
        extra_meshes["head"] = {"name": head.name, "verts": len(head.data.vertices), "unexpectedWeightVerts": bad_v, "maxUnexpected": round(bad_max, 4), "bones": sorted(bad_bones)}
        checks.append({
            "id": "head_mesh_weight_purity",
            "severity": "warning",
            "status": "FAIL" if bad_v > 0 else "PASS",
            "description": "Unexpected body-bone weights (>0.02) on separate Head mesh",
            "vertsOverThresh": bad_v,
            "maxWeight": round(bad_max, 4),
        })

    if hair and hair != body:
        Whr = load_weights(hair)
        bad_v = 0
        bad_max = 0.0
        bad_bones = set()
        forbidden = {bmap.get(k) for k in ("hips", "upper_leg.L", "upper_leg.R", "lower_leg.L", "lower_leg.R", "foot.L", "foot.R", "lower_arm.L", "lower_arm.R", "hand.L", "hand.R") if bmap.get(k)}
        for d in Whr:
            for k, v in d.items():
                if k in forbidden and v > 0.02:
                    bad_v += 1
                    bad_max = max(bad_max, v)
                    bad_bones.add(k)
        extra_meshes["hair"] = {"name": hair.name, "verts": len(hair.data.vertices), "unexpectedWeightVerts": bad_v, "maxUnexpected": round(bad_max, 4), "bones": sorted(bad_bones)}
        checks.append({
            "id": "hair_mesh_weight_purity",
            "severity": "warning",
            "status": "FAIL" if bad_v > 0 else "PASS",
            "description": "Unexpected limb/pelvis weights (>0.02) on Hair mesh",
            "vertsOverThresh": bad_v,
            "maxWeight": round(bad_max, 4),
        })

    critical_fails = [c for c in checks if c["severity"] == "critical" and c["status"] == "FAIL"]
    warning_fails = [c for c in checks if c["severity"] == "warning" and c["status"] == "FAIL"]

    return {
        "summary": {
            "status": "FAIL" if critical_fails else ("WARN" if warning_fails else "PASS"),
            "criticalFails": len(critical_fails),
            "warnings": len(warning_fails),
            "totalChecks": len(checks),
            "height": round(height, 5),
            "bodyName": body.name,
            "bodyVerts": len(body.data.vertices),
            "over4": int(over4),
            "badNorm": int(bad_norm),
            "unskinned": int(unskinned),
            "hasSpringBones": {
                "Breast_L": has_breast_l,
                "Breast_R": has_breast_r,
                "Glute_L": has_glute_l,
                "Glute_R": has_glute_r,
            },
        },
        "boneMap": bmap,
        "extraMeshes": extra_meshes,
        "checks": checks,
    }


def _weight_to_rgba(w):
    """Map [0, 1] bone weight to high-contrast navy -> blue -> cyan -> green -> yellow -> red."""
    if w <= 0.005:
        return (0.04, 0.06, 0.14, 1.0)
    stops = [
        (0.005, (0.05, 0.15, 0.55)),
        (0.25,  (0.02, 0.65, 0.95)),
        (0.50,  (0.10, 0.85, 0.30)),
        (0.75,  (0.98, 0.88, 0.08)),
        (1.00,  (0.96, 0.12, 0.08)),
    ]
    w = min(1.0, max(0.005, float(w)))
    for idx in range(len(stops) - 1):
        t0, c0 = stops[idx]
        t1, c1 = stops[idx + 1]
        if w <= t1:
            u = (w - t0) / max(1e-6, t1 - t0)
            return (
                c0[0] + (c1[0] - c0[0]) * u,
                c0[1] + (c1[1] - c0[1]) * u,
                c0[2] + (c1[2] - c0[2]) * u,
                1.0,
            )
    return (0.96, 0.12, 0.08, 1.0)


def render_heatmaps(arm, body, head, hair, all_meshes, bmap, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    W = load_weights(body)

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    if not scene.world:
        scene.world = bpy.data.worlds.new("World")
    if scene.world.node_tree is None:
        scene.world.use_nodes = True
    wn = scene.world.node_tree.nodes
    wn.clear()
    bg = wn.new("ShaderNodeBackground")
    bg.inputs[0].default_value = (0.09, 0.10, 0.14, 1.0)
    bg.inputs[1].default_value = 1.0
    out_w = wn.new("ShaderNodeOutputWorld")
    scene.world.node_tree.links.new(bg.outputs[0], out_w.inputs[0])

    for o in list(bpy.data.objects):
        if o.type in ("LIGHT", "CAMERA"):
            bpy.data.objects.remove(o, do_unlink=True)
    for nm, rot, en in (("Key", (45, 0, -25), 1.4), ("Back", (45, 0, 155), 1.1)):
        ld = bpy.data.lights.new(nm, type="SUN")
        ld.energy = en
        lo = bpy.data.objects.new(nm, ld)
        lo.rotation_euler = tuple(math.radians(a) for a in rot)
        scene.collection.objects.link(lo)

    cam_d = bpy.data.cameras.new("HeatCam")
    cam_d.type = "ORTHO"
    cam_o = bpy.data.objects.new("HeatCam", cam_d)
    scene.collection.objects.link(cam_o)
    scene.camera = cam_o
    scene.render.resolution_x, scene.render.resolution_y = 512, 640
    scene.render.image_settings.file_format = "PNG"

    # Build vertex-color heatmap material (80% emission + 20% diffuse so silhouette stays legible)
    mat = bpy.data.materials.new("_AuditHeatMat")
    if mat.node_tree is None:
        mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "_AuditHeat"
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs[1].default_value = 0.95
    diff = nt.nodes.new("ShaderNodeBsdfDiffuse")
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.inputs[0].default_value = 0.80
    out_s = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(attr.outputs["Color"], emit.inputs[0])
    nt.links.new(attr.outputs["Color"], diff.inputs[0])
    nt.links.new(diff.outputs[0], mix.inputs[1])
    nt.links.new(emit.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out_s.inputs[0])

    # Neutral dark silhouette material for Head (so face gives spatial reference without distracting)
    dark_mat = bpy.data.materials.new("_AuditDarkMat")
    if dark_mat.node_tree is None:
        dark_mat.use_nodes = True
    bsdf = dark_mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.05, 0.07, 0.15, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.85

    body.data.materials.clear()
    body.data.materials.append(mat)
    for o in all_meshes:
        if o == body:
            continue
        if o == hair:
            o.hide_render = True
            continue
        o.data.materials.clear()
        o.data.materials.append(dark_mat)

    if "_AuditHeat" in body.data.color_attributes:
        body.data.color_attributes.remove(body.data.color_attributes["_AuditHeat"])
    ca = body.data.color_attributes.new(name="_AuditHeat", type="FLOAT_COLOR", domain="POINT")

    hips_z = float((bone_world(arm, bmap, "hips") or Vector((0, 0, 0.9))).z)
    chest_z = float((bone_world(arm, bmap, "chest") or bone_world(arm, bmap, "spine") or Vector((0, 0, 1.15))).z)
    neck_z = float((bone_world(arm, bmap, "neck") or Vector((0, 0, 1.42))).z)
    all_pts = np.vstack([get_world_verts(o) for o in all_meshes])
    h = float(all_pts[:, 2].max() - all_pts[:, 2].min())

    def paint_bone(bname):
        cols = np.empty((len(body.data.vertices), 4), dtype=np.float32)
        for i, d in enumerate(W):
            cols[i] = _weight_to_rgba(d.get(bname, 0.0))
        ca.data.foreach_set("color", cols.ravel())
        body.data.update()

    def aim(pos, target, scale):
        cam_o.location = Vector(pos)
        cam_o.rotation_euler = (Vector(target) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()
        cam_d.ortho_scale = scale

    panels = [
        ("01_shoulder_R_front.png",  bmap.get("shoulder.R"),  (0.0, -2.2, chest_z + 0.14), (0.0, 0.0, chest_z + 0.14), h * 0.42),
        ("02_shoulder_R_back.png",   bmap.get("shoulder.R"),  (0.0,  2.2, chest_z + 0.14), (0.0, 0.0, chest_z + 0.14), h * 0.42),
        ("03_upper_arm_R_front.png", bmap.get("upper_arm.R"), (0.0, -2.2, chest_z + 0.10), (0.0, 0.0, chest_z + 0.10), h * 0.48),
        ("04_upper_arm_R_back.png",  bmap.get("upper_arm.R"), (0.0,  2.2, chest_z + 0.10), (0.0, 0.0, chest_z + 0.10), h * 0.48),
        ("05_neck_front.png",        bmap.get("neck"),        (0.0, -2.2, neck_z - 0.02),  (0.0, 0.0, neck_z - 0.02),  h * 0.34),
        ("06_neck_back.png",         bmap.get("neck"),        (0.0,  2.2, neck_z - 0.02),  (0.0, 0.0, neck_z - 0.02),  h * 0.34),
        ("07_hips_front.png",        bmap.get("hips"),        (0.0, -2.2, hips_z + 0.06),  (0.0, 0.0, hips_z + 0.06),  h * 0.56),
        ("08_hips_back.png",         bmap.get("hips"),        (0.0,  2.2, hips_z + 0.06),  (0.0, 0.0, hips_z + 0.06),  h * 0.56),
        ("09_upper_leg_R_front.png", bmap.get("upper_leg.R"), (0.0, -2.2, hips_z - 0.16),  (0.0, 0.0, hips_z - 0.16),  h * 0.56),
        ("10_upper_leg_R_back.png",  bmap.get("upper_leg.R"), (0.0,  2.2, hips_z - 0.16),  (0.0, 0.0, hips_z - 0.16),  h * 0.56),
    ]
    if any("Breast_L" in d for d in W):
        panels.append(("11_Breast_L_front.png", "Breast_L", (0.0, -2.2, chest_z + 0.06), (0.0, 0.0, chest_z + 0.06), h * 0.38))
    if any("Glute_L" in d for d in W):
        panels.append(("12_Glute_L_back.png", "Glute_L", (0.0, 2.2, hips_z - 0.04), (0.0, 0.0, hips_z - 0.04), h * 0.44))

    rendered = []
    for fname, bname, pos, tgt, sc in panels:
        if not bname:
            continue
        paint_bone(bname)
        aim(pos, tgt, sc)
        fp = os.path.join(out_dir, fname)
        scene.render.filepath = fp
        bpy.ops.render.render(write_still=True)
        rendered.append(fp)

    return rendered


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(prog="audit_weights.py", description="Full-Body VRM Weight Bleed Auditor")
    parser.add_argument("--input", required=True, help="Input .vrm, .blend, or .glb")
    parser.add_argument("--out-json", default=None, help="Save structured audit JSON report")
    parser.add_argument("--heatmaps", default=None, help="Optional directory to render weight heatmap PNGs")
    parser.add_argument("--strict", action="store_true", help="Exit with code 2 if any critical check fails")
    args = parser.parse_args(argv)

    load_input_scene(args.input)
    arm, body, head, hair, all_meshes = find_avatar_objects()
    bmap = resolve_bone_map(arm)
    report = run_audit(arm, body, head, hair, all_meshes, bmap)

    if args.heatmaps:
        report["heatmaps"] = render_heatmaps(arm, body, head, hair, all_meshes, bmap, args.heatmaps)

    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")

    s = report["summary"]
    print(f"VRM_AUDIT_{s['status']}", json.dumps(s))
    for c in report["checks"]:
        if c["status"] == "FAIL":
            detail = f"max={c.get('maxWeight', c.get('count'))} verts={c.get('vertsOverThresh', c.get('count'))}"
            print(f"  [{c['severity'].upper()}] {c['id']}: {c['description']} ({detail})")

    if args.strict and s["criticalFails"] > 0:
        sys.exit(2)


if __name__ == "__main__":
    main()
