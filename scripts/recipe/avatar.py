"""Give any VRM 1.0 the names the recipe works with, and put its own names back on save.

Bones become hips, upper_leg.L, ... and the skinned meshes Body, Head and Hair. Avatars that the
recipe would damage or measure wrongly are refused with the reason (`Unsupported`).
"""
import numpy as np

HUMAN = {"hips": "hips", "spine": "spine", "chest": "chest", "upperChest": "upperChest", "neck": "neck", "head": "head"}
for _s, _S in (("left", "L"), ("right", "R")):
    HUMAN.update({_s + a: f"{b}.{_S}" for a, b in (
        ("Shoulder", "shoulder"), ("UpperArm", "upper_arm"), ("LowerArm", "lower_arm"), ("Hand", "hand"),
        ("UpperLeg", "upper_leg"), ("LowerLeg", "lower_leg"), ("Foot", "foot"))})
NEEDED = ("hips", "spine", "neck", "head", "upper_leg.L", "upper_leg.R", "lower_leg.L", "lower_leg.R", "upper_arm.L", "upper_arm.R",
          "lower_arm.L", "lower_arm.R")
TRUNK = [n for n in HUMAN.values() if n not in ("neck", "head")]


class Unsupported(ValueError):
    pass


def _skinned(j):
    return [n for n in j["nodes"] if "mesh" in n and "skin" in n]


def _bones(j):
    """{canonical name: node index}, from the VRM data or, in a plain GLB, from nodes already called like that."""
    ext = j.get("extensions", {})
    if "VRMC_vrm" in ext:
        found = {HUMAN[k]: v["node"] for k, v in ext["VRMC_vrm"]["humanoid"]["humanBones"].items() if k in HUMAN}
    elif "VRM" in ext:
        raise Unsupported("this is a VRM 0.x file; convert it to VRM 1.0 first (the VRM add-on for Blender does it)")
    else:
        found = {n["name"]: i for i, n in enumerate(j["nodes"]) if n.get("name") in HUMAN.values()}
    # The recipe needs the bone the arms hang from; it is optional in VRM
    if "upperChest" not in found:
        for k in ("chest", "spine"):
            if k in found and (k != "spine" or "chest" not in found):
                found["upperChest"] = found[k]
                if k == "chest":
                    del found[k]
                break
    lost = [k for k in NEEDED if k not in found and not (k == "spine" and "upperChest" in found)]
    if lost:
        raise Unsupported("humanoid bones not found: " + ", ".join(lost))
    return found


def _bones_used(g, node):
    joints, out = g.j["skins"][node["skin"]]["joints"], set()
    for q in g.j["meshes"][node["mesh"]]["primitives"]:
        J, w = g.view(q["attributes"]["JOINTS_0"]), g.view(q["attributes"]["WEIGHTS_0"])
        out |= {joints[k] for k in np.unique(J[w > 0])}
    return out


def _bone_mass(g, node, bones):
    """(weight on trunk and limbs, weight on the head, total) of one skinned mesh."""
    j = g.j
    joints = j["skins"][node["skin"]]["joints"]
    kind = {bones[k]: 0 for k in TRUNK if k in bones} | {bones["head"]: 1}
    out = np.zeros(3)
    for q in j["meshes"][node["mesh"]]["primitives"]:
        a = q["attributes"]
        w = g.view(a["WEIGHTS_0"]).astype(float)
        used = np.zeros(len(w), bool)
        used[g.view(q["indices"]).ravel()] = True
        by = np.bincount(g.view(a["JOINTS_0"])[used].ravel(), w[used].ravel(), len(joints)) / (max(w.max(), 1e-9) if w.max() > 1.5 else 1)
        for k, m in zip(joints, by):
            out[2] += m
            if k in kind:
                out[kind[k]] += m
    return out


def _meshes(g, bones, body_only):
    nodes = _skinned(g.j)
    mass = {id(n): _bone_mass(g, n, bones) for n in nodes}
    by_name = {n.get("name"): n for n in nodes}
    body = by_name.get("Body") or max(nodes, key=lambda n: mass[id(n)][0])
    rest = [n for n in nodes if n is not body]
    if mass[id(body)][0] < 500:
        raise Unsupported("no mesh is skinned to the body bones")

    def pick(exact, test, size):
        if exact in by_name and by_name[exact] is not body:
            return by_name[exact]
        got = [n for n in rest if test(n)]
        return max(got, key=size) if got else None

    def morphs(n):
        return max(len(q.get("targets", [])) for q in g.j["meshes"][n["mesh"]]["primitives"])
    head = pick("Head", lambda n: morphs(n) > 3 or any(t in (n.get("name") or "").lower() for t in ("head", "face")), morphs)
    hair = pick("Hair", lambda n: n is not head and "hair" in (n.get("name") or "").lower(), lambda n: mass[id(n)][2])
    # Weights change in Body only: clothes in a mesh of their own would stay behind (skirts and tails with their own bones do not)
    apart = [n.get("name") for n in rest if n is not head and n is not hair and mass[id(n)][0] > max(150, 0.5 * mass[id(n)][2])]
    if apart and not body_only:
        raise Unsupported(f"clothes or limbs in separate meshes ({', '.join(map(str, apart))}): join them to "
                          f"'{body.get('name')}' first, or use --body-only and look for skin coming through them")
    return {"Body": body, "Head": head, "Hair": hair}


def adopt(g, body_only=False):
    """Rename in place. Returns {"original name": ...} for the report."""
    j = g.j
    need = [e for e in j.get("extensionsRequired", []) if e in ("KHR_draco_mesh_compression", "EXT_meshopt_compression", "KHR_mesh_quantization")]
    if need:
        raise Unsupported(f"compressed file ({', '.join(need)}): export it without compression")
    if not _skinned(j):
        raise Unsupported("no skinned mesh")
    bones = _bones(j)
    for n in _skinned(j):
        for q in j["meshes"][n["mesh"]]["primitives"]:
            if "JOINTS_1" in q["attributes"]:
                raise Unsupported("more than 4 bones per vertex: limit the weights to 4 first")
            if q.get("mode", 4) != 4 or "indices" not in q or not {"NORMAL", "JOINTS_0", "WEIGHTS_0"} <= set(q["attributes"]):
                raise Unsupported(f"mesh '{n.get('name')}' is not made of indexed triangles with normals and weights")
    # The file must be at rest in the same place as the mesh, or every distance below is wrong
    wm = g.world_matrices()
    human = set(bones.values())
    for n in _skinned(j):
        sk = j["skins"][n["skin"]]
        bind = g.view(sk["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
        used = _bones_used(g, n)
        if any(np.abs(wm[b] @ m - np.eye(4)).max() > 0.02 for b, m in zip(sk["joints"], bind) if b in human and b in used):
            raise Unsupported(f"mesh '{n.get('name')}' was not bound in the rest pose: apply the rest pose and transforms, then export again")
    if wm[bones["upper_arm.L"]][0, 3] <= wm[bones["upper_arm.R"]][0, 3]:
        raise Unsupported("the avatar does not face +Z")
    arm = wm[bones["lower_arm.L"]][:3, 3] - wm[bones["upper_arm.L"]][:3, 3]
    if arm[0] < 0.9 * np.linalg.norm(arm):
        raise Unsupported("the rest pose is not a T-pose")

    new = {i: name for name, i in bones.items()}
    parts = _meshes(g, bones, body_only)
    new.update({next(i for i, n in enumerate(j["nodes"]) if n is node): name for name, node in parts.items() if node is not None})
    taken = set(new.values())
    g.own_names = {}
    for i, n in enumerate(j["nodes"]):
        name = new.get(i)
        if name is None and n.get("name") in taken:
            name = f"{n['name']}~{i}"
        if name is not None and name != n.get("name"):
            g.own_names[id(n)] = (n, n.get("name"))
            n["name"] = name
    return {k: (g.own_names.get(id(n), (n, k))[1] if n is not None else None) for k, n in parts.items()}


def restore(g):
    for n, name in g.own_names.values():
        if name is None:
            n.pop("name", None)
        else:
            n["name"] = name
