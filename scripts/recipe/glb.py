"""Read and edit an exported .vrm / .glb in place (no Blender). Used by recipe.py."""
import io
import json
import struct
from pathlib import Path

import numpy as np

import avatar
import fixes as fx

UP, SIDE, FWD = 1, 0, 2  # glTF: Y up
DT = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def read_json(path):
    raw = Path(path).read_bytes()
    if raw[:4] != b"glTF":
        raise avatar.Unsupported("not a binary .vrm / .glb file")
    return json.loads(raw[20:20 + struct.unpack("<I", raw[12:16])[0]])


class Glb:
    def __init__(self, path, body_only=False):
        raw = Path(path).read_bytes()
        if raw[:4] != b"glTF":
            raise avatar.Unsupported("not a binary .vrm / .glb file")
        n = struct.unpack("<I", raw[12:16])[0]
        self.j = json.loads(raw[20:20 + n])
        self.b = bytearray(raw[28 + n:])
        self.parts = avatar.adopt(self, body_only)

    def world_matrices(self):
        return world_matrices(self.j)

    def view(self, i):
        """Writable array over accessor i."""
        a = self.j["accessors"][i]
        if "sparse" in a or "bufferView" not in a:
            raise avatar.Unsupported("sparse mesh data is not supported")
        bv = self.j["bufferViews"][a["bufferView"]]
        dt, c = np.dtype(DT[a["componentType"]]), NC[a["type"]]
        if bv.get("byteStride", dt.itemsize * c) != dt.itemsize * c:
            raise avatar.Unsupported("interleaved mesh data is not supported: import and export it once in Blender")
        return np.frombuffer(self.b, dt, a["count"] * c, bv.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, c)

    def replace_view(self, i, data):
        """Swap the bytes of a bufferView, shifting everything stored after it."""
        bv = self.j["bufferViews"][i]
        start, old = bv.get("byteOffset", 0), bv["byteLength"]
        room = old + (-old % 4)
        self.b[start:start + room] = data + b"\0" * (-len(data) % 4)
        shift = len(data) + (-len(data) % 4) - room
        for v in self.j["bufferViews"]:
            if v.get("byteOffset", 0) > start:
                v["byteOffset"] += shift
        bv["byteLength"] = len(data)
        self.j["buffers"][0]["byteLength"] = len(self.b)

    def save(self, path):
        avatar.restore(self)
        t = json.dumps(self.j, ensure_ascii=False, separators=(",", ":")).encode()
        t += b" " * (-len(t) % 4)
        b = bytes(self.b) + b"\0" * (-len(self.b) % 4)
        Path(path).write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(t) + len(b))
                               + struct.pack("<I4s", len(t), b"JSON") + t + struct.pack("<I4s", len(b), b"BIN\0") + b)


def world_matrices(j):
    N = j["nodes"]
    out = [None] * len(N)

    def local(n):
        if "matrix" in n:
            return np.array(n["matrix"], float).reshape(4, 4).T
        x, y, z, w = n.get("rotation", (0, 0, 0, 1))
        m = np.eye(4)
        m[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                              [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                              [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]) * np.array(n.get("scale", (1, 1, 1)))
        m[:3, 3] = n.get("translation", (0, 0, 0))
        return m

    def walk(i, m):
        out[i] = m @ local(N[i])
        for c in N[i].get("children", []):
            walk(c, out[i])
    for r in j["scenes"][j.get("scene", 0)]["nodes"]:
        walk(r, np.eye(4))
    return out


def moved_vertices(g, accessor, n):
    """Vertices that a morph target moves (dense or sparse accessor)."""
    a, out = g.j["accessors"][accessor], np.zeros(n, bool)
    if "bufferView" in a and "sparse" not in a:
        return np.abs(g.view(accessor)).max(1) > 1e-4
    if "bufferView" in a:
        out[:] = True  # dense data plus a patch: take no risk
    if "sparse" in a:
        s = a["sparse"]
        i, bv = s["indices"], g.j["bufferViews"][s["indices"]["bufferView"]]
        out[np.frombuffer(g.b, DT[i["componentType"]], s["count"], bv.get("byteOffset", 0) + i.get("byteOffset", 0)).astype(int)] = True
    return out


class Mesh:
    """All primitives of one skinned node merged into single arrays, with write-back."""

    def __init__(self, glb, node_name):
        j = glb.j
        nd = next(n for n in j["nodes"] if n.get("name") == node_name and "mesh" in n)
        self.glb, self.prims = glb, j["meshes"][nd["mesh"]]["primitives"]
        self.names = [j["nodes"][k]["name"] for k in j["skins"][nd["skin"]]["joints"]]
        P, N, U, F, W, off = [], [], [], [], [], 0
        self.span = []
        self.moved = []
        for q in self.prims:
            a = q["attributes"]
            p = glb.view(a["POSITION"]).astype(float)
            w = glb.view(a["WEIGHTS_0"])
            w = w.astype(float) / (1.0 if w.dtype.kind == "f" else np.iinfo(w.dtype).max)
            d = np.zeros((len(p), len(self.names)))
            np.add.at(d, (np.arange(len(p))[:, None], glb.view(a["JOINTS_0"]).astype(int)), w)
            f = glb.view(q["indices"]).reshape(-1, 3).astype(int)
            mv = np.zeros(len(p), bool)
            for t in q.get("targets", []):
                if "POSITION" in t:
                    mv |= moved_vertices(glb, t["POSITION"], len(p))
            self.span.append((off, off + len(p), sum(map(len, F)), sum(map(len, F)) + len(f)))
            P.append(p); N.append(glb.view(a["NORMAL"]).astype(float)); F.append(f + off); W.append(d); self.moved.append(mv)
            off += len(p)
        self.P, self.N, self.F, self.W = np.vstack(P), np.vstack(N), np.vstack(F), np.vstack(W)
        self.W /= np.maximum(self.W.sum(1, keepdims=True), 1e-12)
        self.moved = np.concatenate(self.moved)
        _, self.first, inv = np.unique(np.round(self.P, 6), axis=0, return_index=True, return_inverse=True)
        self.weld = inv.ravel()

    def write_weights(self, W):
        W = fx.clamp4(W)
        changed = np.abs(W - self.W).max(1) > 1e-6
        k = np.argsort(-W, axis=1, kind="stable")[:, :4]
        w = np.take_along_axis(W, k, 1)
        for (a, b, _, _), q in zip(self.span, self.prims):
            J, V = self.glb.view(q["attributes"]["JOINTS_0"]), self.glb.view(q["attributes"]["WEIGHTS_0"])
            m = changed[a:b]
            J[m] = np.where(w[a:b][m] > 0, k[a:b][m], 0)
            v = w[a:b][m]
            if V.dtype.kind == "f":
                V[m] = v
            else:
                top = np.iinfo(V.dtype).max
                r = np.round(v * top).astype(int)
                r[:, 0] += top - r.sum(1)
                V[m] = r
        self.W = W
        return int(changed.sum())

    def write_faces(self, F, keep=None):
        for (a, _, s, e), q in zip(self.span, self.prims):
            f = F[s:e] - a
            if keep is not None:
                f = f[keep[s:e]]
            v = self.glb.view(q["indices"])
            v[:f.size] = f.reshape(-1, 1)
            self.glb.j["accessors"][q["indices"]]["count"] = int(f.size)

    def write_positions(self, delta):
        done = set()
        for (a, b, _, _), q in zip(self.span, self.prims):
            i = q["attributes"]["POSITION"]
            if i in done:  # primitives may share one vertex buffer
                continue
            done.add(i)
            p = self.glb.view(i)
            p += delta[a:b].astype(p.dtype)
            self.glb.j["accessors"][i].update(min=p.min(0).tolist(), max=p.max(0).tolist())

    def write_normals(self, N):
        for (a, b, _, _), q in zip(self.span, self.prims):
            self.glb.view(q["attributes"]["NORMAL"])[:] = N[a:b]


def model_scale(*meshes):
    """1.0 for a 1.65 m character."""
    return (max(m.P[:, UP].max() for m in meshes if m is not None) - meshes[0].P[:, UP].min()) / 1.65


def fill_small_holes(g, node_name="Body", scale=1.0):
    """Close pinholes in the mesh, where the dark inside shows once the body moves. Returns [(verts, mm)]."""
    m = Mesh(g, node_name)
    used = [a["bufferView"] for a in g.j["accessors"] if "bufferView" in a]
    if any(q.get("targets") or any(used.count(g.j["accessors"][i]["bufferView"]) != 1 for i in (*q["attributes"].values(), q["indices"]))
           for q in m.prims):
        return []  # these buffers cannot grow
    P, F = m.P[m.first], m.weld[m.F]
    raw = {}  # welded vertex -> its copies in the file
    for i, w in enumerate(m.weld):
        raw.setdefault(int(w), []).append(i)
    isle = fx.components(len(m.P), m.F)
    prim = np.searchsorted([b for _, b, _, _ in m.span], np.arange(len(m.P)), side="right")
    new_v, new_f, done = [[] for _ in m.prims], [[] for _ in m.prims], []
    for loop, tri in fx.small_holes(P, F, max_size=0.055 * scale):
        # Texture from the island that covers most of the border; the other corners take the closest one of it.
        votes = [isle[r] for v in loop for r in raw[v]]
        k = max(set(votes), key=votes.count)
        own = [next((r for r in raw[v] if isle[r] == k), None) for v in loop]
        have = [i for i, r in enumerate(own) if r is not None]
        q = prim[own[have[0]]]
        at = {}
        for v, r in zip(loop, own):
            uv = r if r is not None else own[min(have, key=lambda i: np.linalg.norm(P[loop[i]] - P[v]))]
            at[v] = len(new_v[q])
            new_v[q].append((r if r is not None else raw[v][0], uv))
        new_f[q] += [[at[v] for v in t] for t in tri.tolist()]
        done.append((len(loop), round(float(np.ptp(P[loop], axis=0).max() * 1000))))
    for (a, b, s, e), q, vs, f in zip(m.span, m.prims, new_v, new_f):
        if not vs:
            continue
        att, off = q["attributes"], b - a
        idx = g.view(q["indices"]).dtype
        if off + len(vs) > np.iinfo(idx).max:
            raise avatar.Unsupported("this mesh has no room for new vertices (16-bit indices)")
        src, uv = np.array(vs).T
        extra = {}
        for name, i in att.items():
            if name in ("JOINTS_0", "WEIGHTS_0", "POSITION", "NORMAL"):  # may come from another primitive
                extra[i] = np.vstack([g.view(m.prims[prim[r]]["attributes"][name])[r - m.span[prim[r]][0]] for r in src])
            else:
                extra[i] = g.view(i)[uv - a]
        extra[q["indices"]] = (np.array(f) + off).reshape(-1, 1)
        for i, x in extra.items():
            old = g.view(i)
            data = np.vstack([old, x.astype(old.dtype)])
            acc = g.j["accessors"][i]
            del old
            g.replace_view(acc["bufferView"], data.tobytes())
            acc["count"] = len(data)
    return done


def is_helper(n):
    name = n.get("name") or ""
    return "mesh" in n and "skin" not in n and (name == "Cube" or name.startswith("EA_"))


def drop_helper_nodes(j):
    """Unlink Blender helpers (`Cube`, `EA_*`) that leaked into the export. Other unskinned meshes are props."""
    N = j["nodes"]
    bad = {i for i, n in enumerate(N) if is_helper(n)}
    lists = [s["nodes"] for s in j["scenes"]] + [n["children"] for n in N if "children" in n]
    for l in lists:
        l[:] = [i for i in l if i not in bad]
    names = [N[i].get("name") for i in sorted(bad)]
    for i in sorted(bad, reverse=True):
        mi = N[i].pop("mesh")
        if i == len(N) - 1:
            N.pop()
        if mi == len(j["meshes"]) - 1 and not any(n.get("mesh") == mi for n in N):
            j["meshes"].pop()
    for n in N:
        if n.get("children") == []:
            del n["children"]
    return names


def lower_hip_pivot(g, wm, drop):
    """Move both upper_leg joints down without moving the mesh or any other joint."""
    j = g.j
    N = j["nodes"]
    parent = {c: i for i, n in enumerate(N) for c in n.get("children", [])}
    cols = j.get("extensions", {}).get("VRMC_springBone", {}).get("colliders", [])
    d = np.array([0.0, -drop, 0.0])
    for i, n in enumerate(N):
        if n.get("name") not in ("upper_leg.L", "upper_leg.R"):
            continue
        n["translation"] = (np.array(n["translation"]) + wm[parent[i]][:3, :3].T @ d).tolist()
        back = wm[i][:3, :3].T @ d
        for c in n["children"]:
            N[c]["translation"] = (np.array(N[c]["translation"]) - back).tolist()
        for c in cols:
            if c["node"] == i:
                for shape in c["shape"].values():
                    for key in ("offset", "tail"):
                        if key in shape:
                            shape[key] = (np.array(shape[key]) - back).tolist()
        m = wm[i].copy()
        m[:3, 3] += d
        for sk in {k["inverseBindMatrices"]: k for k in j["skins"]}.values():
            if i in sk["joints"]:
                g.view(sk["inverseBindMatrices"])[sk["joints"].index(i)] = np.linalg.inv(m).T.ravel()


def jpeg_textures(g, quality=92):
    """Colour textures that Blender saved as PNG go back to JPEG, about 5 times lighter. Images that use alpha stay."""
    from PIL import Image
    colour = set()
    for m in g.j.get("materials", []):
        i = m.get("pbrMetallicRoughness", {}).get("baseColorTexture", {}).get("index")
        if i is not None:
            colour.add(g.j["textures"][i].get("source"))
    saved = {}
    for i in sorted(colour - {None}):
        im = g.j["images"][i]
        if im.get("mimeType") != "image/png" or "bufferView" not in im:
            continue
        bv = g.j["bufferViews"][im["bufferView"]]
        o = bv.get("byteOffset", 0)
        pic = Image.open(io.BytesIO(bytes(g.b[o:o + bv["byteLength"]])))
        if pic.convert("RGBA").getchannel("A").getextrema()[0] < 255:
            continue
        out = io.BytesIO()
        pic.convert("RGB").save(out, "JPEG", quality=quality, subsampling=0)
        if len(out.getvalue()) >= bv["byteLength"]:
            continue
        saved[im.get("name", str(i))] = [bv["byteLength"], len(out.getvalue())]
        g.replace_view(im["bufferView"], out.getvalue())
        im["mimeType"] = "image/jpeg"
    return saved
