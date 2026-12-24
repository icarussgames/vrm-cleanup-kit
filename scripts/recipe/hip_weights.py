"""Local hip skinning in Blender world coordinates (metres, +Z up, -Y forward).

outer_lift and inner_span shape the two ends of the transition; recipe.py tries several.
"""
import numpy as np

BONES = ("hips", "upper_leg.L", "upper_leg.R", "Glute_L", "Glute_R")


def inseam_height(points, edges, center, joint_z, scale):
    """Find the lowest connected bridge. Two nearby legs are not a bridge."""
    a, b = edges.T
    x = points[:, 0] - center
    z = points[:, 2]
    mid = (z[a] + z[b]) * 0.5
    # Straightening may carry a nearly vertical inner-thigh edge across the
    # plane. Require a transverse span of at least half the edge length.
    candidates = ((x[a] * x[b] <= 0) & (mid > joint_z - 0.15 * scale)
                  & (mid < joint_z - 0.025 * scale))
    span = points[a[candidates]] - points[b[candidates]]
    crossings = mid[candidates][2 * np.abs(span[:, 0]) > np.linalg.norm(span, axis=1)]
    if len(crossings) < 6:
        return joint_z - 0.072 * scale, "skeleton"
    # Reject isolated edges below the fold, e.g. a loose strap.
    return float(np.percentile(crossings, 3)), "mesh"


def _smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _inner_ramp(t):
    # Linear core limits the peak gradient on the longest lever arm. Round
    # both ends with matching derivatives so the shaft and pelvis stay rigid.
    t = np.clip(t, 0.0, 1.0)
    u = np.minimum(t, 1.0 - t)
    ease = 0.15
    y = np.where(u < ease, u * u / (2 * ease), u - ease / 2) / (1 - ease)
    return np.where(t < 0.5, y, 1.0 - y)


def _relax(points, edges, target, iterations, radius):
    """Screened diffusion. Keep the analytical profile and its end points."""
    if not iterations or not len(edges):
        return target
    # Compact UV duplicates so every copy sees the same one-ring.
    _, first, inverse = np.unique(points, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.ravel()
    e = np.unique(np.sort(inverse[edges], axis=1), axis=0)
    p = points[first]
    a, b = e.T
    valid = (a != b) & ((p[a, 0] >= 0) == (p[b, 0] >= 0))
    a, b = a[valid], b[valid]
    src, dst = np.r_[a, b], np.r_[b, a]
    length = np.linalg.norm(p[src] - p[dst], axis=1)
    coeff = 1.0 / np.maximum(length, radius)
    total = np.bincount(src, coeff, minlength=len(p))
    result = target.copy()
    for col in range(target.shape[1]):
        base = target[first, col]
        value = base
        active = (base > 0) & (base < 1) & (total > 0)
        if not active.any():
            continue
        strength = 0.45 if col == 0 else 0.75
        for _ in range(iterations):
            sums = np.bincount(src, coeff * value[dst], minlength=len(p))
            mean = np.divide(sums, total, out=base.copy(), where=active)
            value = base + strength * (mean - base)
        result[:, col] = value[inverse]
    return result


def balance_hips(points, edges, weights, hips, left, right, scale, iterations=18, weld_mm=2.5,
                 preserve_sides=False, outer_lift=0.0, inner_span=0.078):
    """Redistribute just the pelvic bone budget in-place on an upright rest mesh.

    outer_lift raises the outer end of the hips-to-thigh transition and inner_span is the length of the inner one.
    """
    points = np.asarray(points, dtype=float)
    edges = np.asarray(edges, dtype=np.intp).reshape(-1, 2)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Expected positive avatar scale")
    joint_z = float(left[2] + right[2]) * 0.5
    seat, source = inseam_height(points, edges, hips[0], joint_z, scale)
    local = (points - np.asarray(hips)) / scale
    local[:, 0] *= 1 if left[0] > right[0] else -1
    joint = (joint_z - hips[2]) / scale
    fork = (seat - hips[2]) / scale
    # Keep all non-pelvic bones untouched, including spine and knee influences.
    ids = np.flatnonzero((np.abs(local[:, 0]) < 0.25)
                         & (local[:, 2] > fork - 0.18) & (local[:, 2] < 0.045))
    ids = np.array([i for i in ids if any(k in weights[i] for k in BONES)], dtype=np.intp)
    iterations = int(np.clip(iterations, 0, 30))
    stats = dict(enabled=True, crotchZ=round(float(seat), 5), source=source,
                 affectedVerts=0, bandVerts=0, iterations=iterations)
    if not len(ids):
        return stats
    p = local[ids]
    x, y, z = p.T
    old = np.array([[weights[i].get(k, 0.0) for k in BONES] for i in ids])
    mass = old.sum(axis=1)
    if preserve_sides:
        # After a rest-pose bake, the innermost vertices can pass through
        # the centre plane. Their pre-bake leg assignment is authoritative.
        known = (z < fork) & (old[:, 1] != old[:, 2])
        x[known] = np.copysign(np.maximum(np.abs(x[known]), 1e-9),
                               old[known, 1] - old[known, 2])
    # Blend two ramps, rather than moving a narrow ramp diagonally. The medial
    # edge attaches at the fork, while the lateral edge rotates at the socket.
    width = np.clip(abs(left[0] - right[0]) / (2 * scale), 0.060, 0.110)
    lateral = _smooth((np.abs(x) - 0.17 * width) / (1.45 * width))
    back = _smooth((y + 0.06) / 0.12)
    inner = _inner_ramp((fork - 0.001 - z) / inner_span)
    outer = _smooth(0.5 + (joint + 0.010 + outer_lift - 0.060 * back - z) / (0.096 + 0.072 * back))
    leg = inner + lateral * (outer - inner)
    # The glute springs are children of hips. They can use only the remaining
    # pelvic share, otherwise a strong preset moves the crease down the thigh.
    glute = np.where(x >= 0, old[:, 3], old[:, 4])
    glute *= _smooth((np.abs(x) - 0.004) / 0.037)
    mapping = np.full(len(points), -1, dtype=np.intp)
    mapping[ids] = np.arange(len(ids))
    e = mapping[edges]
    e = e[(e >= 0).all(axis=1)]
    radius = max(1e-6, weld_mm / (1000 * scale))
    leg, spring = _relax(p, e, np.column_stack((leg, glute)), iterations, radius).T
    leg = np.clip(leg, 0.0, 1.0) * mass
    spring = np.minimum(np.maximum(spring, 0), mass - leg)
    for row, i in enumerate(ids):
        other = {k: w for k, w in weights[i].items() if k not in BONES}
        slots = 4 - len(other)
        if slots < 1 or mass[row] <= 1e-6:
            continue
        side = 0 if x[row] >= 0 else 1
        parts = [(BONES[0], mass[row] - leg[row] - spring[row]),
                 (BONES[1 + side], leg[row]), (BONES[3 + side], spring[row])]
        parts = sorted(((k, float(v)) for k, v in parts if v > 1e-5),
                       key=lambda item: -item[1])[:slots]
        if not parts:
            continue
        # Dropping a tiny fifth influence must never rescale unrelated bones.
        keep = sum(v for _, v in parts)
        other.update({k: float(mass[row]) * v / keep for k, v in parts})
        if other != weights[i]:
            weights[i] = other
            stats["affectedVerts"] += 1
    stats["bandVerts"] = int(np.count_nonzero((leg > 1e-5) & (mass - leg > 1e-5)))
    return stats
