"""Joint weights taken from how elastic skin would fold (as-rigid-as-possible deformation).

The skin around a joint is posed as an elastic sheet: far ends follow their bone, the middle
finds its own shape. The weight kept for each vertex is the one that comes closest to that
shape over all poses, smoothed over the surface. Needs NumPy and SciPy. glTF axes, metres.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu


def rot(axis, deg):
    x, y, z = np.array(axis, float) / np.linalg.norm(axis)
    t = np.radians(deg)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(t) * k + (1 - np.cos(t)) * k @ k


def cotan(P, F):
    """Symmetric cotangent edge weights, clamped so slivers cannot dominate."""
    I, J, W = [], [], []
    for k in range(3):
        i, j, o = F[:, (k + 1) % 3], F[:, (k + 2) % 3], F[:, k]
        u, v = P[i] - P[o], P[j] - P[o]
        c = (u * v).sum(1) / np.maximum(np.linalg.norm(np.cross(u, v), axis=1), 1e-9)
        I.append(i), J.append(j), W.append(np.clip(c, 0.05, 4) / 2)
    I, J, W = map(np.concatenate, (I, J, W))
    A = sp.coo_matrix((np.r_[W, W], (np.r_[I, J], np.r_[J, I])), shape=(len(P),) * 2).tocsr()
    A.sum_duplicates()
    return A


def arap(P, A, fixed, target, goal, pull, x0, rounds):
    """Elastic shape with `fixed` vertices at `target`; the rest is drawn weakly to `goal`."""
    C = A.tocoo()
    i, j, w = C.row, C.col, C.data
    L = (sp.diags(np.asarray(A.sum(1)).ravel()) - A).tocsr()
    fr, fx = np.flatnonzero(~fixed), np.flatnonzero(fixed)
    lu = splu((L[fr][:, fr] + pull * sp.eye(len(fr))).tocsc())
    x = x0.copy()
    x[fx] = target[fx]
    e = P[i] - P[j]
    known = L[fr][:, fx] @ x[fx]
    for _ in range(rounds):
        S = np.zeros((len(P), 3, 3))
        np.add.at(S, i, w[:, None, None] * np.einsum("ni,nj->nij", e, x[i] - x[j]))
        U, _, Vt = np.linalg.svd(S)
        Vt[:, 2] *= np.sign(np.linalg.det(U @ Vt))[:, None]
        R = np.einsum("nji,nkj->nik", Vt, U)
        b = np.zeros((len(P), 3))
        np.add.at(b, i, 0.5 * w[:, None] * np.einsum("nij,nj->ni", R[i] + R[j], e))
        x[fr] = lu.solve(b[fr] - known + pull * goal[fr])
    return x


def fit_joint(P, A, pivot, poses, parent, child, start, smooth, pull=0.02, step=20, rounds=25):
    """Share (0..1) of the child bone per vertex.

    parent / child: masks that stay rigid with each bone. poses: [(deg -> rotation, deg), ...].
    start: current share, used as the first guess.
    """
    fixed = parent | child
    num, den = np.zeros(len(P)), np.zeros(len(P))
    for turn, deg in poses:
        n = max(1, int(np.ceil(abs(deg) / step)))
        x = None
        for s in range(1, n + 1):
            moved = (P - pivot) @ turn(deg * s / n).T + pivot
            goal = P + start[:, None] * (moved - P)
            x = arap(P, A, fixed, np.where(child[:, None], moved, P), goal, pull, goal if x is None else x, rounds)
        d = moved - P
        num += (d * (x - P)).sum(1)
        den += (d * d).sum(1)
    fr, fx = np.flatnonzero(~fixed), np.flatnonzero(fixed)
    scale = np.median(den[fr])
    L = (sp.diags(np.asarray(A.sum(1)).ravel()) - A).tocsr()
    a = child.astype(float)
    a[fr] = splu((smooth * L[fr][:, fr] + sp.diags(den[fr] / scale)).tocsc()).solve(
        num[fr] / scale - smooth * (L[fr][:, fx] @ a[fx]))
    return np.clip(a, 0, 1)
