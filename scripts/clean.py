"""Remove the turntable / table, the strip where the object touches it, and everything not attached
to the object from one scan session cloud.

    clean.py IN.ply OUT.ply [--render PNG] [--plane ID|none] [--object ID]

    import clean
    res = clean.detect(P, N)          P, N: N x 3 arrays (mm, unit normals); a dict to clean, a refusal
                                      {"refused", "candidates"}, or None when there is nothing to delete
    res = clean.detect(P, N, plane=3) cut along candidate 3 (ids from a refusal); plane="none": nothing
    res = clean.detect(P, N, obj=2)   take candidate piece 2 as the object (ids from the picture)
    clean.render_candidates(P, N, res, PNG)   the refusal's picture: candidate planes with their ids
    clean.clean_file(IN, OUT, render=None, plane=None, obj=None)
    drop, k = clean.detached(P)       indices of the points in k pieces not attached to the object, on
                                      any cloud, raw or fused (step 3's rule without a plane, below)
    clean.drop_detached(PLY, render=None)   rewrite a PLY, cloud or mesh, without them

The support plane is chosen automatically only in clear cases; otherwise detect() refuses with a
one-line reason and the candidate planes, and whoever runs it picks one (or none) from the picture.
Exit code 2 of the command line is a refusal (OUT is then a copy of IN).

IN    a session cloud as crealityscan.py exports it: the raw model.ply (x y z intensity nx ny nz,
      float32) or a fused one (x y z nx ny nz, optionally with a triangle face list). Binary
      little-endian PLY; scanner normals are used to tell the air side of a plane from the
      material side, so they are required.
OUT   the kept points with every vertex property byte-for-byte as in IN, in IN's order (faces of a
      mesh are kept if all three corners are kept, re-indexed); `pcl` reads it like the input.
--render PNG   one picture: the cloud before (removed parts coloured by the step that removed
      them) and after, in the frame of the support plane, four views each, the id of every
      candidate piece for the object beside it, with a line to it, in the "before" views; on a refusal, the
      candidate planes with their ids (render_candidates).
--plane ID|none   cut along candidate ID without choosing, or delete nothing.
--object ID   take candidate piece ID (step 3) as the object instead of the one the rule picks;
      only where the cloud is cut along a plane.

A cloud with no support plane loses only small pieces not attached to its largest piece (step 3
without a plane); with none of those, OUT is a copy of IN.

Method:
1. find the plane the object stands on, in clear cases only. A plane carries the scene if the scene
   stands on its air side and (almost) nothing is on its material side within its own footprint.
   A carrying plane is a clear support if little lies on its material side anywhere that a lower
   carrying plane does not explain (`under`: under a face of the object there is the object's body,
   e.g. the top face of a box with the marker anchor on it, in a session cleaned by hand) and it
   reaches well beyond the object standing on it (`beyond`: a base or ledge of the object is
   covered by the object); clearly not one past the other thresholds; unclear in between. The
   highest clear support is taken (the turntable over the table) unless an unclear one lies higher
   or a carrying plane is tilted to it: then detect() refuses. No carrying plane but faces clearly
   of the object: steps 2 and 3 are skipped; only what detached() finds goes: pieces smaller than
   SPECK_SHARE of the largest piece and not attached to it;
2. drop everything below plane + h, h = upper tail of the plane's own residuals + one point spacing:
   that removes the turntable / table surface, the contact strip and all below;
3. split what is left into connected pieces; keep the object - the piece nearest the middle of the
   support's visible surface among the pieces of at least OBJECT_SHARE of the largest (the
   candidates, numbered from 0 by size, largest first; --object picks one by that number) - plus every
   piece touching it, hidden under it (feet, the marker anchor) or roofing it; streaks, marker
   anchors at the turntable's rim and the rest go.
"""
import os
import sys
import textwrap

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, Delaunay, cKDTree

# ---------------------------------------------------------------- PLY in / out, format preserved

_TYPES = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2",
          "ushort": "u2", "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
          "float": "f4", "float32": "f4", "double": "f8", "float64": "f8"}


def read_ply(path):
    """Header lines, vertex records (structured array, file layout) and faces (M x 3 int) or None."""
    raw = open(path, "rb").read()
    end = raw.index(b"end_header") + len(b"end_header")
    end += 2 if raw[end:end + 2] == b"\r\n" else 1
    head = raw[:end].decode("ascii").splitlines()
    fmt, elems = None, []
    for line in head:
        t = line.split()
        if t[:1] == ["format"]:
            fmt = t[1]
        elif t[:1] == ["element"]:
            elems.append({"name": t[1], "n": int(t[2]), "props": []})
        elif t[:1] == ["property"]:
            elems[-1]["props"].append(t[1:])
    if fmt != "binary_little_endian":
        raise ValueError(f"{path}: {fmt} PLY not supported, only binary_little_endian")
    if elems[0]["name"] != "vertex":
        raise ValueError(f"{path}: the first element must be vertex")
    vt = np.dtype([(p[-1], "<" + _TYPES[p[0]]) for p in elems[0]["props"]])
    V = np.frombuffer(raw, vt, count=elems[0]["n"], offset=end)
    F, off = None, end + V.nbytes
    for e in elems[1:]:
        if e["name"] == "face" and len(e["props"]) == 1 and e["props"][0][:3] in (["list", "uchar", "int"], ["list", "uint8", "int32"]):
            ft = np.dtype([("c", "u1"), ("i", "<i4", (3,))])
            Fa = np.frombuffer(raw, ft, count=e["n"], offset=off)
            if e["n"] and (Fa["c"] == 3).all():
                F = Fa["i"].copy()
            else:
                print(f"{path}: faces are not all triangles, dropped from the output", file=sys.stderr)
        else:
            print(f"{path}: element {e['name']} is not copied to the output", file=sys.stderr)
        break  # only the element right after the vertices is read
    return head, V, F


def write_ply(path, head, V, keep, F):
    """IN's header with new counts, the kept vertex records unchanged, faces re-indexed."""
    Vk = V[keep]
    Fk = None
    if F is not None:
        remap = np.full(len(V), -1, np.int32)  # PLY indices are int32; half the memory on 18 M faces
        remap[keep] = np.arange(keep.sum(), dtype=np.int32)
        Fr = remap[F]
        Fk = Fr[(Fr >= 0).all(1)].astype("<i4")
    out = []
    skip = False
    for line in head:
        t = line.split()
        if t[:2] == ["element", "vertex"]:
            out.append(f"element vertex {len(Vk)}")
            skip = False
        elif t[:1] == ["element"]:
            skip = not (t[1] == "face" and Fk is not None)
            if not skip:
                out.append(f"element face {len(Fk)}")
        elif t[:1] == ["property"] and skip:
            continue
        else:
            out.append(line)
    with open(path, "wb") as f:
        f.write(("\n".join(out) + "\n").encode("ascii"))
        f.write(Vk.tobytes())
        if Fk is not None:
            fa = np.empty(len(Fk), np.dtype([("c", "u1"), ("i", "<i4", (3,))]))
            fa["c"], fa["i"] = 3, Fk
            f.write(fa.tobytes())


# ---------------------------------------------------------------- geometry helpers

def voxel_down(P, N, v):
    """Voxel averages of points and normals: centres and unit normals."""
    k = np.floor((P - P.min(0)) / v).astype(np.int64)
    m = k.max(0) + 1
    lin = (k[:, 0] * m[1] + k[:, 1]) * m[2] + k[:, 2]
    _, inv, cnt = np.unique(lin, return_inverse=True, return_counts=True)
    Q = np.zeros((len(cnt), 3)); np.add.at(Q, inv, P); Q /= cnt[:, None]
    M = np.zeros((len(cnt), 3)); np.add.at(M, inv, N)
    M /= np.linalg.norm(M, axis=1, keepdims=True) + 1e-12
    return Q, M


def plane_basis(n):
    a = np.cross(n, [1.0, 0, 0]) if abs(n[0]) < 0.9 else np.cross(n, [0, 1.0, 0])
    a /= np.linalg.norm(a)
    return a, np.cross(n, a)


def fit_plane(X):
    C = X.mean(0)
    w, V = np.linalg.eigh(np.cov((X - C).T))
    return V[:, 0], C


def ransac_planes(Q, M, eps, cos_a, min_in, max_planes, rng):
    """Sequential RANSAC with point+normal hypotheses on the downsampled cloud.
    A plane is every point within eps of it with a normal within the angle: coplanar patches
    (the two halves of a turntable split by the object) stay one plane."""
    free = np.ones(len(Q), bool)
    planes = []
    while len(planes) < max_planes:
        idx = np.flatnonzero(free)
        if len(idx) < min_in:
            break
        best = (0, None, None)
        for h in rng.choice(idx, min(400, len(idx)), replace=False):
            n = M[h]
            c = (free & (np.abs((Q - Q[h]) @ n) < eps) & (np.abs(M @ n) > cos_a)).sum()
            if c > best[0]:
                best = (c, n, Q[h])
        if best[0] < min_in:
            break
        n, c0 = best[1], best[2]
        for _ in range(2):  # least-squares refit on the inliers
            ok = free & (np.abs((Q - c0) @ n) < eps) & (np.abs(M @ n) > cos_a)
            n, c0 = fit_plane(Q[ok])
        ok = free & (np.abs((Q - c0) @ n) < eps) & (np.abs(M @ n) > cos_a)
        if (M[ok] @ n).mean() < 0:  # orient to the air side: scanner normals point out of the surface
            n = -n
        free &= ~ok
        planes.append({"n": n, "c": c0, "in": np.flatnonzero(ok)})
    return planes


def footprint(U, cell):
    """Convex hull (as a Delaunay triangulation) of the densely covered cells of 2D points U:
    sparse streaks that happen to cross the plane do not widen it."""
    k = np.floor(U / cell).astype(np.int64)
    _, inv, cnt = np.unique(k[:, 0] * 10_000_000 + k[:, 1], return_inverse=True, return_counts=True)
    dense = cnt[inv] >= 0.25 * np.median(cnt)
    pts = U[dense]
    if len(pts) < 4:
        return None, 0.0
    hull = ConvexHull(pts)
    return Delaunay(pts[hull.vertices]), hull.volume


def spacing(P, rng):
    """Point spacing: the median nearest-neighbour distance over a sample of 20 000 points."""
    s = rng.choice(len(P), min(20000, len(P)), replace=False)
    # a tree built without balancing gives the same distances, several times faster on 9 M points
    tree = cKDTree(P, balanced_tree=False, compact_nodes=False)
    return float(np.median(tree.query(P[s], k=2)[0][:, 1]))


def components(X, r):
    """Connected pieces of points X: points in the same or touching voxels of size r are linked."""
    k = np.floor((X - X.min(0)) / r).astype(np.int64) + 1
    m = k.max(0) + 2
    lin = (k[:, 0] * m[1] + k[:, 1]) * m[2] + k[:, 2]
    u, inv = np.unique(lin, return_inverse=True)
    rows, cols = [], []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                off = (dx * m[1] + dy) * m[2] + dz
                if off <= 0:
                    continue
                j = np.searchsorted(u, u + off)
                j = np.minimum(j, len(u) - 1)
                hit = u[j] == u + off
                rows.append(np.flatnonzero(hit)); cols.append(j[hit])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    g = coo_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(len(u), len(u)))
    nc, lab = connected_components(g, directed=False)
    return nc, lab[inv]


def object_pieces(U, lab, nc, mid, among=None):
    """The candidates for the object among the connected pieces `lab` (0..nc-1) of points with
    in-plane coordinates U: the pieces (of `among`, all when None) of at least OBJECT_SHARE of the
    largest of them, as (their labels by size, largest first, equal sizes by label; the distance of
    each one's centroid from `mid`, the middle of the support's visible surface). The position in
    the first array is the candidate's id."""
    size = np.bincount(lab, minlength=nc)
    cen = np.stack([np.bincount(lab, U[:, 0], nc), np.bincount(lab, U[:, 1], nc)], 1) / np.maximum(size, 1)[:, None]
    pool = np.arange(nc) if among is None else among
    pool = pool[size[pool] >= OBJECT_SHARE * size[pool].max()]
    pool = pool[np.argsort(-size[pool], kind="stable")]
    return pool, np.linalg.norm(cen[pool] - mid, axis=1)


def middle_piece(U, lab, nc, mid, among=None):
    """The object among the connected pieces `lab` of points with in-plane coordinates U: the
    candidate of object_pieces() whose centroid lies nearest `mid`. Not simply the largest piece:
    marker anchors at the rim of a turntable are larger than a small part; and not only a piece
    standing on the plane: a part set on a stand the scanner does not see hangs above it."""
    pool, dist = object_pieces(U, lab, nc, mid, among)
    return pool[np.argmin(dist)]


def beyond(Q, U, h, inside, tri, inl, band, v):
    """How far a support-like plane reaches beyond the object standing on it, on the coarse copy:
    the area of its footprint outside the convex hull of the object over it (middle_piece() among
    the pieces over its footprint), over the area of that hull."""
    up = np.flatnonzero(h > band)
    nc, lab = components(Q[up], 2 * v)
    ins = np.bincount(lab, weights=inside[up].astype(float), minlength=nc)
    over = np.flatnonzero(ins > 0)
    k = middle_piece(U[up], lab, nc, U[inl].mean(0), over if len(over) else None)
    Um = U[up[lab == k]]
    hull = ConvexHull(Um)
    ph = Delaunay(Um[hull.vertices])
    g = 2 * v                           # raster the footprint finely enough for a thin rim
    lo, hi = U[inl].min(0), U[inl].max(0)
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0], g), np.arange(lo[1], hi[1], g))
    G = np.stack([gx.ravel(), gy.ravel()], 1)
    inF = tri.find_simplex(G) >= 0
    free = float((inF & (ph.find_simplex(G) < 0)).sum() * g * g)
    return free / hull.volume


# A plane that carries the scene is a clear support, clearly not one, or unclear, by two numbers
# (see candidates()); between the two thresholds of each lies a grey zone that makes it unclear.
# under: what lies on its material side that a lower support does not explain, over what stands on
#   its air side. Measured: turntables and tables 0.000-0.087; a turntable's rim is not even seen,
#   0.000-0.002 over a table; the object's own base on the turntable 0.15; the top face of a box
#   with the marker anchor on it, cleaned by hand, 2.4-2.7.
UNDER_OK, UNDER_NOT = 0.1, 1.0
# beyond: its footprint outside the hull of the object standing on it, over that hull. Measured:
#   turntables 0.39-86 (0.39 under a case covering 71% of it); the object's own base 0.06; tables
#   under a turntable 0.05-0.83 (they lie lower and do not matter then).
BEYOND_OK, BEYOND_NOT = 0.25, 0.1
# with no support plane, a piece not attached to the largest one is dropped only if it is smaller
# than this share of the largest piece; a larger one may be a second object and stays. Measured:
#   streaks and table remnants 0.0015 at most in hand-cleaned clouds, 0.0023 in a fused one; the
#   tip of a tool lying in its stand, 0.0062 and 4 links away, is kept by the hull test instead.
SPECK_SHARE = 0.01
# the object is looked for only among the pieces of at least this share of the largest one: streaks
# near the middle do not compete with it. Measured: a camera module standing on its lens, 7.6 k
# points, 0.14 of the largest marker anchor at the turntable's rim.
OBJECT_SHARE = 0.1

# classes of detect()'s `classes`
KEPT, BELOW, STRIP, PIECES = 0, 1, 2, 3


class BadChoice(ValueError):
    """A plane or object id given to detect() that is not one of this cloud's candidates."""

# ---------------------------------------------------------------- the method

def candidates(P, N):
    """The candidate planes of the cloud and what is needed to cut along one of them. Deterministic
    (fixed seed, planes in the order the RANSAC finds them), so the ids are the same every time the
    same cloud is read. Each candidate: id, normal (to the air side: scanner normals point out of a
    surface), offset (normal . x = offset, mm), origin, inliers (coarse voxels), area (footprint,
    mm2), load (coarse voxels on its air side), carries (the scene stands on it and nothing is
    behind it within its footprint), and for those that carry: under, beyond, verdict
    ("support", "unclear", "rejected"; "-" for the rest)."""
    rng = np.random.default_rng(0)
    sp = spacing(P, rng)
    diag = float(np.linalg.norm(np.ptp(P, 0)))
    v = max(diag / 400, 4 * sp)        # coarse voxel: ~400 cells across the scene
    Q, M = voxel_down(P, N, v)
    eps, cos_a = 1.5 * v, np.cos(np.radians(15))
    planes = ransac_planes(Q, M, eps, cos_a, max(50, len(Q) // 100), 8, rng)
    band = 2 * v                       # beyond the plane's own thickness at the coarse scale
    cands, work = [], []
    for i, pl in enumerate(planes):
        n, c = pl["n"], pl["c"]
        a, b = plane_basis(n)
        U = np.stack([(Q - c) @ a, (Q - c) @ b], 1)
        tri, area = footprint(U[pl["in"]], 5 * v)
        h = (Q - c) @ n
        inside = tri.find_simplex(U) >= 0 if tri is not None else np.zeros(len(Q), bool)
        A = int((inside & (h > band)).sum())
        B = int((inside & (h < -band)).sum())
        # the scene stands on its air side (>= 2% of it within its footprint) and (almost) nothing is
        # behind it within its footprint: a face of the object has the object's own walls behind it
        cands.append({"id": i, "normal": n, "origin": c, "offset": float(n @ c), "inliers": len(pl["in"]),
                      "area": float(area), "load": int((h > band).sum()),
                      "carries": bool(A >= 0.02 * len(Q) and B <= 0.1 * A), "verdict": "-"})
        work.append((h, U, inside, tri, pl["in"]))
    car = [c for c in cands if c["carries"]]
    for S in car:
        h, U, inside, tri, inl = work[S["id"]]
        # under: the material side, anywhere, apart from a lower carrying plane and what is on or
        # under it. Under the turntable there is the table; under the table, stray streaks. Under a
        # face of the object there is the object's own body (the walls of a box under its top face).
        lower = [Y for Y in car if Y is not S and Y["normal"] @ S["normal"] > cos_a
                 and np.median(h[work[Y["id"]][4]]) < -band]
        explained = np.zeros(len(Q), bool)
        for Y in lower:
            explained |= work[Y["id"]][0] < band
        S["under"] = int(((h < -band) & ~explained).sum()) / max(1, S["load"])
        S["beyond"] = beyond(Q, U, h, inside, tri, inl, band, v)
        if S["under"] >= UNDER_NOT or S["beyond"] <= BEYOND_NOT:
            S["verdict"] = "rejected"
        elif S["under"] <= UNDER_OK and S["beyond"] >= BEYOND_OK:
            S["verdict"] = "support"
        else:
            S["verdict"] = "unclear"
    # heights along the normal of the carrying plane with the most on its air side
    if car:
        R = max(car, key=lambda c: c["load"])
        for c in cands:
            c["height_mm"] = float(np.median((Q[work[c["id"]][4]] - R["origin"]) @ R["normal"]))
    ctx = {"sp": sp, "v": v, "eps": eps, "cos_a": cos_a, "band": band}
    return cands, ctx


def _describe(c):
    return (f"plane {c['id']} ({c['verdict']}: under {c['under']:.2f}, beyond {c['beyond']:.2f}, "
            f"{c['height_mm']:+.1f} mm)")


def choose(cands, ctx):
    """The support plane when the case is clear: (candidate, None); nothing carries the scene but
    faces clearly of the object: (None, None), nothing to delete; else (None, reason)."""
    live = [c for c in cands if c["verdict"] in ("support", "unclear")]
    if not live:
        return None, None
    sup = [c for c in live if c["verdict"] == "support"]
    if not sup:
        return None, "no plane is clearly the support: " + "; ".join(map(_describe, live))
    # the highest clear support (the turntable over the table); any plane that might be a support
    # lying higher, or tilted to it, makes the case unclear
    S = max(sup, key=lambda c: c["height_mm"])
    rivals = [c for c in live if c is not S and (abs(c["normal"] @ S["normal"]) <= ctx["cos_a"]
                                                 or c["height_mm"] > S["height_mm"] + ctx["band"])]
    if rivals:
        return None, f"{_describe(S)} looks like the support, but " + "; ".join(
            _describe(c) + (" is tilted to it" if abs(c["normal"] @ S["normal"]) <= ctx["cos_a"] else " lies higher")
            for c in rivals)
    return S, None


def _public(cands):
    keys = ("id", "offset", "inliers", "area", "load", "carries", "verdict", "under", "beyond", "height_mm")
    return [{"normal": [float(x) for x in c["normal"]], **{k: c[k] for k in keys if k in c}} for c in cands]


def detached(P, sp=None):
    """The pieces of cloud P (N x 3, mm; a raw or a fused cloud) not attached to the object. P is
    split into connected pieces (link 4 x spacing, as step 3; `sp` is measured when None); a piece
    goes if it has under 10 points, or if it is smaller than SPECK_SHARE of the largest piece, its
    nearest point is farther than 3 x link from it and it is not inside its convex hull (the tip of
    a tool lying in its stand is). Returns the indices into P to delete and the number of pieces."""
    if sp is None:
        sp = spacing(P, np.random.default_rng(0))
    link = 4 * sp
    nc, lab = components(P, link)
    size = np.bincount(lab, minlength=nc)
    main = int(np.argmax(size))
    keep_lab = size >= max(10, SPECK_SHARE * size[main])
    # each piece's points in their order in P, without a pass over P per piece
    order = np.argsort(lab, kind="stable")
    start = np.concatenate([[0], np.cumsum(size)])
    Xm = P[order[start[main]:start[main + 1]]]
    Xm = Xm[:: max(1, len(Xm) // 400000)]
    tm, hull = cKDTree(Xm), None
    for k in np.flatnonzero((size >= 10) & ~keep_lab):
        Xk = P[order[start[k]:start[k + 1]]][:: max(1, int(size[k]) // 2000)]
        keep_lab[k] = tm.query(Xk, k=1)[0].min() <= 3 * link
        if not keep_lab[k]:  # inside the largest piece's hull: a part of it, like step 3's "under"
            hull = Delaunay(Xm[ConvexHull(Xm).vertices]) if hull is None else hull
            keep_lab[k] = (hull.find_simplex(Xk) >= 0).mean() > 0.9
    return np.flatnonzero(~keep_lab[lab]), int((~keep_lab).sum())


def _pieces_only(P, drop, cands):
    """A cleaning of the points `drop` alone (nothing below, no strip, `plane` None), framed for
    render_sheet by the candidate plane with the most on its air side, carrying ones first."""
    ref = max(cands, key=lambda cd: (cd["carries"], cd["load"]), default=None)
    n, c = (ref["normal"], ref["origin"]) if ref else (np.array([0.0, 0.0, 1.0]), P.mean(0))
    classes = np.full(len(P), KEPT, np.int8)
    classes[drop] = PIECES
    return {"delete": drop, "classes": classes, "normal": n, "origin": c, "plane": None,
            "candidates": _public(cands),
            "summary": {"points": len(P), "kept": len(P) - len(drop), "below": 0, "strip": 0,
                        "pieces": len(drop), "layer_mm": 0.0, "plane_d_mm": float("nan"), "plane": None}}


def specks(P, cands, ctx):
    """No support plane: a cleaning of what detached() finds, or None if it finds nothing."""
    drop, _ = detached(P, ctx["sp"])
    return _pieces_only(P, drop, cands) if len(drop) else None


def detect(P, N, plane=None, obj=None):
    """What to delete from the cloud P (N x 3, mm) with unit normals N (N x 3).

    plane=None: the support plane is chosen automatically, only in clear cases. Returns
      a dict to clean: `delete` (indices into P), `classes` (per point: KEPT, BELOW the plane, STRIP
        at the contact, PIECES not attached to the object), `normal` and `origin` of the plane
        (normal on the air side), `plane` (its candidate id), `candidates`, `object` (the id of the
        candidate piece taken as the object), `objects` (per candidate piece, largest first: `id`,
        `points`, `dist_mm` of its centroid from the middle of the support), `object_of` (per point:
        its candidate piece id, -1 for a point in none), `summary` (points, kept, below, strip,
        pieces, layer_mm, plane_d_mm, plane, object, object_count: how many candidates);
      a refusal: {"refused": one-line reason, "candidates": [...], "eps_mm", "delete": no indices};
        an agent picks a candidate id from render_candidates()'s picture, or "none";
      with no plane carrying the scene except faces that are clearly the object's own (a session
        cleaned by hand, or no table at all): specks() - a cleaning of small pieces not attached to
        the largest one (`plane` None, nothing below, no strip), or None when there are none.
    plane=<candidate id>: cut along that candidate, no choice (BadChoice for an id that is not a
      candidate). plane="none": delete nothing (`delete` empty, `plane` "none").
    obj=<id>: take candidate piece `id` as the object instead of the one nearest the middle of the
      support (BadChoice for an id that is not one of `objects`). It applies only where the cloud is
      cut along a plane; a refusal, plane="none" and a cloud with no support plane ignore it."""
    n_all = len(P)
    if isinstance(plane, str):
        if plane != "none":
            raise BadChoice(f"plane must be a candidate id or 'none', not {plane!r}")
        return {"delete": np.empty(0, np.int64), "classes": np.full(n_all, KEPT, np.int8), "plane": "none",
                "summary": {"points": n_all, "kept": n_all, "below": 0, "strip": 0, "pieces": 0,
                            "layer_mm": 0.0, "plane_d_mm": float("nan"), "plane": "none"}}
    cands, ctx = candidates(P, N)
    if plane is None:
        S, why = choose(cands, ctx)
        if S is None:
            if why is None:
                return specks(P, cands, ctx)
            return {"refused": why, "candidates": _public(cands), "eps_mm": ctx["eps"],
                    "delete": np.empty(0, np.int64)}
    else:
        ids = [c["id"] for c in cands]
        if plane not in ids:
            raise BadChoice(f"no candidate plane {plane!r}: the candidates are {ids}")
        S = cands[ids.index(plane)]
    sp, eps, cos_a = ctx["sp"], ctx["eps"], ctx["cos_a"]

    # ---- refine the support plane on the full cloud, robustly
    n, c = S["normal"], S["origin"]
    sel = (np.abs((P - c) @ n) < eps) & (N @ n > cos_a)
    for _ in range(3):
        n2, c2 = fit_plane(P[sel])
        n2 = n2 if n2 @ n > 0 else -n2
        r = (P - c2) @ n2
        rs = r[sel]
        med = np.median(rs); mad = 1.4826 * np.median(np.abs(rs - med))
        sel = (np.abs(r - med) < max(4 * mad, 2 * sp)) & (N @ n2 > cos_a)
        n, c = n2, c2
    h = (P - c) @ n
    cut = float(np.quantile(h[sel], 0.999)) + sp

    # ---- 2. the contact strip and everything below it
    below = h < 0
    strip = (h >= 0) & (h < cut)
    rest = ~(below | strip)

    # ---- 3. connected pieces of the rest
    link = 4 * sp
    ir = np.flatnonzero(rest)
    nc, lab = components(P[ir], link)
    size = np.bincount(lab, minlength=nc)
    hl = h[ir]
    low = np.full(nc, np.inf); np.minimum.at(low, lab, hl)
    top = np.full(nc, -np.inf); np.maximum.at(top, lab, hl)
    a, b = plane_basis(n)
    U = np.stack([(P[ir] - c) @ a, (P[ir] - c) @ b], 1)
    pool, dist = object_pieces(U, lab, nc, np.stack([(P[sel] - c) @ a, (P[sel] - c) @ b], 1).mean(0))
    if obj is None:
        obj = int(np.argmin(dist))
    elif not 0 <= obj < len(pool):
        raise BadChoice(f"no object {obj!r}: there are {len(pool)} candidates, 0..{len(pool) - 1}")
    main = pool[obj]
    rank = np.full(nc, -1); rank[pool] = np.arange(len(pool))
    object_of = np.full(n_all, -1)
    object_of[ir] = rank[lab]
    keep_lab = np.zeros(nc, bool); keep_lab[main] = True
    # pieces touching the object (within a few link radii), under its roof inside its footprint, or
    # a roof over it: covering it and starting above its middle (a board the scan shows apart from
    # the lens it stands on)
    Xm, Um = P[ir[lab == main]], U[lab == main]
    tri, _ = footprint(Um, 5 * link)
    tm = cKDTree(Xm[:: max(1, len(Xm) // 400000)])
    Um_s = Um[:: max(1, len(Um) // 2000)]
    attach_r = 3 * link
    for k in np.flatnonzero((size >= 10) & ~keep_lab):
        Xk, Uk = P[ir[lab == k]], U[lab == k]
        dmin = tm.query(Xk[:: max(1, len(Xk) // 2000)], k=1)[0].min()
        under = tri is not None and (tri.find_simplex(Uk) >= 0).mean() > 0.9 and top[k] <= top[main]
        roof = False
        if not under and low[k] > (low[main] + top[main]) / 2:
            tk, _ = footprint(Uk, 5 * link)
            roof = tk is not None and (tk.find_simplex(Um_s) >= 0).mean() > 0.9
        if dmin <= attach_r or under or roof:
            keep_lab[k] = True
    keep = np.zeros(n_all, bool)
    keep[ir[keep_lab[lab]]] = True

    classes = np.full(n_all, PIECES, np.int8)
    classes[keep], classes[below], classes[strip] = KEPT, BELOW, STRIP
    return {"delete": np.flatnonzero(~keep), "classes": classes, "normal": n, "origin": c,
            "plane": S["id"], "candidates": _public(cands), "object": obj, "object_of": object_of,
            "objects": [{"id": i, "points": int(size[k]), "dist_mm": float(dist[i])} for i, k in enumerate(pool)],
            "summary": {"points": n_all, "kept": int(keep.sum()), "below": int(below.sum()),
                        "strip": int(strip.sum()), "pieces": int((rest & ~keep).sum()),
                        "layer_mm": cut, "plane_d_mm": float(n @ c), "plane": S["id"], "object": obj,
                        "object_count": len(pool)}}


# ---------------------------------------------------------------- files and pictures

def normals_mm(V):
    """Points and normals of PLY vertex records, float64."""
    if not {"nx", "ny", "nz"} <= set(V.dtype.names):
        raise ValueError("the cloud has no normals (nx ny nz): the air side of a plane cannot be told")
    return (np.stack([V["x"], V["y"], V["z"]], 1).astype(np.float64),
            np.stack([V["nx"], V["ny"], V["nz"]], 1).astype(np.float64))


def clean_file(src, dst, render=None, plane=None, obj=None):
    """Write `src` without what detect(plane=plane, obj=obj) deletes to `dst` (a copy when nothing is deleted:
    no support plane and no loose pieces, a refusal, plane "none"). Returns the summary of detect(),
    None when detect() found nothing to delete, or on a refusal {"refused", "candidates", "points",
    "kept"} (kept == points).
    The picture to `render`: render_sheet() when it cleans, render_candidates() on a refusal."""
    head, V, F = read_ply(src)
    P, N = normals_mm(V)
    res = detect(P, N, plane=plane, obj=obj)
    cleans = res is not None and "refused" not in res and res.get("plane") != "none"
    write_ply(dst, head, V, res["classes"] == KEPT if cleans else np.ones(len(V), bool), F)
    if res is not None and "refused" in res:
        if render:
            render_candidates(P, N, res, render)
        return {"refused": res["refused"], "candidates": res["candidates"], "points": len(P), "kept": len(P)}
    if cleans and render:
        render_sheet(render, P, N, res)
    return res and res["summary"]


def drop_detached(path, render=None):
    """Rewrite the PLY `path` (a cloud or a mesh, e.g. a fused session) without what detached()
    finds; a face goes with any of its corners. The picture to `render` first (render_sheet,
    framed by the candidate planes of a sample of the cloud) when something goes; the file is
    untouched when nothing goes or anything fails. Returns {"points", "kept", "pieces"}."""
    head, V, F = read_ply(path)
    P = np.stack([V["x"], V["y"], V["z"]], 1).astype(np.float64)
    drop, pieces = detached(P)
    out = {"points": len(P), "kept": len(P) - len(drop), "pieces": pieces}
    if not len(drop):
        return out
    if render:  # on every k-th point: the picture shows under 1 M points anyway
        k = max(1, len(P) // 1000000)
        Ps, Ns = normals_mm(V[::k])
        res = _pieces_only(P, drop, candidates(Ps, Ns)[0])
        render_sheet(render, Ps, Ns, dict(res, classes=res["classes"][::k]))
    keep = np.ones(len(P), bool)
    keep[drop] = False
    tmp = path + ".tmp"
    try:
        write_ply(tmp, head, V, keep, F)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return out


# distinct colours of candidate planes in render_candidates(), by id
_CAND_COLOURS = np.array([(31, 119, 180), (214, 39, 40), (44, 160, 44), (255, 127, 14), (148, 103, 189),
                          (23, 190, 207), (227, 119, 194), (188, 189, 34)], float)


def _big_font(size):
    from PIL import ImageFont
    for f in ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/arial.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size)  # Pillow >= 10.1
    except TypeError:
        return ImageFont.load_default()


def _label_spots(L, ids, box, cell=8, outside=False):
    """Where to write each id in one view. L is the image of what each pixel shows: an id, -1
    another point, -2 nothing; `box` the size of a written id in pixels. An id owns the cells of
    the image where most of the drawn pixels are its own; its id goes to the owned cell deepest
    inside the owned area that does not collide with an id written before. With `outside` (small
    pieces the id would hide) it goes instead to the cell nearest the owned area where the box
    covers no pixel of any id and no id written before, when there is one. Ids with the fewest
    owned cells choose first; an id not seen in this view gets no spot here. Returns
    {id: ((u, v), end)} pixel centres, `end` the owned cell nearest a spot outside, else None."""
    from scipy import ndimage
    h, w = L.shape[0] // cell, L.shape[1] // cell
    Lc = L[:h * cell, :w * cell].reshape(h, cell, w, cell)
    drawn = (Lc > -2).sum((1, 3))
    own = {i: ((Lc == i).sum((1, 3)) * 2 > drawn) & (drawn >= cell) for i in ids}
    bw, bh = box[0] / cell, box[1] / cell
    yy, xx = np.mgrid[:h, :w]
    if outside:  # the box centred in a free cell lies inside the image and covers no pixel of any id
        hy, hx = int(np.ceil(bh / 2)), int(np.ceil(bw / 2))
        free = ~ndimage.binary_dilation(np.isin(Lc, ids).any((1, 3)), np.ones((2 * hy + 1, 2 * hx + 1), bool))
        free &= (yy >= hy) & (yy < h - hy) & (xx >= hx) & (xx < w - hx)
    out, put = {}, []
    for i in sorted((i for i in ids if own[i].any()), key=lambda i: (own[i].sum(), i)):
        clash = np.zeros((h, w), bool)
        for py, px in put:
            clash |= (np.abs(yy - py) < bh) & (np.abs(xx - px) < bw)
        end = None
        if outside and (free & ~clash).any():
            dist, (ny, nx) = ndimage.distance_transform_edt(~own[i], return_indices=True)
            y, x = np.unravel_index(np.argmin(np.where(free & ~clash, dist, np.inf)), dist.shape)
            end = ((nx[y, x] + 0.5) * cell, (ny[y, x] + 0.5) * cell)
        else:
            depth = ndimage.distance_transform_edt(np.pad(own[i], 1))[1:-1, 1:-1]
            cy, cx = yy[own[i]].mean(), xx[own[i]].mean()
            depth -= 1e-3 * np.hypot(yy - cy, xx - cx)  # of equally deep cells, the one nearer the middle
            score = np.where(own[i], depth - 1000.0 * clash, -np.inf)  # a clash only when nothing else is left
            y, x = np.unravel_index(np.argmax(score), score.shape)
        put.append((y, x))
        out[i] = (((x + 0.5) * cell, (y + 0.5) * cell), end)
    return out


def _draw_ids(im, proj, Xs, ls, vw, ids, font, outside=False, colours=None):
    """Write each id of `ids` large, on a box of its colour (`colours` {id: rgb}, else its colour
    in _CAND_COLOURS), on the part of `im` (a pcv.render picture of the points Xs seen from `vw`,
    `proj` its projector) that shows the points labelled `ls` == id; with `outside`, beside that
    part and joined to it by a line of its colour, so the part stays visible. A part not seen in
    this view gets no id."""
    import pcv
    from PIL import ImageDraw
    # which id each pixel shows: the same projection and nearest-point rule as pcv.render
    uv = proj(Xs).astype(int)
    uv[:, 0] = np.clip(uv[:, 0], 0, im.width - 1)
    uv[:, 1] = np.clip(uv[:, 1], 0, im.height - 1)
    flat = uv[:, 1] * im.width + uv[:, 0]
    o = np.lexsort((-(Xs @ pcv.view_basis(*vw)[2]), flat))
    first = np.ones(len(o), bool)
    first[1:] = flat[o][1:] != flat[o][:-1]
    L = np.full(im.width * im.height, -2)
    L[flat[o][first]] = ls[o][first]
    dr = ImageDraw.Draw(im)
    x0, y0, x1, y1 = dr.textbbox((0, 0), str(max(ids)), font=font, anchor="mm")  # the widest id, framed below
    box = (x1 - x0 + 16, y1 - y0 + 12)
    for i, ((u, w), end) in _label_spots(L.reshape(im.height, im.width), ids, box, outside=outside).items():
        col = colours[i] if colours else tuple(int(x) for x in _CAND_COLOURS[i % len(_CAND_COLOURS)])
        if end:
            dr.line([(u, w), end], fill=(0, 0, 0), width=7)
            dr.line([(u, w), end], fill=col, width=3)
        t = str(i)
        x0, y0, x1, y1 = dr.textbbox((u, w), t, font=font, anchor="mm")
        dr.rectangle([x0 - 8, y0 - 6, x1 + 8, y1 + 6], fill=col, outline=(0, 0, 0), width=3)
        dr.text((u, w), t, fill=(255, 255, 255), font=font, anchor="mm", stroke_width=2, stroke_fill=(0, 0, 0))


def render_candidates(P, N, result, png):
    """The picture for a refusal: the cloud from four views in the frame of the plane carrying the
    most, every candidate plane in its own colour with its id drawn large on the part of it seen in
    each view, other points grey; a legend line per candidate. An agent answers with the id of the
    table / turntable, or "none"."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import pcv
    from PIL import Image, ImageDraw
    cands, eps, cos_a = result["candidates"], result["eps_mm"], np.cos(np.radians(15))
    lab = np.full(len(P), -1)
    for cd in cands:  # a point on two planes goes to the lower id
        n = np.asarray(cd["normal"])
        lab[(lab < 0) & (np.abs(P @ n - cd["offset"]) < eps) & (N @ n > cos_a)] = cd["id"]
    ref = max(cands, key=lambda cd: (cd["carries"], cd["load"]))
    n = np.asarray(ref["normal"])
    a, b = plane_basis(n)
    R = np.stack([a, b, n])
    X, Nn = (P - n * ref["offset"]) @ R.T, N @ R.T
    col = np.full((len(P), 3), 200.0)
    col[lab >= 0] = _CAND_COLOURS[lab[lab >= 0] % len(_CAND_COLOURS)]
    step = max(1, len(X) // 900000)
    Xs, ls = X[::step], lab[::step]
    font, small = _big_font(56), _big_font(18)
    views = [("side", (0, 8)), ("side, turned 90 deg", (90, 8)), ("oblique", (235, 35)), ("top", (0, 90))]
    ims = []
    for title, vw in views:
        tmp = f"{png}.tmp.png"
        proj = pcv.render(tmp, Xs, Nn[::step], view=vw, px=900, colours=col[::step])
        im = Image.open(tmp).convert("RGB")
        os.remove(tmp)
        ImageDraw.Draw(im).text((8, 6), title, fill=(0, 0, 0), font=small)
        _draw_ids(im, proj, Xs, ls, vw, [cd["id"] for cd in cands], font)
        ims.append(im)
    W = max(ims[0].width + ims[1].width, ims[2].width + ims[3].width)
    rows = [max(ims[0].height, ims[1].height), max(ims[2].height, ims[3].height)]
    head = textwrap.wrap(f"refused: {result['refused']}", 150)
    legend = [(f"{cd['id']}: {cd['verdict']}, {cd['inliers']} coarse inliers, footprint {cd['area']:.0f} mm2"
               + (f", height {cd['height_mm']:+.1f} mm" if "height_mm" in cd else "")
               + (f", under {cd['under']:.2f}, beyond {cd['beyond']:.2f}" if "under" in cd else ""), cd["id"])
              for cd in cands]
    top = 10 + 24 * (len(head) + len(legend)) + 10
    sheet = Image.new("RGB", (W, top + sum(rows)), "white")
    dr = ImageDraw.Draw(sheet)
    y = 10
    for t in head:
        dr.text((10, y), t, fill=(0, 0, 0), font=small); y += 24
    for t, i in legend:
        dr.rectangle([10, y + 2, 28, y + 20], fill=tuple(int(x) for x in _CAND_COLOURS[i % len(_CAND_COLOURS)]))
        dr.text((36, y), t, fill=(0, 0, 0), font=small); y += 24
    sheet.paste(ims[0], (0, top)); sheet.paste(ims[1], (ims[0].width, top))
    sheet.paste(ims[2], (0, top + rows[0])); sheet.paste(ims[3], (ims[2].width, top + rows[0]))
    sheet.save(png)


def render_sheet(path, P, N, res):
    """One picture: the cloud before, removed parts coloured (grey below the plane, red the strip,
    orange pieces not attached) and, when the cloud was cut along a plane, the id of each candidate
    piece for the object beside it with a line to it, and after, in the frame of the support plane (with none,
    the frame _pieces_only() picked), four views each."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import pcv
    from PIL import Image, ImageDraw
    n, c, cls, s = res["normal"], res["origin"], res["classes"], res["summary"]
    a, b = plane_basis(n)
    X = (P - c) @ np.stack([a, b, n]).T
    Nn = N @ np.stack([a, b, n]).T
    # in-plane axes along the object's long side, so the side views look along its faces
    Xk = X[cls == KEPT]
    w, E = np.linalg.eigh(np.cov(Xk[::max(1, len(Xk) // 100000), :2].T))
    th = np.arctan2(E[1, 1], E[0, 1])
    Rz = np.array([[np.cos(th), np.sin(th), 0], [-np.sin(th), np.cos(th), 0], [0, 0, 1]])
    X, Nn = X @ Rz.T, Nn @ Rz.T
    pal = np.array([[70, 140, 215], [120, 120, 120], [220, 40, 40], [240, 150, 30]], float)
    views = [("side A", (90, 3)), ("side B", (0, 3)), ("oblique", (235, 35)), ("top", (0, 90))]
    rows = []
    removed = (f"grey below the plane {s['below']}, red strip 0..{s['layer_mm']:.2f} mm {s['strip']}, "
               if s.get("plane") is not None else "")
    objects = res.get("objects")
    taken = f", object {s['object']} of {len(objects)} taken (each id joined to its piece by a line)" if objects else ""
    font = _big_font(40)
    for before, mask, label in ((True, np.ones(len(X), bool), f"before: {s['points']} points, {removed}"
                                                              f"orange not attached {s['pieces']}{taken}"),
                                (False, cls == KEPT, f"after: {s['kept']} points")):
        step = max(1, int(mask.sum()) // 900000)
        ims, drawn = [], []
        Xs = X[mask][::step]
        for t, vw in views:
            tmp = f"{path}.tmp.png"
            proj = pcv.render(tmp, Xs, Nn[mask][::step], view=vw, px=520,
                              colours=pal[cls[mask]][::step], title=t)
            ims.append(Image.open(tmp).convert("RGB"))
            os.remove(tmp)
            drawn.append((proj, vw))
        if before and objects:  # each view padded to the row's height: a flat side view gets room for the ids below it
            H = max(i.height for i in ims)
            # an id in the colour its piece is drawn in: blue when the piece stays, orange when it goes
            idc = {o["id"]: tuple(int(v) for v in pal[np.bincount(cls[res["object_of"] == o["id"]]).argmax()])
                   for o in objects}
            for k, (proj, vw) in enumerate(drawn):
                im = Image.new("RGB", (ims[k].width, H), "white")
                im.paste(ims[k], (0, 0))
                _draw_ids(im, proj, Xs, res["object_of"][mask][::step], vw, list(idc), font,
                          outside=True, colours=idc)
                ims[k] = im
        row = Image.new("RGB", (sum(i.width for i in ims), max(i.height for i in ims) + 22), "white")
        ImageDraw.Draw(row).text((8, 4), label, fill=(0, 0, 0))
        x = 0
        for i in ims:
            row.paste(i, (x, 22))
            x += i.width
        rows.append(row)
    sheet = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows)), "white")
    y = 0
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height
    sheet.save(path)


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) < 2:
        print(__doc__)
        sys.exit(1)
    pl = a[a.index("--plane") + 1] if "--plane" in a else None
    ob = a[a.index("--object") + 1] if "--object" in a else None
    try:
        s = clean_file(a[0], a[1], render=a[a.index("--render") + 1] if "--render" in a else None,
                       plane=None if pl is None else pl if pl == "none" else int(pl),
                       obj=None if ob is None else int(ob))
    except ValueError as e:
        sys.exit(str(e))
    if s is None:
        print("no support plane and no loose pieces: nothing to delete, copied as is")
    elif "refused" in s:
        print(f"refused, copied as is: {s['refused']}\n"
              f"pick the support with --plane <id> (or --plane none) from the picture")
        sys.exit(2)
    elif s.get("plane") == "none":
        print("--plane none: nothing deleted, copied as is")
    elif s.get("plane") is None:
        print(f"no support plane: deleted {s['pieces']} points of small pieces not attached to the object; "
              f"kept {s['kept']} -> {a[1]}")
    else:
        print(f"deleted {s['points'] - s['kept']} of {s['points']} points: {s['below']} below the plane, "
              f"{s['strip']} in the 0..{s['layer_mm']:.3f} mm strip, {s['pieces']} not attached; "
              f"kept {s['kept']} -> {a[1]}; object {s['object']} (--object ID takes another, "
              f"ids on the --render picture)")
