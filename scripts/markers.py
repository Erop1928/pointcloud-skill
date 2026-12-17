"""Register the sessions of one Creality Scan project by the markers the scanner saw, for when
`pcl align` cannot register their clouds.

    python markers.py align OUTDIR s0.ply s1.ply ... [--ref 0] [--pick i:a,b,c=x,y,z]...

Every cloud needs <stem>_markers.txt next to it, as crealityscan.py export writes it for a project
with two or more sessions: one marker per line, x y z nx ny nz r (mm, the session's frame); the
k-th line from 0 is marker k, the id used everywhere below. The clouds need normals, as exported.

Per session:
1. Markers left out: the table's, on the largest plane through marker centres (centre within
   0.5 mm, the marker's normal within 15 degrees of the plane's) when it holds 6 or more, and
   those farther than 300 mm from the session's cloud.
2. Against the reference session (--ref, default 0): rigid groups of corresponding markers among
   the rest. A triangle of a marker and two of its 7 nearest neighbours, every side 3 mm or longer,
   is matched to a triangle of the reference with the same sides within 0.4 mm and the same marker
   radii; the pose from the pair (Kabsch) takes in every marker that lands within 0.4 mm of a
   reference marker of the same radius, one to one, nearest first, and is fitted again until the
   group stops changing. The largest group (the lower rms among equals) is kept, its markers set
   aside and the search repeated, so a part and an anchor moved between sessions come out as two
   groups. A group has 3 markers or more.
3. Each group's pose is scored by its cloud fit: the share of 200 000 random points of the session
   that land within 0.5 mm of the reference cloud with normals agreeing (dot > 0.7). The best group
   is taken when it fits half of the points or more and is the only one or fits 1.5 times better
   than the next; otherwise, or with no group, the session is refused. Markers on anchors that
   stayed while the part was turned give the anchors' pose, under half: 29.5 and 33 % on two
   projects with markers only on anchors, 81 % on one with markers on the part. Two sides of a
   part that overlap little fall under half too (the right pose of one such pair: 37 %), so a
   refusal on fit asks the agent to look.
4. --pick i:a,b,c=x,y,z (one per session): session i's markers a, b, c are the reference's x, y, z.
   The pose from them takes in markers as in step 2, the table's and the far ones included, and is
   fitted again; no scoring. A pick that does not keep 3 markers within 0.4 mm is refused.

Writes to OUTDIR:
    T{i}.txt          4x4, row-major, session i -> reference frame, mm, as `pcl align` writes it
                      (the reference's is the identity); none for a refused session
    report.txt        per session: the markers left out, the groups by fit (size, rms, fit, marker
                      pairs session -> reference), the group taken, the pick or why it was refused
    markers_s{i}.png  the session's cloud from three sides, every marker circled with its id: grey
                      the table's, green the group taken (for the reference: taken for any
                      session), orange other groups, red the rest; with the table horizontal when
                      there is one; a marker hidden by the cloud or facing away is left out of that
                      view, the far ones out of all
Exit code 2 when a session is refused.
"""
import itertools
import os
import sys
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pcv

TOL_MM = 0.4             # triangle sides, and a marker's distance to its partner in a group
SAME_RADIUS_MM = 0.1     # marker radii are 1.5 or 3 mm
NEIGHBOURS = 7
MIN_SIDE_MM = 3.0
TABLE_MM, TABLE_DEG, TABLE_MIN, TABLE_TRIES = 0.5, 15.0, 6, 5000
FAR_MM = 300.0
FIT_MM, FIT_COS, FIT_POINTS = 0.5, 0.7, 200_000
BETTER = 1.5
MIN_FIT = 0.5
PICTURE_POINTS = 600_000
VIEWS = ((235, 30), (55, 30), (0, 90))
GREY, GREEN, ORANGE, RED = (110, 110, 110), (20, 150, 20), (235, 120, 0), (220, 20, 60)


def load(ply, rng, full):
    """The session's markers, which of them are the table's and far, and a random sample of its
    cloud (the whole cloud too when `full`)."""
    P, N, _ = pcv.read_ply(ply)
    with open(os.path.splitext(ply)[0] + "_markers.txt", encoding="utf-8") as f:
        M = np.array([l.split() for l in f if l.strip()], float).reshape(-1, 7)
    k = rng.choice(len(P), min(len(P), PICTURE_POINTS), replace=False)
    s = SimpleNamespace(ply=ply, M=M, S=P[k], SN=N[k], P=P if full else None, N=N if full else None)
    s.table, s.normal = table_markers(M, rng)
    far = cKDTree(s.S).query(M[:, :3])[0] > FAR_MM if len(M) else np.zeros(0, bool)
    s.far = far & ~s.table
    s.kept = ~s.table & ~s.far
    if s.normal is not None:  # towards the side the cloud is on
        s.origin = M[s.table, :3].mean(0)
        s.normal *= np.sign(np.median((s.S - s.origin) @ s.normal))
    return s


def table_markers(M, rng):
    """Mask of the markers on the largest plane through marker centres (centre within TABLE_MM,
    normal within TABLE_DEG of the plane's) and the plane's normal; none when it holds fewer than
    TABLE_MIN."""
    P, Nm = M[:, :3], M[:, 3:6]
    best, normal = np.zeros(len(M), bool), None
    if len(M) < TABLE_MIN:
        return best, None
    cos = np.cos(np.radians(TABLE_DEG))
    for _ in range(TABLE_TRIES):
        i = rng.choice(len(P), 3, replace=False)
        n = np.cross(P[i[1]] - P[i[0]], P[i[2]] - P[i[0]])
        if np.linalg.norm(n) < 1e-6:
            continue
        n /= np.linalg.norm(n)
        inl = (np.abs((P - P[i[0]]) @ n) < TABLE_MM) & (np.abs(Nm @ n) > cos)
        if inl.sum() > best.sum():
            best, normal = inl, n
    if best.sum() < TABLE_MIN:
        return np.zeros(len(M), bool), None
    return best, normal


def kabsch(A, B):
    """R, t with B ~ A @ R.T + t, least squares, never a mirror."""
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def grow(A, RA, freeA, B, RB, freeB, pairs):
    """The group the pose of `pairs` [(a, b)] leads to: every free marker of A that lands within
    TOL_MM of a free marker of B with the same radius, one to one, nearest first, the pose fitted
    again on them until they stop changing. (pairs, R, t, rms), or None below 3 markers."""
    pairs = sorted(pairs)
    for _ in range(10):
        R, t = kabsch(A[[a for a, _ in pairs]], B[[b for _, b in pairs]])
        D = np.linalg.norm((A @ R.T + t)[:, None] - B[None], axis=2)
        D[~freeA] = np.inf
        D[:, ~freeB] = np.inf
        D[np.abs(RA[:, None] - RB[None]) > SAME_RADIUS_MM] = np.inf
        new, ua, ub = [], set(), set()
        for a, b in zip(*np.unravel_index(np.argsort(D, axis=None), D.shape)):
            if D[a, b] >= TOL_MM:
                break
            if a not in ua and b not in ub:
                ua.add(a)
                ub.add(b)
                new.append((int(a), int(b)))
        if len(new) < 3:
            return None
        if sorted(new) == pairs:
            break
        pairs = sorted(new)
    R, t = kabsch(A[[a for a, _ in pairs]], B[[b for _, b in pairs]])
    d = A[[a for a, _ in pairs]] @ R.T + t - B[[b for _, b in pairs]]
    return pairs, R, t, float(np.sqrt(np.mean(np.sum(d * d, 1))))


def triangles(P, idx):
    """Triangles of each marker of `idx` with two of its NEIGHBOURS nearest among `idx`."""
    if len(idx) < 3:
        return np.zeros((0, 3), int)
    _, nn = cKDTree(P[idx]).query(P[idx], k=min(NEIGHBOURS + 1, len(idx)))
    return np.array(sorted({tuple(sorted((idx[i], idx[j], idx[l])))
                            for i in range(len(idx)) for j, l in itertools.combinations(nn[i][1:], 2)}))


def sides(P, t):
    """Side lengths of triangle t, each opposite the corner of the same position."""
    return np.array([np.linalg.norm(P[t[1]] - P[t[2]]), np.linalg.norm(P[t[0]] - P[t[2]]),
                     np.linalg.norm(P[t[0]] - P[t[1]])])


def groups(A, RA, freeA, B, RB, freeB):
    """Rigid groups of corresponding markers among the free ones of A and B: the largest group (the
    lower rms among equals) found from congruent triangles, then again without its markers.
    [(pairs, R, t, rms)]."""
    freeA, freeB, out = freeA.copy(), freeB.copy(), []
    while True:
        TB = triangles(B, np.flatnonzero(freeB))
        if not len(TB):
            break
        tree = cKDTree(np.sort([sides(B, t) for t in TB], 1))
        best = None
        for ta in triangles(A, np.flatnonzero(freeA)):
            sa = sides(A, ta)
            if sa.min() < MIN_SIDE_MM:
                continue
            for m in tree.query_ball_point(np.sort(sa), TOL_MM * np.sqrt(3)):
                for perm in itertools.permutations(range(3)):
                    tb = TB[m][list(perm)]
                    if np.abs(sa - sides(B, tb)).max() > TOL_MM or np.abs(RA[ta] - RB[tb]).max() > SAME_RADIUS_MM:
                        continue
                    g = grow(A, RA, freeA, B, RB, freeB, list(zip(ta, tb)))
                    if g and (best is None or (len(g[0]), -g[3]) > (len(best[0]), -best[3])):
                        best = g
        if best is None:
            break
        out.append(best)
        freeA[[a for a, _ in best[0]]] = False
        freeB[[b for _, b in best[0]]] = False
    return out


def fit(s, ref, R, t):
    """Share of FIT_POINTS of the session's sample that the pose puts within FIT_MM of the reference
    cloud with normals agreeing."""
    X, XN = s.S[:FIT_POINTS] @ R.T + t, s.SN[:FIT_POINTS] @ R.T
    d, j = ref.tree.query(X, distance_upper_bound=FIT_MM, workers=-1)
    ok = np.isfinite(d)
    ok[ok] = np.sum(XN[ok] * ref.N[j[ok]], 1) > FIT_COS
    return float(ok.mean())


def pairs_text(pairs):
    return " ".join(f"{a}-{b}" for a, b in pairs)


def picture(path, s, colour, title):
    """The session's sample from VIEWS (table horizontal when there is one), each marker that is not
    far circled in `colour[id]` with its id where it is not hidden by the cloud and faces the view."""
    from PIL import Image
    F = np.eye(3)
    if s.normal is not None:
        x = np.cross(s.normal, [1.0, 0, 0] if abs(s.normal[0]) < 0.9 else [0, 1.0, 0])
        F = pcv.frame_from_axes(x, s.normal, s.origin)[:3, :3]
    ids = np.flatnonzero(~s.far)
    C, CN = s.S @ F.T, s.SN @ F.T
    MC, MN = s.M[ids, :3] @ F.T, s.M[ids, 3:6] @ F.T
    base, panels = os.path.splitext(path)[0], []
    for k, view in enumerate(VIEWS):
        raw, ann = f"{base}_v{k}.png", f"{base}_a{k}.png"
        proj = pcv.render(raw, np.vstack([C, MC]), np.vstack([CN, MN]), view=view, px=1000,
                          colours=np.vstack([np.full((len(C), 3), 225.0),
                                             np.array([colour[i] for i in ids], float).reshape(-1, 3)]))
        im = Image.open(raw)
        W, H = im.size
        wide = Image.new("RGB", (W + 60, H), "white")  # room for the labels of the rightmost markers
        wide.paste(im, (0, 0))
        wide.save(raw)
        f = pcv.view_basis(*view)[2]
        # the cloud's depth towards the viewer per pixel; a marker behind it by 2 mm is hidden
        q = np.clip(np.round(proj(C)).astype(int), 0, [W - 1, H - 1])
        depth = np.full(W * H, -np.inf)
        np.maximum.at(depth, q[:, 1] * W + q[:, 0], C @ f)
        depth = depth.reshape(H, W)
        marks = []
        for i, p, n, (u, v) in zip(ids, MC, MN, proj(MC)):
            u0, v0 = int(round(u)), int(round(v))
            win = depth[max(v0 - 3, 0):v0 + 4, max(u0 - 3, 0):u0 + 4]
            if n @ f > 0 and not (win.size and win.max() > p @ f + 2.0):
                marks.append((u, v, str(i), colour[i]))
        pcv.annotate(ann, raw, marks=marks, note=f"from azimuth {view[0]}, elevation {view[1]}")
        panels.append(Image.open(ann).convert("RGB"))
        os.remove(raw)
        os.remove(ann)
    sheet = Image.new("RGB", (sum(p.width for p in panels) + 10 * (len(panels) - 1), max(p.height for p in panels)), "white")
    u = 0
    for p in panels:
        sheet.paste(p, (u, 0))
        u += p.width + 10
    pcv._titled(sheet, title).save(path)


def align(out, plys, ref, picks):
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(0)
    ses = [load(p, rng, k == ref) for k, p in enumerate(plys)]
    R0 = ses[ref]
    R0.tree = cKDTree(R0.P)
    lines, refused = [], []
    for i, s in enumerate(ses):
        s.taken, s.other = set(), set()  # (session marker, reference marker) of the group taken, of the others
        lines.append(f"s{i} {s.ply}: {len(s.M)} markers, {s.table.sum()} on the table plane, "
                     f"{s.far.sum()} farther than {FAR_MM:.0f} mm from the cloud, {s.kept.sum()} left")
        T, why = None, None
        if i == ref:
            lines.append("  the reference")
            T = np.eye(4)
        elif i in picks:
            a, x = picks[i]
            everyA, everyB = np.ones(len(s.M), bool), np.ones(len(R0.M), bool)
            g = grow(s.M[:, :3], s.M[:, 6], everyA, R0.M[:, :3], R0.M[:, 6], everyB, list(zip(a, x)))
            pick = f"s{i} {','.join(map(str, a))} = s{ref} {','.join(map(str, x))}"
            if g is None:
                Rp, tp = kabsch(s.M[a, :3], R0.M[x, :3])
                d = s.M[a, :3] @ Rp.T + tp - R0.M[x, :3]
                why = (f"the pick {pick} keeps fewer than 3 markers within {TOL_MM} mm of a reference marker of the "
                       f"same radius (rms of the pick itself {np.sqrt(np.mean(np.sum(d * d, 1))):.3f} mm)")
            else:
                lines.append(f"  picked {pick}: group of {len(g[0])} markers, rms {g[3]:.3f} mm; "
                             f"pairs s{i}-s{ref}: {pairs_text(g[0])}")
                T, s.taken = np.eye(4), set(g[0])
                T[:3, :3], T[:3, 3] = g[1], g[2]
        else:
            gs = groups(s.M[:, :3], s.M[:, 6], s.kept, R0.M[:, :3], R0.M[:, 6], R0.kept)
            fits = [fit(s, R0, g[1], g[2]) for g in gs]
            order = np.argsort(fits)[::-1]
            for n, k in enumerate(order):
                lines.append(f"  group {n + 1}: {len(gs[k][0])} markers, rms {gs[k][3]:.3f} mm, fit {100 * fits[k]:.1f} %; "
                             f"pairs s{i}-s{ref}: {pairs_text(gs[k][0])}")
                s.other |= set(gs[k][0])
            if not gs:
                why = (f"no group of 3 or more markers matches s{ref}'s (triangles congruent within {TOL_MM} mm, "
                       f"equal radii)")
            elif fits[order[0]] < MIN_FIT:
                why = (f"the best group fits {100 * fits[order[0]]:.1f} %, under {100 * MIN_FIT:.0f} %: its markers are "
                       f"on an anchor or the table that stayed while the part moved, or on the part with the two "
                       f"sessions overlapping little; the orange markers in the pictures tell which")
            elif len(gs) > 1 and fits[order[0]] < BETTER * fits[order[1]]:
                why = (f"group 1 fits {100 * fits[order[0]]:.1f} %, group 2 {100 * fits[order[1]]:.1f} %: "
                       f"not {BETTER} times better")
            else:
                g = gs[order[0]]
                lines.append(f"  taken: group 1")
                T, s.taken = np.eye(4), set(g[0])
                s.other -= s.taken
                T[:3, :3], T[:3, 3] = g[1], g[2]
        if T is None:
            lines.append(f"  REFUSED: {why}")
            refused.append(i)
        else:
            with open(os.path.join(out, f"T{i}.txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(" ".join(f"{x:.9f}" for x in row) for row in T) + "\n")
            if i != ref:
                lines.append(f"  -> {os.path.join(out, f'T{i}.txt')}")
    for i, s in enumerate(ses):
        if i == ref:
            mine = lambda kind: {b for o in ses for _, b in getattr(o, kind)}
        else:
            mine = lambda kind: {a for a, _ in getattr(s, kind)}
        taken, other = mine("taken"), mine("other") - mine("taken")
        colour = [GREY if s.table[k] else GREEN if k in taken else ORANGE if k in other else RED for k in range(len(s.M))]
        far = ", ".join(map(str, np.flatnonzero(s.far))) or "none"
        picture(os.path.join(out, f"markers_s{i}.png"), s, colour,
                f"s{i} {os.path.basename(s.ply)}{' (the reference)' if i == ref else ''}: {len(s.M)} markers, ids = "
                f"lines of {os.path.basename(os.path.splitext(s.ply)[0])}_markers.txt from 0. Grey: the table's "
                f"({s.table.sum()}); green: the group taken ({sum(c == GREEN for c in colour)}); orange: other groups "
                f"({sum(c == ORANGE for c in colour)}); red: the rest ({sum(c == RED for c in colour)}). "
                f"{'Table horizontal. ' if s.normal is not None else ''}A marker hidden by the cloud or facing away is "
                f"not drawn in that view. Not drawn, farther than {FAR_MM:.0f} mm from the cloud: {far}")
    lines.append(f"pictures: {os.path.join(out, 'markers_s<i>.png')}")
    for i in refused:
        lines.append(f"s{i} REFUSED: open markers_s{i}.png and markers_s{ref}.png, find three markers seen in both "
                     f"(the same stickers on the part), and run again with --pick {i}:a,b,c=x,y,z (s{i}'s ids = s{ref}'s ids); "
                     f"orange markers on the part are such a group; with markers only on anchors or the table, "
                     f"markers cannot register the part: register the clouds")
    with open(os.path.join(out, "report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    if refused:
        sys.exit(2)


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) < 4 or a[0] != "align":
        print(__doc__)
        sys.exit(1)
    plys, ref, picks, k = [], 0, {}, 2
    while k < len(a):
        if a[k] == "--ref":
            ref, k = int(a[k + 1]), k + 2
        elif a[k] == "--pick":  # i:a,b,c=x,y,z
            i, _, rest = a[k + 1].partition(":")
            mine, _, theirs = rest.partition("=")
            picks[int(i)] = ([int(v) for v in mine.split(",")], [int(v) for v in theirs.split(",")])
            if len(picks[int(i)][0]) != len(picks[int(i)][1]) or len(picks[int(i)][0]) < 3:
                sys.exit(f"--pick {a[k + 1]}: give three markers of session {i} = three of the reference")
            k += 2
        else:
            plys.append(a[k])
            k += 1
    align(a[1], plys, ref, picks)
