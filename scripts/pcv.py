"""pcv — Python side of the pointcloud skill: read pcl's PLY, look at it, cut sections.

    import sys; sys.path.insert(0, r"<skill>/scripts"); import pcv
    P, N, T = pcv.read_ply("merged.ply")          # points, normals (or None), tag (or None)
    pcv.render("view.png", P, N, view=(235, 28), tag=T)      # shaded or coloured by tag
    pcv.section_png("sec.png", P, axis=0, value=10.0, width=0.15, tag=T, box=(y0,y1,z0,z1))
    pcv.annotate("ask.png", "view.png", marks=[(x,y,"A"),...])  # see SKILL.md: asking the owner

Everything is numpy; Pillow for pictures.
"""
import numpy as np

PALETTE = np.array([
    (31, 119, 180), (214, 39, 40), (44, 160, 44), (255, 127, 14), (148, 103, 189),
    (140, 86, 75), (227, 119, 194), (23, 190, 207), (188, 189, 34), (127, 127, 127)], np.uint8)


def read_ply(path):
    raw = open(path, "rb").read()
    end = raw.index(b"end_header\n") + 11
    head = raw[:end].decode("ascii").splitlines()
    n = 0
    props = []
    invert = False
    for l in head:
        t = l.split()
        if t[:2] == ["element", "vertex"]:
            n, invert = int(t[2]), True
        elif t[:1] == ["element"]:
            invert = False
        elif t[:1] == ["property"] and invert and t[1] != "list":
            props.append((t[2], {"float": "<f4", "double": "<f8", "int": "<i4", "uchar": "<u1",
                                 "uint": "<u4", "short": "<i2", "ushort": "<u2"}.get(t[1], "<f4")))
    a = np.frombuffer(raw, np.dtype(props), count=n, offset=end)
    names = a.dtype.names
    P = np.stack([a["x"], a["y"], a["z"]], 1).astype(np.float64)
    N = np.stack([a["nx"], a["ny"], a["nz"]], 1).astype(np.float64) if "nx" in names else None
    T = a["tag"].astype(np.int64) if "tag" in names else None
    return P, N, T


def write_ply(path, P, N=None, T=None):
    cols = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if N is not None:
        cols += [("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4")]
    if T is not None:
        cols += [("tag", "<i4")]
    a = np.empty(len(P), np.dtype(cols))
    a["x"], a["y"], a["z"] = P.T
    if N is not None:
        a["nx"], a["ny"], a["nz"] = N.T
    if T is not None:
        a["tag"] = T
    hdr = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(P)
    hdr += "".join("property %s %s\n" % ("int" if t == "<i4" else "float", n) for n, t in cols)
    hdr += "end_header\n"
    with open(path, "wb") as f:
        f.write(hdr.encode())
        f.write(a.tobytes())


def view_basis(azim, elev):
    a, e = np.radians(azim), np.radians(elev)
    f = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    up = np.array([0.0, 0.0, 1.0]) if abs(f[2]) < 0.95 else np.array([0.0, 1.0, 0.0])
    r = np.cross(up, f); r /= np.linalg.norm(r)
    return r, np.cross(f, r), f


def render(path, P, N=None, view=(235.0, 28.0), px=1000, tag=None, values=None, lo=None, hi=None,
           colours=None, grid=None, title=None):
    """Splat render seen FROM direction `view` (azimuth, elevation in degrees).
    Shading from normals; tint by `tag` (categorical) or `values` (blue..red ramp).
    Returns a projector proj(xyz)->(u,v) pixel coords, so callers can annotate the image."""
    from PIL import Image, ImageDraw
    r, u, f = view_basis(*view)
    A, B, D = P @ r, P @ u, P @ f
    a0, a1, b0, b1 = A.min(), A.max(), B.min(), B.max()
    sc = (px - 60) / max(a1 - a0, b1 - b0)
    W, H = int((a1 - a0) * sc) + 60, int((b1 - b0) * sc) + 60
    xi = np.clip(((A - a0) * sc + 30).astype(int), 0, W - 1)
    yi = np.clip((H - 30 - (B - b0) * sc).astype(int), 0, H - 1)
    flat = yi * W + xi
    o = np.lexsort((-D, flat))                 # nearest to the viewer first
    fs = flat[o]
    first = np.ones(len(fs), bool); first[1:] = fs[1:] != fs[:-1]
    win = o[first]
    sh = np.full(len(win), 0.8)
    if N is not None:
        L = np.array([0.3, 0.5, 0.8]); L /= np.linalg.norm(L)
        Lw = L[0] * r + L[1] * u + L[2] * f
        nn = N[win] * np.sign(N[win] @ f + 1e-9)[:, None]
        sh = 0.35 + 0.65 * np.clip(nn @ Lw, 0, 1)
    if colours is not None:
        base = np.asarray(colours, float)[win]
    elif tag is not None:
        base = PALETTE[np.asarray(tag)[win] % len(PALETTE)].astype(float)
    elif values is not None:
        v = np.asarray(values, float)[win]
        lo = np.nanmin(v) if lo is None else lo
        hi = np.nanmax(v) if hi is None else hi
        base = ramp(np.clip((v - lo) / max(hi - lo, 1e-12), 0, 1))
    else:
        base = np.full((len(win), 3), 225.0)
    img = np.full((W * H, 3), 255, np.uint8)
    img[fs[first]] = np.clip(base * sh[:, None], 0, 255).astype(np.uint8)
    im = Image.fromarray(img.reshape(H, W, 3), "RGB")
    dr = ImageDraw.Draw(im)
    if title:
        dr.text((6, 4), title, fill=(0, 0, 0))
    if values is not None:
        dr.text((6, H - 14), f"{lo:.3f} (blue) .. {hi:.3f} (red)", fill=(0, 0, 0))
    im.save(path)

    def proj(X):
        X = np.atleast_2d(X)
        return np.stack([(X @ r - a0) * sc + 30, H - 30 - (X @ u - b0) * sc], 1)
    return proj


def ramp(t):
    t = np.asarray(t)[:, None]
    c0, c1, c2 = np.array([40, 80, 220.]), np.array([235, 235, 235.]), np.array([215, 40, 40.])
    return np.where(t < 0.5, c0 + (c1 - c0) * (t / 0.5), c1 + (c2 - c1) * ((t - 0.5) / 0.5))


def section_png(path, P, axis, value, width=0.15, tag=None, box=None, pix=0.02, grid=1.0, dot=1, title=None):
    """Points within |P[axis]-value| < width/2, drawn in the other two axes at `pix` mm/pixel,
    millimetre grid. Colour by tag: two scans that disagree show as two coloured lines."""
    from PIL import Image, ImageDraw
    a, b = [k for k in range(3) if k != axis]
    m = np.abs(P[:, axis] - value) < width / 2
    Q = P[m]
    if box is None:
        box = (Q[:, a].min() - 1, Q[:, a].max() + 1, Q[:, b].min() - 1, Q[:, b].max() + 1)
    x0, x1, y0, y1 = box
    k = (Q[:, a] >= x0) & (Q[:, a] <= x1) & (Q[:, b] >= y0) & (Q[:, b] <= y1)
    Q = Q[k]
    W, H = int((x1 - x0) / pix) + 1, int((y1 - y0) / pix) + 1
    im = Image.new("RGB", (W, H + 16), "white")
    dr = ImageDraw.Draw(im)
    g = np.ceil(x0 / grid) * grid
    while g <= x1:
        X = int((g - x0) / pix); dr.line([(X, 0), (X, H)], fill=(225, 225, 225)); g += grid
    g = np.ceil(y0 / grid) * grid
    while g <= y1:
        Y = int(H - (g - y0) / pix); dr.line([(0, Y), (W, Y)], fill=(225, 225, 225)); g += grid
    X = ((Q[:, a] - x0) / pix).astype(int)
    Y = (H - (Q[:, b] - y0) / pix).astype(int)
    cols = PALETTE[np.asarray(tag)[m][k] % len(PALETTE)] if tag is not None else np.zeros((len(Q), 3), np.uint8)
    arr = np.asarray(im)
    arr = arr.copy()
    for dx in range(-dot + 1, dot):
        for dy in range(-dot + 1, dot):
            xx, yy = np.clip(X + dx, 0, W - 1), np.clip(Y + dy, 0, H - 1)
            arr[yy, xx] = cols
    im = Image.fromarray(arr)
    dr = ImageDraw.Draw(im)
    ax = "xyz"
    dr.text((4, H + 2), (title or "") + f"  {ax[axis]}={value:.2f}±{width/2:.2f}  horiz {ax[a]} [{x0:.1f},{x1:.1f}]"
            f"  vert {ax[b]} [{y0:.1f},{y1:.1f}]  grid {grid} mm", fill=(0, 0, 0))
    im.save(path)
    return len(Q)


def _font(size):
    """A TrueType font with Cyrillic; PIL's default bitmap font draws Cyrillic as boxes."""
    from PIL import ImageFont
    for f in ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def annotate(out, image, marks=(), arrows=(), boxes=(), note=None, scale=1.0):
    """Mark places on a picture for the owner: marks [(u, v, "A")], or [(u, v, "A", (r, g, b))] in
    that colour, arrows [((u0,v0),(u1,v1),"A")] for a dimension to measure (draws a double-headed
    line), boxes [(u0,v0,u1,v1,"B")].
    Coordinates are pixels of `image` (render() returns a projector from mm to pixels)."""
    from PIL import Image, ImageDraw
    F, Fs = _font(22), _font(18)
    im = Image.open(image).convert("RGB")
    if scale != 1.0:
        im = im.resize((int(im.width * scale), int(im.height * scale)))
    dr = ImageDraw.Draw(im)
    red = (220, 20, 60)

    def lab(u, v, t, col=red):
        w = dr.textlength(t, font=F)
        dr.rectangle([u - 3, v - 3, u + w + 5, v + 26], fill=(255, 255, 200), outline=col, width=2)
        dr.text((u + 1, v), t, fill=col, font=F)
    for u, v, t, *col in marks:
        u, v, col = u * scale, v * scale, tuple(col[0]) if col else red
        dr.ellipse([u - 7, v - 7, u + 7, v + 7], outline=col, width=3)
        lab(u + 10, v - 10, t, col)
    for (p0, p1, t) in arrows:
        (u0, v0), (u1, v1) = [(x * scale, y * scale) for x, y in (p0, p1)]
        dr.line([(u0, v0), (u1, v1)], fill=red, width=3)
        d = np.array([u1 - u0, v1 - v0], float); d /= max(np.linalg.norm(d), 1e-9)
        nrm = np.array([-d[1], d[0]])
        for (uu, vv), s in (((u0, v0), 1), ((u1, v1), -1)):
            tip = np.array([uu, vv])
            for side in (1, -1):
                q = tip + s * 12 * d + side * 6 * nrm
                dr.line([tuple(tip), tuple(q)], fill=red, width=3)
        lab((u0 + u1) / 2 + 6, (v0 + v1) / 2 + 6, t)
    for (u0, v0, u1, v1, t) in boxes:
        dr.rectangle([u0 * scale, v0 * scale, u1 * scale, v1 * scale], outline=red, width=3)
        lab(u0 * scale, v0 * scale - 18, t)
    if note:
        pad = Image.new("RGB", (im.width, im.height + 30), "white")
        pad.paste(im, (0, 30)); im = pad
        ImageDraw.Draw(im).text((8, 5), note, fill=(0, 0, 0), font=Fs)
    im.save(out)


# ------------------------------------------------------------------ frames

def plane_families(planes, tol_deg=8.0):
    """Group `pcl planes --json` records by normal direction (sign-agnostic), area-weighted.
    Returns [{'n': unit normal, 'area': total, 'ids': [...], 'pos': {id: n.centroid}, 'facing': {id: ±1}}]
    sorted by area. Three families ~90° apart = a box-like part with a natural frame."""
    import json
    if isinstance(planes, str):
        planes = json.load(open(planes))
    N = np.array([p["n"] for p in planes]); A = np.array([p["area"] for p in planes])
    C = np.array([p["centroid"] for p in planes])
    fams = []
    for i in np.argsort(-A):
        for f in fams:
            if abs(N[i] @ f["n0"]) > np.cos(np.radians(tol_deg)):
                f["ids"].append(int(i)); break
        else:
            fams.append({"n0": N[i], "ids": [int(i)]})
    for f in fams:
        M = sum(A[i] * np.outer(N[i], N[i]) for i in f["ids"])
        n = np.linalg.eigh(M)[1][:, -1]
        f["n"] = n * np.sign(n @ f["n0"])
        f["area"] = float(A[f["ids"]].sum())
        f["pos"] = {i: float(C[i] @ f["n"]) for i in f["ids"]}
        f["facing"] = {i: int(np.sign(N[i] @ f["n"])) for i in f["ids"]}
    fams.sort(key=lambda f: -f["area"])
    return fams


def frame_from_axes(x_dir, z_dir, origin):
    """4x4 world->part transform. x_dir and z_dir are re-orthogonalised (z kept, x projected),
    y = z × x so the frame is right-handed (det +1 — never a mirror). `origin` is the world point
    that becomes (0,0,0); take it from fitted planes, never from a bounding box."""
    z = np.asarray(z_dir, float); z /= np.linalg.norm(z)
    x = np.asarray(x_dir, float); x = x - (x @ z) * z; x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    assert np.linalg.det(R) > 0.999
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = -R @ np.asarray(origin, float)
    return T


def plane_point(n, d):
    n = np.asarray(n, float); return n * d / (n @ n)


def origin_from_planes(planes3):
    """Intersection point of three planes [(n, d), ...] with n·x = d."""
    A = np.array([p[0] for p in planes3], float); b = np.array([p[1] for p in planes3], float)
    return np.linalg.solve(A, b)


# ------------------------------------------------------- requests to the owner

def _proj_section(axis, box, pix, H):
    a, b = [k for k in range(3) if k != axis]
    x0, x1, y0, y1 = box
    return lambda X: ((X[a] - x0) / pix, H - (X[b] - y0) / pix)


def _arrow(dr, p0, p1, t, F, red=(220, 20, 60), w=3):
    p0, p1 = np.array(p0, float), np.array(p1, float)
    dr.line([tuple(p0), tuple(p1)], fill=red, width=w)
    d = p1 - p0; d /= max(np.linalg.norm(d), 1e-9); n = np.array([-d[1], d[0]])
    for tip, s in ((p0, 1), (p1, -1)):
        for side in (1, -1):
            dr.line([tuple(tip), tuple(tip + s * 11 * d + side * 6 * n)], fill=red, width=w)
    if t:
        m = (p0 + p1) / 2 + n * 14
        tw = dr.textlength(t, font=F)
        dr.rectangle([m[0] - 3, m[1] - 3, m[0] + tw + 5, m[1] + 26], fill=(255, 255, 200), outline=red, width=2)
        dr.text((m[0] + 1, m[1]), t, fill=red, font=F)


def _titled(im, text, size=20):
    """Put `text` above the image, wrapped to its width."""
    from PIL import Image, ImageDraw
    F = _font(size)
    d = ImageDraw.Draw(im)
    lines, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if d.textlength(t, font=F) > im.width - 16 and cur:
            lines.append(cur); cur = w
        else:
            cur = t
    lines.append(cur)
    h = (size + 6) * len(lines) + 8
    out = Image.new("RGB", (im.width, im.height + h), "white")
    out.paste(im, (0, h))
    d = ImageDraw.Draw(out)
    for k, l in enumerate(lines):
        d.text((8, 4 + k * (size + 6)), l, fill=(0, 0, 0), font=F)
    return out


def measure_sheet(out, P, N, axis, value, box, items, views=((235, 30), (300, 15)), width=0.3,
                  pix=0.03, tag=None, sub=3, title=""):
    """One picture per caliper request: the section with the two points of each item, and the
    whole part from two angles with the section plane and the same items drawn in 3D.
    items: [(label, (x,y,z) first point, (x,y,z) second point), ...] in part-frame mm.
    A label alone (second point None) is a spot, not a distance."""
    from PIL import Image, ImageDraw
    F = _font(22)
    section_png("_sec.png", P, axis, value, width=width, tag=tag, box=box, pix=pix, dot=2)
    sec = Image.open("_sec.png").convert("RGB")
    H = sec.height - 16
    ps = _proj_section(axis, box, pix, H)
    dr = ImageDraw.Draw(sec)
    for lab, a, b in items:
        if b is None:
            u, v = ps(np.array(a)); dr.ellipse([u - 9, v - 9, u + 9, v + 9], outline=(220, 20, 60), width=3)
            dr.text((u + 12, v - 12), lab, fill=(220, 20, 60), font=F)
        else:
            _arrow(dr, ps(np.array(a)), ps(np.array(b)), lab, F)
    panels = [sec]
    # the section plane as a rectangle in 3D
    a_, b_ = [k for k in range(3) if k != axis]
    x0, x1, y0, y1 = box
    corners = []
    for u, v in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
        c = np.zeros(3); c[axis] = value; c[a_] = u; c[b_] = v; corners.append(c)
    big = np.zeros((4, 3))                     # the plane across the whole part, faint
    lo, hi = P.min(0), P.max(0)
    for k, (u, v) in enumerate(((lo[a_], lo[b_]), (hi[a_], lo[b_]), (hi[a_], hi[b_]), (lo[a_], hi[b_]))):
        big[k, axis] = value; big[k, a_] = u; big[k, b_] = v
    for vw in views:
        proj = render("_v.png", P[::sub], None if N is None else N[::sub], view=vw, px=700)
        im = Image.open("_v.png").convert("RGB")
        d2 = ImageDraw.Draw(im, "RGBA")
        d2.polygon([tuple(q) for q in proj(big)], fill=(30, 120, 220, 40), outline=(30, 120, 220, 160))
        d2.polygon([tuple(q) for q in proj(np.array(corners))], outline=(30, 120, 220, 255), width=3)
        dots = np.array([proj(np.array(a) if b is None else (np.array(a) + np.array(b)) / 2)[0] for _, a, b in items])
        col_u, col_v = dots[:, 0].max() + 50, dots[:, 1].min() - 50 - 18 * len(items)
        for lab, a, b in items:
            pt = np.array(a) if b is None else (np.array(a) + np.array(b)) / 2
            u, v = proj(pt)[0]
            d2.ellipse([u - 6, v - 6, u + 6, v + 6], fill=(220, 20, 60))
            k = items.index((lab, a, b))
            # labels in one column right of all the dots, one row each: never overlap
            lu, lv = col_u, col_v + 36 * k
            d2.line([(u, v), (lu, lv + 13)], fill=(220, 20, 60), width=2)
            tw = d2.textlength(lab, font=F)
            d2.rectangle([lu, lv, lu + tw + 8, lv + 28], fill=(255, 255, 200), outline=(220, 20, 60), width=2)
            d2.text((lu + 4, lv + 1), lab, fill=(220, 20, 60), font=F)
        panels.append(im)
    W = sum(p.width for p in panels) + 10 * (len(panels) - 1)
    S = Image.new("RGB", (W, max(p.height for p in panels)), "white")
    u = 0
    for p in panels:
        S.paste(p, (u, 0)); u += p.width + 10
    _titled(S, title or "Разрез (слева) и где он на детали (синяя плоскость)").save(out)


def photo_sheet(out, P, N, view, region, label="", sub=2, title=""):
    """Ask for a photo: the part rendered from the camera direction you want, the region to
    photograph framed. region = (xmin, xmax, ymin, ymax, zmin, zmax) in part-frame mm."""
    from PIL import Image, ImageDraw
    proj = render("_p.png", P[::sub], None if N is None else N[::sub], view=view, px=800)
    im = Image.open("_p.png").convert("RGB")
    dr = ImageDraw.Draw(im)
    x0, x1, y0, y1, z0, z1 = region
    C = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], float)
    q = proj(C)
    u0, v0 = q.min(0) - 8; u1, v1 = q.max(0) + 8
    dr.rectangle([u0, v0, u1, v1], outline=(220, 20, 60), width=4)
    F = _font(22)
    if label:
        tw = dr.textlength(label, font=F)
        dr.rectangle([u0, v0 - 30, u0 + tw + 8, v0 - 2], fill=(255, 255, 200), outline=(220, 20, 60), width=2)
        dr.text((u0 + 4, v0 - 29), label, fill=(220, 20, 60), font=F)
    (_titled(im, title) if title else im).save(out)
