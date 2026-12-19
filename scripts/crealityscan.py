"""Creality Scan project folders -> per-session point clouds.

    python crealityscan.py list  [ROOT]                 every project, its sessions and result files
    python crealityscan.py export PROJECT OUTDIR [--fused] [--no-sheet] [--plane s<i>=<id|none>]... [--object s<i>=<id>]... [--dry-run]
                                                         copy each session's cloud to OUTDIR as
                                                         <project>_s<i>.ply: Fused.ply if the app has
                                                         fused the session; else, on macOS or Windows with
                                                         Creality Scan installed, the session fused
                                                         here by the app's library (crealityfuse.py,
                                                         0.5-5 min per session); else, or if that
                                                         fails, the raw model.ply and a line asking
                                                         for Fusion in the app; a session the app
                                                         has not fused loses the turntable and
                                                         background first (clean.py), <project>_s<i>_clean.png
                                                         shows what went; <project>_s<i>_detached.png,
                                                         the small pieces of the fused cloud not
                                                         attached to the object; when a --plane or
                                                         --object id is not one the session has, nothing
                                                         is fused; when the detector cannot tell which
                                                         plane the object stands on, nothing is fused,
                                                         <project>_s<i>_planes.png numbers the
                                                         candidates and the index says how to answer with
                                                         --plane s<i>=<id> (or none). The piece kept as
                                                         the object is the one nearest the middle of the
                                                         table; if <project>_s<i>_clean.png kept the wrong
                                                         one, --object s<i>=<id>, the id joined to the
                                                         piece there, takes another. A 4-view picture per
                                                         session and index.txt; --fused also copies
                                                         the app's merged Mesh.ply. --dry-run: only the
                                                         cleaning of the sessions export would clean
                                                         itself, on the same cloud in the same way, in
                                                         seconds: <project>_s<i>_clean.png (or _planes.png
                                                         for a refused session) and index.txt say what
                                                         it would cut and keep; nothing is fused or
                                                         copied, a refusal does not stop the other
                                                         sessions, exit code 2 if a session refused
                                                         or its cleaning failed. With two or more
                                                         sessions, <project>_s<i>_markers.txt: the
                                                         markers each session saw (crealityfuse.markers),
                                                         for markers.py

ROOT: $CREALITYSCAN_PROJECTS, else %LOCALAPPDATA%/Creality/CrealityScan/Projects (Windows),
~/Library/CrealityScan/Projects (macOS), else the first folder found holding
<project>/project.obp under ~. PROJECT is a folder
name under ROOT or a path.

Layout (Creality Scan 4.x, Pika / Otter / Raptor, Orbbec engine):
    <project>/project.obp            YAML: name, data_dir, sessions: [ids in scan order]
    <project>/scanParamConfig.dat    JSON: scanner model, serial, voxel sizes
    <project>/thumbnail.png
    <project>/<session>/result/model.ply   the session's raw point cloud: x y z intensity nx ny nz,
                                           float32, ~0.07-0.14 mm spacing, in that session's own
                                           frame; holds whatever the scanner saw around the part
                                           and was not deleted in the app
    <project>/<session>/result/Fused.ply   written by the app's Fusion, rebuilt from all of the
                                           session's frames: a mesh in the same frame, 0.03-0.06 mm
                                           vertex spacing. Pieces deleted from the fused mesh are gone
                                           from it only; pieces missing from model.ply may come back.
                                           crealityfuse.py runs the same Fusion on a clone of the
                                           project for sessions the app has not fused: it deletes
                                           the turntable and background from the clone's raw cloud
                                           first, then fuses at a voxel no finer than the minimum
                                           the library allows for the cleaned scan; export then
                                           drops the small pieces of that fused cloud not attached
                                           to the object, which fusion brings back
    <project>/<data_dir>/result/Mesh.ply   a mesh of merged sessions, if any
    <project>/<session>/resources.obscan   SQLite: raw frames (bfp_*), poses (tf), markers (bfm),
                                           intrinsics. Its blobs are encrypted (aes256.dll ships
                                           with the app): do not try to decode them.
    <project>/<session>/temp/*.obmc        cache, same
Sessions of one project are NOT in one frame unless the app merged them: register
them (`pcl align --global 1`). The app may still be writing a session (an -wal file
next to resources.obscan): copy, never open the project's files for writing.
"""
import os
import shutil
import struct
import sys
import time

def _find_root():
    """CREALITYSCAN_PROJECTS, else the app's usual places, else a search for project.obp."""
    env = os.environ.get("CREALITYSCAN_PROJECTS")
    home = os.path.expanduser("~")
    cands = [env] if env else []
    cands += [os.path.join(os.environ.get("LOCALAPPDATA", ""), "Creality", "CrealityScan", "Projects"),
              os.path.join(home, "Library", "CrealityScan", "Projects"),
              os.path.join(home, "Documents", "CrealityScan", "Projects")]
    for c in cands:
        if c and os.path.isdir(c):
            return c
    # unknown install: the parent of the folders holding project.obp
    for base in (os.path.join(home, "Library"), home):
        for dp, dns, fns in os.walk(base):
            if dp.count(os.sep) - base.count(os.sep) > 6:
                dns[:] = []
                continue
            dns[:] = [d for d in dns if not d.startswith(".") and d not in ("node_modules", "Caches", "Photos Library.photoslibrary")]
            if "project.obp" in fns:
                return os.path.dirname(dp)
    return cands[0] if cands else "."


ROOT = _find_root()


def sessions(proj):
    ids, data_dir, on = [], None, False
    for line in open(os.path.join(proj, "project.obp"), encoding="utf-8", errors="replace"):
        s = line.strip()
        if s.startswith("data_dir:"):
            data_dir = s.split(":", 1)[1].strip()
        on = s == "sessions:" or (on and s.startswith("-"))
        if on and s.startswith("-"):
            ids.append(s[1:].strip())
    return ids, data_dir


def ply_head(path):
    with open(path, "rb") as f:
        h = f.read(4096)
    h = h[:h.find(b"end_header")].decode("ascii", "replace").split("\n")
    nv = nf = 0
    props = []
    for l in h:
        t = l.split()
        if t[:2] == ["element", "vertex"]:
            nv = int(t[2])
        if t[:2] == ["element", "face"]:
            nf = int(t[2])
        if t[:1] == ["property"] and t[1] != "list" and not nf:
            props.append(t[-1])
    return nv, nf, props


def results(proj):
    ids, data_dir = sessions(proj)
    out = []
    for i, sid in enumerate(ids + ([data_dir] if data_dir else [])):
        rd = os.path.join(proj, sid, "result")
        if not os.path.isdir(rd):
            continue
        for fn in sorted(os.listdir(rd)):
            if fn.lower().endswith(".ply"):
                p = os.path.join(rd, fn)
                out.append((i if sid != data_dir else "merged", sid, fn, p))
    return ids, out


def cmd_list(root):
    for name in sorted(os.listdir(root), key=lambda n: -os.path.getmtime(os.path.join(root, n))):
        proj = os.path.join(root, name)
        if not os.path.isfile(os.path.join(proj, "project.obp")):
            continue
        ids, res = results(proj)
        print(f"{name}  ({len(ids)} sessions, {time.strftime('%Y-%m-%d %H:%M', time.localtime(os.path.getmtime(proj)))})")
        for i, sid, fn, p in res:
            nv, nf, props = ply_head(p)
            kind = "mesh" if nf else "cloud"
            print(f"   s{i}  {fn:10s} {kind:5s} {nv:>9d} pts {nf:>9d} faces  {os.path.getsize(p) / 1e6:7.1f} MB  "
                  f"{time.strftime('%m-%d %H:%M', time.localtime(os.path.getmtime(p)))}  [{' '.join(props)}]")


def cmd_export(proj, outdir, fused=False, sheet=True, planes=None, objects=None, dry_run=False):
    if not os.path.isfile(os.path.join(proj, "project.obp")):
        proj = os.path.join(ROOT, proj)
    tag = os.path.basename(os.path.normpath(proj)).replace(" ", "_").replace("+", "_")
    os.makedirs(outdir, exist_ok=True)
    ids, data_dir = sessions(proj)
    lines = [f"Creality Scan project {proj}", f"sessions in scan order: {ids}"]
    dsts = {i: os.path.join(outdir, f"{tag}_s{i}.ply") for i in range(len(ids))}
    # sessions the app has not fused are fused here, all in one call, when the app's library can run
    unfused = [i for i, sid in enumerate(ids) if not os.path.isfile(os.path.join(proj, sid, "result", "Fused.ply"))]
    planes, objects, done, refused, exported = planes or {}, objects or {}, {}, False, []
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import crealityfuse
    if dry_run:
        return _dry_run(proj, outdir, tag, ids, dsts, unfused, planes, objects, lines)
    if unfused:
        if crealityfuse.available() is None:
            print(f"fusing {', '.join(f's{i}' for i in unfused)} with Creality Scan's library, 0.5-5 min each ...", flush=True)
        done = crealityfuse.fuse(proj, {ids[i]: dsts[i] for i in unfused},
                                 {ids[i]: planes[i] for i in unfused if i in planes},
                                 {ids[i]: objects[i] for i in unfused if i in objects})
        if any("refused" in r or "bad_choice" in r or "waiting" in r for r in done.values()):
            for i in unfused:
                r = done[ids[i]]
                lines.append(_refused_text(i, r["refused"], r["png"]) if "refused" in r
                             else _bad_choice_text(i, r["bad_choice"]) if "bad_choice" in r
                             else f"s{i}: not fused: waiting for the REFUSED and FAILED sessions")
            return _finish(outdir, tag, lines, True)
    for i, sid in enumerate(ids):
        rd, dst, r = os.path.join(proj, sid, "result"), dsts[i], done.get(sid)
        if r is None:  # the app's Fusion output
            shutil.copyfile(os.path.join(rd, "Fused.ply"), dst)
            lines.append(f"s{i} Fused.ply -> {dst}  (session {sid})")
        elif "path" in r:
            c = r["clean"]
            v = f"voxel {r['voxel']:.4f} mm"
            if r["voxel"] > r["wanted_voxel"] + 1e-6:  # the scan's minimum limited it
                look = os.path.basename(c["png"]) if "png" in c else os.path.basename(dst)[:-4] + "_sheet.png" if sheet else None
                v += (f" (the finest Creality Scan allows for this scan after cleaning: the turntable or background "
                      f"may still be in the scan{f' (see {look})' if look else ''}, or the part itself is too large "
                      f"for a finer voxel; if it is the turntable, clean it in the app, press Fusion there and "
                      f"export again for {r['wanted_voxel']:.4g} mm)")
            voxel = f": {v} requested, then changed by the library itself" if r.get("library_changed_voxel") else f" at {v}"
            lines.append(f"s{i} fused here by Creality Scan's library{voxel} (super detail on, library default "
                         f"{r['default_voxel']:.4f} mm, {r['seconds']:.0f} s) -> {dst}  (session {sid})")
            lines.append(f"s{i}: {_clean_text(i, c, 'the raw cloud', ' before fusion')}; {_detached_text(_drop_detached(dst))}")
        else:
            # the raw scan cloud, cleaned like the fused ones, and a request for the app's Fusion
            raw = os.path.isfile(os.path.join(rd, "model.ply"))
            if raw:
                c = _clean_raw(os.path.join(rd, "model.ply"), dst, planes.get(i), objects.get(i))
                if "refused" in c or "bad_choice" in c:
                    lines.append(_refused_text(i, c["refused"], c["png"]) if "refused" in c
                                 else _bad_choice_text(i, c["bad_choice"]))
                    refused = True
                    continue
                lines.append(f"s{i} model.ply -> {dst}  (session {sid})")
                lines.append(f"s{i}: {_clean_text(i, c, 'model.ply', '')}")
            else:
                lines.append(f"s{i}: no Fused.ply or model.ply  (session {sid})")
            lines.append(f"s{i}: NOT FUSED ({r['error']}). Press Fusion on scan {i + 1} of {len(ids)} of {tag} "
                         f"in Creality Scan and export again: model.ply is coarser, ~0.07-0.14 mm point spacing "
                         f"against 0.03-0.06 mm in Fused.ply")
            if not raw:
                continue
        exported.append(i)
        if sheet:
            _sheet(dst)
    if len(ids) > 1 and exported:
        # the markers each session saw, for markers.py when the clouds do not register
        if crealityfuse.available() is None:
            print(f"reading the markers of {', '.join(f's{i}' for i in exported)} with Creality Scan's library ...", flush=True)
        got = crealityfuse.markers(proj, {ids[i]: dsts[i][:-4] + "_markers.txt" for i in exported})
        for i in exported:
            m = got[ids[i]]
            lines.append(f"s{i}: {m['markers']} markers -> {m['path']}  (x y z nx ny nz r, mm, the session's frame; "
                         f"line k from 0 = marker k)" if "markers" in m else f"s{i}: markers not read: {m['error']}")
    mesh = os.path.join(proj, data_dir, "result", "Mesh.ply") if data_dir else ""
    if fused and os.path.isfile(mesh):
        dst = os.path.join(outdir, f"{tag}_smerged_mesh.ply")
        shutil.copyfile(mesh, dst)
        lines.append(f"merged Mesh.ply -> {dst}")
    if os.path.isfile(os.path.join(proj, "thumbnail.png")):
        shutil.copyfile(os.path.join(proj, "thumbnail.png"), os.path.join(outdir, f"{tag}_thumbnail.png"))
    _finish(outdir, tag, lines, refused)


def _dry_run(proj, outdir, tag, ids, dsts, unfused, planes, objects, lines):
    """export --dry-run: the cleaning of the sessions export would clean itself, nothing fused or
    copied. Through the library on the clone when it can run (the cloud export cleans before
    fusion), else on model.ply like the fallback of export. A refused session does not stop the
    others."""
    import crealityfuse
    got = {}
    if unfused and crealityfuse.available() is None:
        print(f"cleaning {', '.join(f's{i}' for i in unfused)} with Creality Scan's library, nothing is fused ...", flush=True)
        got = crealityfuse.preview(proj, {ids[i]: dsts[i] for i in unfused},
                                   {ids[i]: planes[i] for i in unfused if i in planes},
                                   {ids[i]: objects[i] for i in unfused if i in objects})
    refused = False
    for i, sid in enumerate(ids):
        if i not in unfused:
            lines.append(f"s{i}: the app has fused it (Fused.ply): export copies it as is  (session {sid})")
            continue
        raw = os.path.join(proj, sid, "result", "model.ply")
        if sid in got:
            c, cloud, when = got[sid], "the raw cloud", " before fusion"
        elif os.path.isfile(raw):
            c, cloud, when = _clean_raw(raw, dsts[i], planes.get(i), objects.get(i)), "model.ply", ""
            if os.path.isfile(dsts[i]):
                os.remove(dsts[i])
        else:
            lines.append(f"s{i}: no Fused.ply or model.ply  (session {sid})")
            continue
        if "refused" in c:
            lines.append(_refused_text(i, c["refused"], c["png"], again="run the dry run again"))
            refused = True
        elif "bad_choice" in c:
            lines.append(_bad_choice_text(i, c["bad_choice"]))
            refused = True
        elif "error" in c:
            lines.append(f"s{i}: cleaning FAILED: {c['error']}; export does not stop on this, it takes the "
                         f"session uncleaned  (session {sid})")
            refused = True
        else:
            lines.append(f"s{i}: {_clean_text(i, c, cloud, when)}  (session {sid})")
    lines.append("dry run: nothing was fused and no cloud was copied. Look at every picture; after any new "
                 "--plane s<i>=<id> or --object s<i>=<id>, run the dry run again with all of them until every "
                 "picture is right, then run export without --dry-run with exactly the same --plane and --object.")
    _finish(outdir, tag, lines, refused)


def _finish(outdir, tag, lines, refused):
    open(os.path.join(outdir, f"{tag}_index.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    if refused:
        sys.exit(2)


def _bad_choice_text(i, reason):
    return (f"s{i}: cleaning FAILED, nothing was fused: {reason}. Take the id drawn on the session's picture "
            f"of the dry run and run the dry run again")


def _refused_text(i, reason, png, again="export again"):
    return (f"s{i}: cleaning REFUSED, nothing was cut: {reason}. Picture {png}: look at it and {again} with "
            f"--plane s{i}=<id of the turntable or table surface itself, not a face or base of the part; "
            f"with both in view, the turntable> "
            f"or --plane s{i}=none")


def _clean_raw(src, dst, plane=None, obj=None):
    """Copy the raw cloud `src` to `dst` without the turntable and background (clean.py), as the
    cleaning of crealityfuse.fuse reports it: {"removed": ...}, or {"error": ...} with a plain copy, or
    {"refused": reason, "png": the candidate planes' picture} or {"bad_choice": reason} (`plane` or
    `obj` is not an id the cloud has) with no copy made."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import clean
    png = dst[:-4] + "_clean.png"
    try:
        s = clean.clean_file(src, dst, render=png, plane=plane, obj=obj)
    except clean.BadChoice as e:
        return {"bad_choice": str(e)}
    except Exception as e:
        shutil.copyfile(src, dst)
        return {"error": f"{type(e).__name__}: {e}"}
    if s is not None and "refused" in s:
        os.remove(dst)
        planes_png = dst[:-4] + "_planes.png"
        os.replace(png, planes_png)
        return {"refused": s["refused"], "png": planes_png}
    if s is None or s["points"] == s["kept"]:
        return {"removed": 0}
    return {"removed": s["points"] - s["kept"], "png": png, **s}


def _clean_text(i, c, cloud, when):
    """The index line of session `i`'s cleaning; `cloud` names what was cleaned, `when` is appended to it."""
    if "error" in c:
        return f"cleaning FAILED, check the sheet for the turntable and background: {c['error']}"
    if not c["removed"]:
        return "cleaning: nothing to remove"
    pic = f"picture {c['png']}" if "png" in c else f"picture not saved: {c.get('png_error', 'none made')}"
    if c.get("plane") is None:
        return (f"no support plane found: removed {c['removed']} of {cloud}'s {c['points']} points{when}, small "
                f"pieces not attached to the object; a turntable or table, if any, is still in, {pic}")
    return (f"cleaned: removed {c['removed']} of {cloud}'s {c['points']} points{when} "
            f"({c['below']} below the support plane, {c['strip']} within {c['layer_mm']:.2f} mm above the plane "
            f"(the turntable surface and the object's contact), {c['pieces']} not attached to the object), {pic}; "
            f"the piece kept as the object is {c['object']} of {c['object_count']} (ids on the picture): "
            f"--object s{i}=<id> takes another")


def _drop_detached(dst):
    """Fusion brings back fragments the raw cloud did not have: rewrite the fused cloud `dst`
    without its pieces not attached to the object (clean.drop_detached). Its result plus `seconds`
    and `png`, the before/after picture, when something went; {"error": ...} leaves `dst` as fused."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    t, png = time.time(), dst[:-4] + "_detached.png"
    try:
        import clean
        d = clean.drop_detached(dst, render=png)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
    d["seconds"] = time.time() - t
    if d["kept"] < d["points"]:
        d["png"] = png
    return d


def _detached_text(d):
    if "error" in d:
        return f"after fusion: detached pieces NOT removed, the fused cloud is as the library made it: {d['error']}"
    if d["kept"] == d["points"]:
        return f"after fusion: no detached pieces ({d['seconds']:.0f} s)"
    return (f"after fusion: removed {d['points'] - d['kept']} of the fused cloud's {d['points']} points in "
            f"{d['pieces']} pieces not attached to the object ({d['seconds']:.0f} s), picture {d['png']}")


def _sheet(ply):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import pcv
    from PIL import Image
    P, N, _ = pcv.read_ply(ply)
    step = max(1, len(P) // 600000)
    ims = []
    for k, v in enumerate(((235, 28), (55, 28), (0, 90), (0, -90))):
        f = ply[:-4] + f"_v{k}.png"
        pcv.render(f, P[::step], N[::step], view=v, px=600)
        ims.append(Image.open(f))
    sh = Image.new("RGB", (sum(i.width for i in ims), max(i.height for i in ims)), "white")
    x = 0
    for i in ims:
        sh.paste(i, (x, 0))
        x += i.width
    sh.save(ply[:-4] + "_sheet.png")
    for k in range(4):
        os.remove(ply[:-4] + f"_v{k}.png")


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a or a[0] not in ("list", "export"):
        print(__doc__)
        sys.exit(1)
    if a[0] == "list":
        cmd_list(a[1] if len(a) > 1 else ROOT)
    else:
        # the cleaning runs in a child process started as crealityfuse starts it: checked the same way,
        # so a missing module stops export here instead of failing every session's cleaning
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import crealityfuse
        missing = crealityfuse.missing_modules()
        if missing:
            sys.exit(f"export needs numpy, scipy and Pillow in this Python ({sys.executable}, without PYTHONPATH), "
                     f"missing: {', '.join(missing)}. pip install numpy scipy pillow, or run it with "
                     f"uv run --with numpy --with scipy --with pillow python crealityscan.py ...")
        pl, ob = {}, {}
        for k, x in enumerate(a):
            if x == "--plane":  # s<i>=<id|none>
                i, _, v = a[k + 1].partition("=")
                pl[int(i.lstrip("s"))] = v if v == "none" else int(v)
            elif x == "--object":  # s<i>=<id>
                i, _, v = a[k + 1].partition("=")
                ob[int(i.lstrip("s"))] = int(v)
        cmd_export(a[1], a[2], fused="--fused" in a, sheet="--no-sheet" not in a, planes=pl, objects=ob,
                   dry_run="--dry-run" in a)
