"""Fuse Creality Scan sessions with the app's own library, without its window (macOS).

    import crealityfuse
    crealityfuse.available()                    None when fusion can run here, else the reason
    crealityfuse.fuse(PROJECT, {SID: DST, ...}, planes={SID: ID|"none"})
                                                fuse the sessions SID of PROJECT (folder names
                                                from project.obp), copy each Fused.ply to its
                                                DST; returns {SID: result}; `planes` is the
                                                support plane chosen for a session after a
                                                refusal (clean.detect's plane argument)

fuse() clones the whole project (`cp -c -R`, APFS: no extra space) into a temp folder
($TMPDIR/crealityfuse-*) and runs this file as a script on the clone in two child
processes, one after the other, each importing the clone: the library prints to stdout,
keeps threads and may crash at exit, so it never loads into the caller. The first child
cleans the requested sessions (scipy and numpy needed, see clean.py): it deletes the
turntable / table, the contact strip and what is not attached to the object from each
session's raw cloud through the library, as the app's eraser does; the edit is written to
the clone when the child destroys the session, so fusion runs in the second child after a
fresh import, and only if no session was refused (below). That child reads each session's
raw cloud size right after the import and fuses the sessions one after another; fuse()
compares the size with the cleaning's result, so `clean` says only what the fused cloud
really went through.
Every Fused.ply is copied to its DST, then the clone is removed: also when fuse() raises
or the caller gets SIGTERM or Ctrl-C while it runs (the child is killed first). A SIGKILL
of the caller leaves the clone and the child behind. The owner's project folder is only
read.

Every session gets super detail on and the library's default voxel, at most 0.06 mm, but
never below the scan's minimum with super detail on. The library sets each scan's allowed
voxel range from what is left in the scan (the app's voxel slider shows the same range):
with a whole turntable and background left in, the minimum was 0.09-0.1 mm; after deleting
them in the app, 0.04-0.05 mm for the same sessions, so the voxel is read after the cleaning.
A result holds `path`, `voxel` (the
voxel requested, mm), `wanted_voxel` (the voxel without the scan's minimum),
`default_voxel` (the library's default), `seconds`, and `library_changed_voxel` when the
library asked to change the voxel during fusion and the change was accepted; or `error`
when the session was not fused; and `clean`: {"removed": 0} when there was nothing to
delete, else `removed` plus clean.detect's summary (points, kept, below, strip, pieces,
layer_mm, plane_d_mm) and `png`, the before/after picture, copied next to the Fused.ply as
DST without ".ply" + "_clean.png" (`png_error` instead when that copy failed); or
{"error": ...} when the cleaning failed or its edit did not reach the clone: the session
is then fused as it was, or as the clone holds it when the error says the state is unknown.
When clean.detect refuses a session (it cannot tell which plane the object stands on) and
`planes` has no choice for it, nothing is fused: every session's result is then {"refused":
reason, "png": the candidate planes' picture, copied to DST without ".ply" + "_planes.png"}
for a refused session and {"waiting": True} for the others; the caller picks a plane from
the picture and calls again with `planes`.

Library calls, in the order Creality Scan 4.3.5 makes them (liborbbec_scan under
/Applications/CrealityScan.app/Contents/PlugIns):
    obscan_context_create -> obscan_static_set_use_delta_update(true)
    -> obscan_context_add_data_msg_listener -> obscan_context_add_process_msg_listener
    -> obscan_context_import_session(project.obp), session handle in the status callback
    -> per session: obscan_session_get_scan_handle_with_index,
       obscan_scan_config_super_detail(true), obscan_scan_get_default_opt_to_mesh_config,
       obscan_scan_optimization_to_mesh (the library writes <session>/result/Fused.ply)
    -> obscan_session_destroy -> obscan_context_destroy
Cleaning, per session: obscan_scan_get_raw_cloud (a float4 per point, metres), the points to
delete found by clean.detect, obscan_scan_edit_scan_data_results_with_index (indices into the
raw cloud, which is model.ply's order on a fresh import; the callback comes from another thread).
Here obscan_scan_get_infomation, which gives the scan's voxel range, is called after
obscan_scan_config_super_detail; where the app calls it was not traced.
The import needs the project as the app left it (an already fused session without its
Fused.ply is dropped from the import), which the clone provides.
"""
import contextlib
import ctypes
import functools
import glob
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from ctypes import (CFUNCTYPE, POINTER, Structure, byref, c_bool, c_char_p, c_float, c_int, c_int32, c_uint32,
                    c_uint64, c_void_p)

APP = "/Applications/CrealityScan.app"
APP_FPS_CONFIG = os.path.expanduser("~/Library/CrealityScan/fps.obconfig")
MAX_VOXEL_MM = 0.06
OB_SCAN_SUCCESS = 0
EXPORT_FORMAT_PLY = 2
MSG_NEED_CHANGE_VOXEL_SIZE = 341967108
MSG_FRAME_READY = 325189890
MSG_IMAGES = (0, 325189888, 325189889)  # new RGB, depth, IR image
TIMEOUT_IMPORT_S = 600
TIMEOUT_FUSION_S = 3600
TIMEOUT_EDIT_S = 300


def library():
    """The newest liborbbec_scan.<version>.dylib in the app (a real file, not a symlink), or None."""
    libs = [p for p in glob.glob(os.path.join(APP, "Contents", "PlugIns", "liborbbec_scan.*.dylib"))
            if not os.path.islink(p)]
    ver = lambda p: [int(x) for x in re.findall(r"\d+", os.path.basename(p))]
    return max(libs, key=ver) if libs else None


def available():
    if sys.platform != "darwin":
        return "fusing here needs macOS with Creality Scan installed"
    if not library():
        return f"Creality Scan's scan library was not found under {APP}"
    return None


def _sigterm(signum, frame):
    raise SystemExit(128 + signum)


def fuse(proj, dests, planes=None):
    """Fuse the sessions {session id: dst} of project folder `proj`; see the module docstring."""
    why = available()
    if why:
        return {sid: {"error": why} for sid in dests}
    # SIGTERM raises SystemExit while this runs, so subprocess.run kills the child and the
    # finally below removes the clone; the previous handler is restored on the way out
    prev, tmp = signal.signal(signal.SIGTERM, _sigterm), None
    try:
        tmp = tempfile.mkdtemp(prefix="crealityfuse-")
        clone = os.path.join(tmp, os.path.basename(os.path.normpath(proj)))
        cp = subprocess.run(["cp", "-c", "-R", proj, clone], capture_output=True, text=True)
        if cp.returncode:
            return {sid: {"error": f"cloning the project failed: {cp.stderr.strip()}"} for sid in dests}
        sids = list(dests)
        with open(os.path.join(tmp, "planes.json"), "w", encoding="utf-8") as f:
            json.dump(planes or {}, f)
        cleaned, crc = _child("clean", clone, tmp, sids)
        if any("refused" in c for c in cleaned.values() if isinstance(c, dict)):
            return {sid: _refusal(cleaned.get(sid), dst) for sid, dst in dests.items()}
        fused, frc = _child("fuse", clone, tmp, sids)
        out = {}
        for sid, dst in dests.items():
            r = fused.get(sid) or {"error": fused.get("error") or f"the fusion process exited with code {frc}"}
            c = cleaned.get(sid) or {"error": cleaned.get("error") or f"the cleaning process exited with code {crc}"}
            c = _verified(c, r.pop("raw_points", None), crc)
            png = c.pop("png", None)
            if "fused" in r:
                try:
                    shutil.copyfile(r.pop("fused"), dst)
                    r["path"] = dst
                except OSError as e:
                    r = {"error": f"copying the fused file failed: {e}"}
                if png and "path" in r:
                    try:
                        c["png"] = dst[:-4] + "_clean.png"
                        shutil.copyfile(png, c["png"])
                    except OSError as e:
                        c.pop("png")
                        c["png_error"] = f"copying the picture failed: {e}"
            r["clean"] = c
            out[sid] = r
        return out
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)
        signal.signal(signal.SIGTERM, prev)


def _refusal(c, dst):
    if not c or "refused" not in c:
        return {"waiting": True}
    png = dst[:-4] + "_planes.png"
    shutil.copyfile(c["png"], png)
    return {"refused": c["refused"], "png": png}


def _verified(c, raw_points, crc):
    """The cleaning result `c` checked against the raw cloud size the fusion child found in the
    clone: the deletion is only in the clone's files if the size is the kept count."""
    if "error" in c or not c["removed"] or raw_points is None:
        return c
    if raw_points == c["kept"]:
        return c
    if raw_points == c["points"]:
        return {"error": f"the deletion did not reach the clone (cleaning process exited with {crc})"}
    return {"error": f"the clone has {raw_points} points, expected {c['kept']}: cleaning state unknown"}


def _child(mode, clone, tmp, sids):
    """Run this file as a child on the clone (mode "clean" or "fuse"); its results and exit code."""
    res_path = os.path.join(tmp, f"{mode}.json")
    with open(os.path.join(tmp, f"{mode}.log"), "wb") as log:
        rc = subprocess.run([sys.executable, "-I", os.path.abspath(__file__), mode, clone, res_path] + sids,
                            stdout=log, stderr=subprocess.STDOUT, cwd=tmp).returncode
    res = {}
    if os.path.isfile(res_path):
        with open(res_path, encoding="utf-8") as f:
            res = json.load(f)
    return res, rc


# ---- child process: runs the library on the clone ------------------------------------

class ContextConfig(Structure):
    _fields_ = [("input_algo_dependent_files_dir", c_char_p), ("output_ob_sdk_log_dir", c_char_p),
                ("output_ob_scan_log_dir", c_char_p), ("output_computer_performance_fps_dir", c_char_p)]


class OptConfig(Structure):
    # remove_markers is a 1-byte bool in the library followed by padding; the app marshals it
    # as a 4-byte BOOL, so 0/1 is written into all four bytes and the low byte is read.
    _fields_ = [("compute_speed", c_int32), ("voxel_size", c_float), ("credible_ratio", c_float),
                ("remove_markers", c_int32), ("export_format", c_int32)]


class PointClouds(Structure):
    # obscan_scan_get_raw_cloud: num points, then float4 points (metres, 4th = intensity) and
    # float4 normals, owned by the library
    _fields_ = [("num", c_uint32), ("points", c_void_p), ("normals", c_void_p)]


class Indexs(Structure):
    # point indices; passed by value, in two registers
    _fields_ = [("idxs", c_void_p), ("num", c_int32)]


PROGRESS_CB = CFUNCTYPE(None, c_float)
STATUS_CB = CFUNCTYPE(None, c_int32)
RESULT_STATUS_CB = CFUNCTYPE(None, c_int32, c_void_p)
# OBScanDataMessage / OBScanProcessMessage {int msg_id; void *data} arrive by value:
# on arm64 in x0 (msg_id in the low 32 bits) and x1 (data).
MSG_CB = CFUNCTYPE(None, c_uint64, c_void_p)
EDIT_CB = CFUNCTYPE(None, c_void_p)


class Listener(Structure):
    _fields_ = [("on_message", MSG_CB)]


def _load(path):
    lib = ctypes.CDLL(path)
    sigs = {
        "obscan_context_create": [POINTER(c_void_p), POINTER(ContextConfig)],
        "obscan_context_destroy": [POINTER(c_void_p)],
        "obscan_static_set_use_delta_update": [c_bool],
        "obscan_context_add_data_msg_listener": [c_void_p, c_void_p],
        "obscan_context_remove_data_msg_listener": [c_void_p, c_void_p],
        "obscan_context_add_process_msg_listener": [c_void_p, c_void_p],
        "obscan_context_remove_process_msg_listener": [c_void_p, c_void_p],
        "obscan_frame_release": [c_void_p],
        "obscan_image_release": [c_void_p],
        "obscan_context_import_session": [c_void_p, PROGRESS_CB, c_char_p, RESULT_STATUS_CB, c_bool],
        "obscan_session_destroy": [POINTER(c_void_p)],
        "obscan_session_get_scans_size": [c_void_p, POINTER(c_int)],
        "obscan_session_get_scan_handle_with_index": [c_void_p, c_int, POINTER(c_void_p)],
        "obscan_scan_get_raw_cloud": [c_void_p, POINTER(PointClouds)],
        "obscan_scan_edit_scan_data_results_with_index": [c_void_p, c_int, Indexs, Indexs, EDIT_CB],
        "obscan_scan_get_data_absolute_dir": [c_void_p, POINTER(c_void_p)],
        "obscan_scan_get_infomation": [c_void_p, c_void_p],
        "obscan_scan_get_default_opt_to_mesh_config": [c_void_p, POINTER(OptConfig)],
        "obscan_scan_config_super_detail": [c_void_p, c_bool],
        "obscan_scan_optimization_to_mesh": [c_void_p, PROGRESS_CB, OptConfig, STATUS_CB],
        "obscan_scan_cancel_optimization_to_mesh": [c_void_p],
        "obscan_scan_optimization_to_mesh_confirm_change_voxel_size": [c_void_p, c_bool],
    }
    for name, argtypes in sigs.items():
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = c_int32
    return lib


class LibraryError(Exception):
    pass


def _check(status, what):
    if status != OB_SCAN_SUCCESS:
        raise LibraryError(f"{what} returned {status & 0xffffffff:#x}")


def _voxel_range(lib, scan):
    """opt_voxel_size_range of OBScanInformation (min, max in mm): the two floats just before
    the struct's bools, which start at byte 48 (super_detail_state at byte 51 flips with
    obscan_scan_config_super_detail). The dump gives the field order, not the array sizes."""
    buf = ctypes.create_string_buffer(64)
    _check(lib.obscan_scan_get_infomation(scan, buf), "obscan_scan_get_infomation")
    return c_float.from_buffer_copy(buf.raw[40:44]).value, c_float.from_buffer_copy(buf.raw[44:48]).value


def _log_errors(log_dir, offset):
    """ERROR lines the library logged after byte `offset` of its scan log, without the
    [time][level][thread][src] prefix and colour codes."""
    logs = sorted(glob.glob(os.path.join(log_dir, "scan_log_*.txt")))
    if not logs:
        return []
    with open(logs[-1], "rb") as f:
        f.seek(offset)
        text = f.read().decode("utf-8", "replace")
    return [re.sub(r"\x1b\[[0-9;]*m", "", re.sub(r"^(\[[^\]]*\]){4} ", "", l)).strip()
            for l in text.splitlines() if "[ERROR]" in l]


def _log_size(log_dir):
    logs = sorted(glob.glob(os.path.join(log_dir, "scan_log_*.txt")))
    return os.path.getsize(logs[-1]) if logs else 0


def _write(res_path, res):
    with open(res_path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(res, f)
    os.replace(res_path + ".tmp", res_path)


@contextlib.contextmanager
def _open(proj, work, on_process=None):
    """Import the project `proj` (the clone) into a fresh library context, in `work`; yields
    (lib, scan handles by session folder name, env) and closes the project's databases on the way
    out. env holds proj, work, log_dir (the library's log folder) and keep, a list that keeps
    callbacks and buffers alive. on_process(lib, msg, data) gets the library's process messages."""
    log_dir, fps_dir = os.path.join(work, "logs"), os.path.join(work, "fps")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(fps_dir, exist_ok=True)
    # The library takes a folder for its computer-performance test result (fps.obconfig):
    # a copy of the app's file in the temp folder, so nothing is written next to the app's.
    if os.path.isfile(APP_FPS_CONFIG):
        shutil.copyfile(APP_FPS_CONFIG, os.path.join(fps_dir, "fps.obconfig"))
    lib = _load(library())
    streaming = os.path.join(APP, "Contents", "Resources", "Data", "StreamingAssets")
    cfg = ContextConfig(streaming.encode(), log_dir.encode(), log_dir.encode(), fps_dir.encode())
    ctx = c_void_p()
    _check(lib.obscan_context_create(byref(ctx), byref(cfg)), "obscan_context_create")
    _check(lib.obscan_static_set_use_delta_update(True), "obscan_static_set_use_delta_update")

    def on_data(msg, data):
        # the receiver owns frames and images, as in the app
        mid = msg & 0xffffffff
        if mid == MSG_FRAME_READY and data:
            lib.obscan_frame_release(data)
        elif mid in MSG_IMAGES and data:
            lib.obscan_image_release(data)

    def on_proc(msg, data):
        if on_process:
            on_process(lib, msg, data)

    data_listener, process_listener = Listener(MSG_CB(on_data)), Listener(MSG_CB(on_proc))
    # the library refuses to import without a data listener
    _check(lib.obscan_context_add_data_msg_listener(ctx, ctypes.addressof(data_listener)), "add_data_msg_listener")
    _check(lib.obscan_context_add_process_msg_listener(ctx, ctypes.addressof(process_listener)), "add_process_msg_listener")

    session = c_void_p()
    keep = []  # callbacks handed to the library stay referenced until the caller returns (os._exit follows)
    try:
        done, got = threading.Event(), {}

        def on_import(status, ptr):
            got.update(status=status, session=ptr)
            done.set()

        keep += [PROGRESS_CB(lambda p: None), RESULT_STATUS_CB(on_import)]
        _check(lib.obscan_context_import_session(ctx, keep[-2], os.path.join(proj, "project.obp").encode(), keep[-1], False),
               "obscan_context_import_session")
        if not done.wait(TIMEOUT_IMPORT_S):
            raise LibraryError(f"the project import did not finish in {TIMEOUT_IMPORT_S} s")
        session.value = got["session"]
        _check(got["status"], "project import")

        # scan handles by session folder name
        n, handles = c_int(), {}
        _check(lib.obscan_session_get_scans_size(session, byref(n)), "obscan_session_get_scans_size")
        for k in range(n.value):
            h, p = c_void_p(), c_void_p()
            _check(lib.obscan_session_get_scan_handle_with_index(session, k, byref(h)), "get_scan_handle_with_index")
            _check(lib.obscan_scan_get_data_absolute_dir(h, byref(p)), "obscan_scan_get_data_absolute_dir")
            handles[os.path.basename(os.path.normpath(ctypes.string_at(p.value).decode()))] = h
        yield lib, handles, SimpleNamespace(proj=proj, work=work, log_dir=log_dir, keep=keep)
    finally:
        # close the project's databases before the process ends
        lib.obscan_context_remove_process_msg_listener(ctx, ctypes.addressof(process_listener))
        lib.obscan_context_remove_data_msg_listener(ctx, ctypes.addressof(data_listener))
        if session.value:
            lib.obscan_session_destroy(byref(session))
        lib.obscan_context_destroy(byref(ctx))


def _raw_points(lib, scan):
    pc = PointClouds()
    _check(lib.obscan_scan_get_raw_cloud(scan, byref(pc)), "obscan_scan_get_raw_cloud")
    return pc


def _clean_session(lib, scan, sid, env, planes):
    """Delete the support and what is not on it from the session's raw cloud (clean.detect); the
    edit reaches the session's files when the session is destroyed. Returns the summary and the
    picture's path, or {"removed": 0} when there is nothing to delete, or {"refused": reason,
    "png": the candidate planes' picture} when clean.detect cannot choose the plane."""
    import numpy as np
    import clean
    pc = _raw_points(lib, scan)
    pts = np.ctypeslib.as_array((c_float * (4 * pc.num)).from_address(pc.points)).reshape(-1, 4)
    nrm = np.ctypeslib.as_array((c_float * (4 * pc.num)).from_address(pc.normals)).reshape(-1, 4)
    P, N = pts[:, :3] * 1000.0, nrm[:, :3].astype(np.float64)  # the library works in metres
    res = clean.detect(P, N, plane=planes.get(sid))
    if res is not None and "refused" in res:
        png = os.path.join(env.work, f"{sid}_planes.png")
        clean.render_candidates(P, N, res, png)
        return {"refused": res["refused"], "png": png}
    if res is None or not len(res["delete"]):
        return {"removed": 0}
    idx = res["delete"].astype(np.uint32)
    env.keep.append(idx)  # the library may read the indices after a timeout
    png = os.path.join(env.work, f"{sid}_clean.png")
    clean.render_sheet(png, P, N, res)
    done = threading.Event()
    env.keep.append(EDIT_CB(lambda msg: done.set()))  # called from another thread when the edit is applied
    _check(lib.obscan_scan_edit_scan_data_results_with_index(scan, 1, Indexs(idx.ctypes.data, len(idx)),
                                                             Indexs(None, 0), env.keep[-1]),
           "obscan_scan_edit_scan_data_results_with_index")
    if not done.wait(TIMEOUT_EDIT_S):
        raise LibraryError(f"the library did not confirm the deletion in {TIMEOUT_EDIT_S} s")
    left = _raw_points(lib, scan)
    if left.num != len(P) - len(idx):
        raise LibraryError(f"the raw cloud has {left.num} points after deleting {len(idx)} of {len(P)}")
    return {"removed": len(idx), "png": png, **res["summary"]}


def _on_voxel_change(current, lib, msg, data):
    # the app asks the user here; this accepts the library's proposal and notes it
    if msg & 0xffffffff == MSG_NEED_CHANGE_VOXEL_SIZE and "scan" in current:
        current["changed"] = True
        lib.obscan_scan_optimization_to_mesh_confirm_change_voxel_size(current["scan"], True)


def _fuse_session(lib, scan, sid, env, current):
    """Fuse the session into <session>/result/Fused.ply of the clone. Returns the path, the voxel
    figures and `raw_points`, the raw cloud's size as the clone holds it after the import."""
    raw_points = _raw_points(lib, scan).num
    _check(lib.obscan_scan_config_super_detail(scan, True), "obscan_scan_config_super_detail")
    d = OptConfig()
    _check(lib.obscan_scan_get_default_opt_to_mesh_config(scan, byref(d)), "get_default_opt_to_mesh_config")
    wanted = min(d.voxel_size, MAX_VOXEL_MM)
    lo, _ = _voxel_range(lib, scan)
    # never below the finest voxel the library accepts for this scan
    opt = OptConfig(d.compute_speed, max(wanted, lo), d.credible_ratio, d.remove_markers & 0xff, EXPORT_FORMAT_PLY)
    fused = os.path.join(env.proj, sid, "result", "Fused.ply")
    before = os.path.getmtime(fused) if os.path.exists(fused) else None
    fin, st = threading.Event(), {}

    def on_status(status):
        st["status"] = status
        fin.set()

    env.keep += [PROGRESS_CB(lambda p: None), STATUS_CB(on_status)]
    current.clear()
    current["scan"] = scan
    offset, t = _log_size(env.log_dir), time.time()
    status = lib.obscan_scan_optimization_to_mesh(scan, env.keep[-2], opt, env.keep[-1])
    if status == OB_SCAN_SUCCESS and not fin.wait(TIMEOUT_FUSION_S):
        lib.obscan_scan_cancel_optimization_to_mesh(scan)
        raise LibraryError(f"fusion did not finish in {TIMEOUT_FUSION_S} s, cancelled")
    status = status or st["status"]
    if status != OB_SCAN_SUCCESS:
        errs = _log_errors(env.log_dir, offset)
        raise LibraryError(f"fusion returned {status & 0xffffffff:#x}" + (f": {errs[0]}" if errs else ""))
    if not os.path.exists(fused) or os.path.getmtime(fused) == before:
        raise LibraryError("the library reported success but wrote no Fused.ply")
    res = {"fused": fused, "raw_points": raw_points, "voxel": round(opt.voxel_size, 6),
           "default_voxel": round(d.voxel_size, 6), "wanted_voxel": round(wanted, 6),
           "seconds": round(time.time() - t, 1)}
    if current.get("changed"):
        res["library_changed_voxel"] = True
    return res


def _run(proj, res_path, sids, per_session, on_process=None):
    """Import the clone `proj` and call per_session(lib, scan, sid, env) for each session of
    `sids`, one after another; writes the results to `res_path` after each. Any Exception of a
    session (LibraryError or not, e.g. the detector's) is recorded as that session's error."""
    res = {}
    try:
        with _open(proj, os.path.dirname(res_path), on_process) as (lib, handles, env):
            for sid in sids:
                try:
                    if sid not in handles:
                        raise LibraryError(f"the library did not load session {sid} from the project")
                    res[sid] = per_session(lib, handles[sid], sid, env)
                except Exception as e:
                    res[sid] = {"error": str(e) if isinstance(e, LibraryError) else f"{type(e).__name__}: {e}"}
                _write(res_path, res)
    except LibraryError as e:
        res["error"] = str(e)
        _write(res_path, res)


if __name__ == "__main__":
    # child process of fuse(): clean|fuse PROJECT (the clone) RESULT_JSON SESSION_ID...
    mode, proj, res_path, sids = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # clean.py, as -I drops the script's folder
    os.chdir(os.path.dirname(res_path))  # the library's device layer works in the current folder
    try:
        if mode == "clean":
            with open(os.path.join(os.path.dirname(res_path), "planes.json"), encoding="utf-8") as f:
                _run(proj, res_path, sids, functools.partial(_clean_session, planes=json.load(f)))
        else:
            current = {}  # the scan being fused, for the voxel-change message
            _run(proj, res_path, sids, functools.partial(_fuse_session, current=current),
                 functools.partial(_on_voxel_change, current))
        code = 0
    except Exception as e:  # recorded for the parent next to the sessions already done
        res = {}
        if os.path.isfile(res_path):
            with open(res_path, encoding="utf-8") as f:
                res = json.load(f)
        res["error"] = f"{type(e).__name__}: {e}"
        _write(res_path, res)
        code = 1
    sys.stdout.flush()
    os._exit(code)  # skip the library's static destructors, which may crash at exit
