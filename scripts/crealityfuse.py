"""Fuse Creality Scan sessions with the app's own library, without its window (macOS).

    import crealityfuse
    crealityfuse.available()                    None when fusion can run here, else the reason
    crealityfuse.fuse(PROJECT, {SID: DST, ...}) fuse the sessions SID of PROJECT (folder names
                                                from project.obp), copy each Fused.ply to its
                                                DST; returns {SID: result}

fuse() clones the whole project (`cp -c -R`, APFS: no extra space) into a temp folder
($TMPDIR/crealityfuse-*), imports the clone once and fuses the requested sessions one
after another in a child process (this file run as a script on the clone): the library
prints to stdout, keeps threads and may crash at exit, so it never loads into the caller.
Every Fused.ply is copied to its DST, then the clone is removed: also when fuse() raises
or the caller gets SIGTERM or Ctrl-C while it runs (the child is killed first). A SIGKILL
of the caller leaves the clone and the child behind. The owner's project folder is only
read.

Every session gets super detail on and the library's default voxel, at most 0.06 mm, but
never below the scan's minimum with super detail on. The library sets each scan's allowed
voxel range from what is left in the scan (the app's voxel slider shows the same range):
with a whole turntable and background left in, the minimum was 0.09-0.1 mm; after deleting
them in the app, 0.04-0.05 mm for the same sessions. A result holds `path`, `voxel` (the
voxel requested, mm), `wanted_voxel` (the voxel without the scan's minimum),
`default_voxel` (the library's default), `seconds`, and `library_changed_voxel` when the
library asked to change the voxel during fusion and the change was accepted; or `error`
when the session was not fused.

Library calls, in the order Creality Scan 4.3.5 makes them (liborbbec_scan under
/Applications/CrealityScan.app/Contents/PlugIns):
    obscan_context_create -> obscan_static_set_use_delta_update(true)
    -> obscan_context_add_data_msg_listener -> obscan_context_add_process_msg_listener
    -> obscan_context_import_session(project.obp), session handle in the status callback
    -> per session: obscan_session_get_scan_handle_with_index,
       obscan_scan_config_super_detail(true), obscan_scan_get_default_opt_to_mesh_config,
       obscan_scan_optimization_to_mesh (the library writes <session>/result/Fused.ply)
    -> obscan_session_destroy -> obscan_context_destroy
Here obscan_scan_get_infomation, which gives the scan's voxel range, is called after
obscan_scan_config_super_detail; where the app calls it was not traced.
The import needs the project as the app left it (an already fused session without its
Fused.ply is dropped from the import), which the clone provides.
"""
import ctypes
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
from ctypes import CFUNCTYPE, POINTER, Structure, byref, c_bool, c_char_p, c_float, c_int, c_int32, c_uint64, c_void_p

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


def fuse(proj, dests):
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
        res_path = os.path.join(tmp, "result.json")
        with open(os.path.join(tmp, "library.log"), "wb") as log:
            rc = subprocess.run([sys.executable, "-I", os.path.abspath(__file__), clone, res_path]
                                + list(dests), stdout=log, stderr=subprocess.STDOUT, cwd=tmp).returncode
        res = {}
        if os.path.isfile(res_path):
            with open(res_path, encoding="utf-8") as f:
                res = json.load(f)
        out = {}
        for sid, dst in dests.items():
            r = res.get(sid) or {"error": res.get("error") or f"the fusion process exited with code {rc}"}
            if "fused" in r:
                try:
                    shutil.copyfile(r.pop("fused"), dst)
                    r["path"] = dst
                except OSError as e:
                    r = {"error": f"copying the fused file failed: {e}"}
            out[sid] = r
        return out
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)
        signal.signal(signal.SIGTERM, prev)


# ---- child process: runs the library on the clone ------------------------------------

class ContextConfig(Structure):
    _fields_ = [("input_algo_dependent_files_dir", c_char_p), ("output_ob_sdk_log_dir", c_char_p),
                ("output_ob_scan_log_dir", c_char_p), ("output_computer_performance_fps_dir", c_char_p)]


class OptConfig(Structure):
    # remove_markers is a 1-byte bool in the library followed by padding; the app marshals it
    # as a 4-byte BOOL, so 0/1 is written into all four bytes and the low byte is read.
    _fields_ = [("compute_speed", c_int32), ("voxel_size", c_float), ("credible_ratio", c_float),
                ("remove_markers", c_int32), ("export_format", c_int32)]


PROGRESS_CB = CFUNCTYPE(None, c_float)
STATUS_CB = CFUNCTYPE(None, c_int32)
RESULT_STATUS_CB = CFUNCTYPE(None, c_int32, c_void_p)
# OBScanDataMessage / OBScanProcessMessage {int msg_id; void *data} arrive by value:
# on arm64 in x0 (msg_id in the low 32 bits) and x1 (data).
MSG_CB = CFUNCTYPE(None, c_uint64, c_void_p)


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


def _run(proj, res_path, sids):
    """Import `proj` (the clone) once and fuse the sessions `sids`; write the results after each."""
    lib_path = library()
    work = os.path.dirname(res_path)
    log_dir, fps_dir = os.path.join(work, "logs"), os.path.join(work, "fps")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(fps_dir, exist_ok=True)
    # The library takes a folder for its computer-performance test result (fps.obconfig):
    # a copy of the app's file in the temp folder, so nothing is written next to the app's.
    if os.path.isfile(APP_FPS_CONFIG):
        shutil.copyfile(APP_FPS_CONFIG, os.path.join(fps_dir, "fps.obconfig"))
    lib = _load(lib_path)
    streaming = os.path.join(APP, "Contents", "Resources", "Data", "StreamingAssets")
    cfg = ContextConfig(streaming.encode(), log_dir.encode(), log_dir.encode(), fps_dir.encode())
    ctx = c_void_p()
    _check(lib.obscan_context_create(byref(ctx), byref(cfg)), "obscan_context_create")
    _check(lib.obscan_static_set_use_delta_update(True), "obscan_static_set_use_delta_update")

    current = {}

    def on_data(msg, data):
        # the receiver owns frames and images, as in the app
        mid = msg & 0xffffffff
        if mid == MSG_FRAME_READY and data:
            lib.obscan_frame_release(data)
        elif mid in MSG_IMAGES and data:
            lib.obscan_image_release(data)

    def on_process(msg, data):
        # the app asks the user here; this accepts the library's proposal and notes it
        if msg & 0xffffffff == MSG_NEED_CHANGE_VOXEL_SIZE and "scan" in current:
            current["changed"] = True
            lib.obscan_scan_optimization_to_mesh_confirm_change_voxel_size(current["scan"], True)

    data_listener, process_listener = Listener(MSG_CB(on_data)), Listener(MSG_CB(on_process))
    # the library refuses to import without a data listener
    _check(lib.obscan_context_add_data_msg_listener(ctx, ctypes.addressof(data_listener)), "add_data_msg_listener")
    _check(lib.obscan_context_add_process_msg_listener(ctx, ctypes.addressof(process_listener)), "add_process_msg_listener")

    res, session = {}, c_void_p()
    keep = []  # callbacks handed to the library stay referenced until _run returns (os._exit follows)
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

        for sid in sids:
            try:
                scan = handles.get(sid)
                if scan is None:
                    raise LibraryError(f"the library did not load session {sid} from the project")
                _check(lib.obscan_scan_config_super_detail(scan, True), "obscan_scan_config_super_detail")
                d = OptConfig()
                _check(lib.obscan_scan_get_default_opt_to_mesh_config(scan, byref(d)), "get_default_opt_to_mesh_config")
                wanted = min(d.voxel_size, MAX_VOXEL_MM)
                lo, _ = _voxel_range(lib, scan)
                # never below the finest voxel the library accepts for this scan
                opt = OptConfig(d.compute_speed, max(wanted, lo), d.credible_ratio, d.remove_markers & 0xff,
                                EXPORT_FORMAT_PLY)
                fused = os.path.join(proj, sid, "result", "Fused.ply")
                before = os.path.getmtime(fused) if os.path.exists(fused) else None
                fin, st = threading.Event(), {}

                def on_status(status):
                    st["status"] = status
                    fin.set()

                keep += [PROGRESS_CB(lambda p: None), STATUS_CB(on_status)]
                current.clear()
                current["scan"] = scan
                offset, t = _log_size(log_dir), time.time()
                status = lib.obscan_scan_optimization_to_mesh(scan, keep[-2], opt, keep[-1])
                if status == OB_SCAN_SUCCESS and not fin.wait(TIMEOUT_FUSION_S):
                    lib.obscan_scan_cancel_optimization_to_mesh(scan)
                    raise LibraryError(f"fusion did not finish in {TIMEOUT_FUSION_S} s, cancelled")
                status = status or st["status"]
                if status != OB_SCAN_SUCCESS:
                    errs = _log_errors(log_dir, offset)
                    raise LibraryError(f"fusion returned {status & 0xffffffff:#x}" + (f": {errs[0]}" if errs else ""))
                if not os.path.exists(fused) or os.path.getmtime(fused) == before:
                    raise LibraryError("the library reported success but wrote no Fused.ply")
                res[sid] = {"fused": fused, "voxel": round(opt.voxel_size, 6), "default_voxel": round(d.voxel_size, 6),
                            "wanted_voxel": round(wanted, 6), "seconds": round(time.time() - t, 1)}
                if current.get("changed"):
                    res[sid]["library_changed_voxel"] = True
            except LibraryError as e:
                res[sid] = {"error": str(e)}
            _write(res_path, res)
    except LibraryError as e:
        res["error"] = str(e)
        _write(res_path, res)
    finally:
        # close the project's databases before the process ends
        lib.obscan_context_remove_process_msg_listener(ctx, ctypes.addressof(process_listener))
        lib.obscan_context_remove_data_msg_listener(ctx, ctypes.addressof(data_listener))
        if session.value:
            lib.obscan_session_destroy(byref(session))
        lib.obscan_context_destroy(byref(ctx))


if __name__ == "__main__":
    # child process of fuse(): PROJECT (the clone) RESULT_JSON SESSION_ID...
    proj, res_path, sids = sys.argv[1], sys.argv[2], sys.argv[3:]
    os.chdir(os.path.dirname(res_path))  # the library's device layer works in the current folder
    try:
        _run(proj, res_path, sids)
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
