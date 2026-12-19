r"""Fuse Creality Scan sessions with the app's own library, without its window (macOS, Windows).

    import crealityfuse
    crealityfuse.available()                    None when fusion can run here, else the reason
    crealityfuse.fuse(PROJECT, {SID: DST, ...}, planes={SID: ID|"none"}, objects={SID: ID})
                                                fuse the sessions SID of PROJECT (folder names
                                                from project.obp), copy each Fused.ply to its
                                                DST; returns {SID: result}; `planes` is the
                                                support plane chosen for a session after a
                                                refusal, `objects` the piece taken as the object
                                                instead of the automatic one (clean.detect's
                                                plane and obj arguments)
    crealityfuse.preview(PROJECT, {SID: DST, ...}, planes=None, objects=None)
                                                only the cleaning that fuse() does first, nothing
                                                fused; returns {SID: the session's "clean" result
                                                of fuse(), or {"refused", "png"}}
    crealityfuse.markers(PROJECT, {SID: DST, ...})
                                                write the markers the scanner saw in each session
                                                SID to its DST, one per line: x y z nx ny nz r
                                                (mm, the session's own frame, as its model.ply
                                                and Fused.ply); the k-th line (from 0) is marker k
                                                of the library's list, which is stable for a
                                                session and unrelated between sessions; returns
                                                {SID: {"markers": count, "path": DST}} or
                                                {SID: {"error": ...}}

The library is pinned to liborbbec_scan 3.5.7 (Creality Scan 4.3.5): the calls and struct layouts
below were read from that build. On first use it is copied from the app with every library it
loads through @loader_path (found with otool -L) and StreamingAssets/fps.obconfig into
~/Library/Caches/pointcloud-skill/liborbbec_scan-3.5.7/ (`cp -c -L`, APFS clones, into a temp
folder renamed into place); from then on that copy is loaded, whatever version the app is updated
to. Without the copy and without 3.5.7 in the app, available() names the app's version.
On Windows (Creality Scan in Program Files, the same library 3.5.7 as lib_orbbec_scan.dll, its
version read from the DLL's version resource) the whole CrealityScan_Data\Plugins\x86_64 folder
and three files of StreamingAssets are copied into
%LOCALAPPDATA%\pointcloud-skill\lib_orbbec_scan-3.5.7\ (330 MB; the Microsoft Store Python keeps it
in its own package folder, transparently).

Windows differences: no copy-on-write, so instead of the whole project only the requested
session folders, the data_dir and the top-level files are copied, and the copy's project.obp
lists only those sessions (1-2 GB a session, seconds on an SSD). A message struct
handed to a listener arrives as a pointer (x64 passes a 16-byte struct by reference). The
child ends with TerminateProcess, since os._exit still runs the DLLs' detach code, where the
library crashes. Each child gets a fresh fps folder: with fps.obconfig already in it, the
library crashed in obscan_context_create. The library logs the scanner if one is plugged in
and searches the network for scanners (UDP), as on macOS.

fuse() clones the whole project (`cp -c -R`, APFS: no extra space; Windows: see above) into a temp folder
($TMPDIR/crealityfuse-*) and runs this file as a script on the clone in two child
processes, one after the other, each importing the clone: the library prints to stdout,
keeps threads and may crash at exit, so it never loads into the caller. The first child
cleans the requested sessions (scipy and numpy needed, see clean.py): it deletes the
turntable / table, the contact strip and what is not attached to the object from each
session's raw cloud through the library, as the app's eraser does; the edit is written to
the clone when the child destroys the session, so fusion runs in the second child after a
fresh import, and only if no session was refused or given an id it does not have (below).
That child reads each session's raw cloud size right after the import and fuses the sessions
one after another; fuse() compares the size with the cleaning's result, so `clean` says only
what the fused cloud really went through.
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
layer_mm, plane_d_mm, object: the id of the piece taken as the object, object_count: how many
candidates there were) and `png`, the before/after picture, copied next to the Fused.ply as
DST without ".ply" + "_clean.png" (`png_error` instead when that copy failed); or
{"error": ...} when the cleaning failed or its edit did not reach the clone: the session is
then fused as it was, or as the clone holds it when the error says the state is unknown.
When clean.detect refuses a session (it cannot tell which plane the object stands on) and
`planes` has no choice for it, or `planes` or `objects` gives a session an id it does not
have, nothing is fused: every session's result is then {"refused": reason, "png": the
candidate planes' picture, copied to DST without ".ply" + "_planes.png"} for a refused
session, {"bad_choice": reason} for a wrong id and {"waiting": True} for the others; the
caller fixes its choices and calls again.

markers() clones the project the same way and runs one child, "markers", which imports the
clone and reads each session's markers with obscan_scan_get_markers (centres and normals as
float4, radius as float, metres; the arrays belong to the library and are copied before the
session is destroyed); the clone is removed as after fuse().

Library calls, in the order Creality Scan 4.3.5 makes them:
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

WIN = sys.platform == "win32"
LIB_VERSION = "3.5.7"
if WIN:
    APP = os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "CrealityScan")
    APP_PLUGINS = os.path.join(APP, "CrealityScan_Data", "Plugins", "x86_64")
    APP_STREAMING = os.path.join(APP, "CrealityScan_Data", "StreamingAssets")
    APP_FPS_CONFIG = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Creality", "CrealityScan", "fps.obconfig")
    LIB_NAME = "lib_orbbec_scan.dll"
    CACHE = os.path.join(os.environ.get("LOCALAPPDATA", ""), "pointcloud-skill", f"lib_orbbec_scan-{LIB_VERSION}")
    # StreamingAssets files the library may read as its algo folder (the Unity bundles are not copied)
    STREAMING_FILES = ("algo.obconfig", "rot_model_core_1.bin", "tex_model_core_1.bin")
else:
    APP = "/Applications/CrealityScan.app"
    APP_PLUGINS = os.path.join(APP, "Contents", "PlugIns")
    APP_STREAMING = os.path.join(APP, "Contents", "Resources", "Data", "StreamingAssets")
    APP_FPS_CONFIG = os.path.expanduser("~/Library/CrealityScan/fps.obconfig")
    LIB_NAME = f"liborbbec_scan.{LIB_VERSION}.dylib"
    CACHE = os.path.expanduser(f"~/Library/Caches/pointcloud-skill/liborbbec_scan-{LIB_VERSION}")
    STREAMING_FILES = ("fps.obconfig",)
MAX_VOXEL_MM = 0.06
OB_SCAN_SUCCESS = 0
EXPORT_FORMAT_PLY = 2
MSG_NEED_CHANGE_VOXEL_SIZE = 341967108
MSG_FRAME_READY = 325189890
MSG_IMAGES = (0, 325189888, 325189889)  # new RGB, depth, IR image
TIMEOUT_IMPORT_S = 600
TIMEOUT_FUSION_S = 3600
TIMEOUT_EDIT_S = 300


def _dll_version(path):
    """major.minor.patch of the FileVersion in a DLL's version resource, or None."""
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return None
    m = re.search("FileVersion\0+".encode("utf-16-le") + rb"((?:[0-9.]\x00)+)", data)
    if not m:
        return None
    return ".".join(m.group(1).decode("utf-16-le").split(".")[:3])


def _app_version():
    """The version of the app's scan library: on Windows from lib_orbbec_scan.dll's version
    resource, on macOS the newest liborbbec_scan.<version>.dylib (a real file, not a symlink);
    None when there is none."""
    if WIN:
        return _dll_version(os.path.join(APP_PLUGINS, LIB_NAME))
    libs = [p for p in glob.glob(os.path.join(APP_PLUGINS, "liborbbec_scan.*.dylib")) if not os.path.islink(p)]
    ver = lambda p: [int(x) for x in re.findall(r"\d+", os.path.basename(p))]
    return os.path.basename(max(libs, key=ver))[len("liborbbec_scan."):-len(".dylib")] if libs else None


def library():
    """liborbbec_scan LIB_VERSION in CACHE, which is built from the app on first use; None when the
    cache is missing and the app has no real liborbbec_scan.LIB_VERSION.dylib. OSError when
    building the cache fails."""
    lib = os.path.join(CACHE, LIB_NAME)
    if not os.path.isfile(lib):
        src = os.path.join(APP_PLUGINS, LIB_NAME)
        if not os.path.isfile(src) or os.path.islink(src):
            return None
        if WIN:
            if _dll_version(src) != LIB_VERSION:
                return None
            _build_cache_win()
        else:
            _build_cache()
    return lib


def _build_cache_win():
    """Copy the app's whole Plugins\\x86_64 folder (the library loads some of its neighbours at run
    time, which an import table does not list) and STREAMING_FILES into CACHE."""
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    tmp = tempfile.mkdtemp(prefix=os.path.basename(CACHE) + ".", dir=os.path.dirname(CACHE))
    try:
        shutil.copytree(APP_PLUGINS, tmp, dirs_exist_ok=True)
        os.makedirs(os.path.join(tmp, "StreamingAssets"), exist_ok=True)
        for name in STREAMING_FILES:
            if os.path.isfile(os.path.join(APP_STREAMING, name)):
                shutil.copyfile(os.path.join(APP_STREAMING, name), os.path.join(tmp, "StreamingAssets", name))
        os.rename(tmp, CACHE)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)  # gone already after the rename


def _loader_deps(path):
    """Names of the libraries `path` loads from its own folder (@loader_path/<name>), without its
    own install name, which otool -L lists too."""
    def names(flag):
        r = subprocess.run(["otool", flag, path], capture_output=True, text=True)
        if r.returncode:
            raise OSError(f"otool {flag} {path}: {r.stderr.strip()}")
        return {l.split()[0][len("@loader_path/"):] for l in r.stdout.splitlines()
                if l.strip().startswith("@loader_path/")}
    return names("-L") - names("-D")


def _cp(src, dst):
    r = subprocess.run(["cp", "-c", "-L", src, dst], capture_output=True, text=True)
    if r.returncode:
        raise OSError(f"cp {src}: {r.stderr.strip()}")


def _build_cache():
    """Copy LIB_NAME and every library it loads through @loader_path, under the names it loads them
    by (the app's symlinks resolved), and StreamingAssets/fps.obconfig from the app into CACHE."""
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    tmp = tempfile.mkdtemp(prefix=os.path.basename(CACHE) + ".", dir=os.path.dirname(CACHE))
    try:
        todo, done = [LIB_NAME], set()
        while todo:
            name = todo.pop()
            if name in done:
                continue
            done.add(name)
            _cp(os.path.join(APP_PLUGINS, name), os.path.join(tmp, name))
            todo += _loader_deps(os.path.join(APP_PLUGINS, name))
        os.mkdir(os.path.join(tmp, "StreamingAssets"))
        _cp(os.path.join(APP_STREAMING, "fps.obconfig"), os.path.join(tmp, "StreamingAssets", "fps.obconfig"))
        os.rename(tmp, CACHE)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)  # gone already after the rename


def available():
    if sys.platform != "darwin" and not WIN:
        return "fusing here needs macOS or Windows with Creality Scan installed"
    if WIN and ctypes.sizeof(c_void_p) != 8:
        return "fusing here needs a 64-bit Python"
    try:
        if library():
            return None
    except OSError as e:
        return f"copying Creality Scan's scan library {LIB_VERSION} into {CACHE} failed: {e}"
    found = _app_version()
    return (f"this skill drives Creality Scan's scan library {LIB_VERSION}, which is neither in {CACHE} nor in "
            f"the app, which has " + (f"version {found}" if found else f"no scan library under {APP_PLUGINS}"))


def _sigterm(signum, frame):
    raise SystemExit(128 + signum)


def _copy_sessions(proj, clone, sids):
    """Windows, where a copy is not free: copy the project's top-level files, its data_dir and the
    session folders `sids` only, and list only those sessions in the copy's project.obp."""
    with open(os.path.join(proj, "project.obp"), encoding="utf-8") as f:
        lines = f.read().splitlines()
    data_dir = next((l.split(":", 1)[1].strip() for l in lines if l.startswith("data_dir:")), None)
    os.makedirs(clone)
    for name in os.listdir(proj):
        src = os.path.join(proj, name)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(clone, name))
        elif name == data_dir or name in sids:
            shutil.copytree(src, os.path.join(clone, name))
    out, in_sessions = [], False
    for l in lines:
        if l.startswith("sessions:"):
            in_sessions = True
            out.append(l)
            out += [f"  - {s}" for s in sids]
            continue
        if in_sessions and l.startswith((" ", "\t", "-")):
            continue  # the original list
        in_sessions = False
        out.append(l)
    with open(os.path.join(clone, "project.obp"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out))


@contextlib.contextmanager
def _cloned(proj, sids):
    """A clone of project folder `proj` in a new temp folder: yields (temp folder, clone, None), or
    (temp folder, None, reason) when cloning fails. On macOS the whole project is cloned (APFS,
    no extra space); on Windows only the sessions `sids` are copied (_copy_sessions). The temp
    folder is removed on the way out. SIGTERM raises SystemExit meanwhile, so subprocess.run kills
    its child and the folder is removed then too; the previous handler is restored on the way
    out."""
    prev, tmp = signal.signal(signal.SIGTERM, _sigterm), None
    try:
        tmp = tempfile.mkdtemp(prefix="crealityfuse-")
        clone = os.path.join(tmp, os.path.basename(os.path.normpath(proj)))
        if WIN:
            try:
                _copy_sessions(proj, clone, list(sids))
                err = None
            except OSError as e:
                err = f"copying the project failed: {e}"
        else:
            cp = subprocess.run(["cp", "-c", "-R", proj, clone], capture_output=True, text=True)
            err = f"cloning the project failed: {cp.stderr.strip()}" if cp.returncode else None
        if err:
            yield tmp, None, err
        else:
            yield tmp, clone, None
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)
        signal.signal(signal.SIGTERM, prev)


def markers(proj, dests):
    """Write the markers of the sessions {session id: dst} of project folder `proj`; see the module
    docstring."""
    why = available()
    if why:
        return {sid: {"error": why} for sid in dests}
    with _cloned(proj, dests) as (tmp, clone, err):
        if err:
            return {sid: {"error": err} for sid in dests}
        got, rc = _child("markers", clone, tmp, list(dests))
        out = {}
        for sid, dst in dests.items():
            r = got.get(sid) or {"error": got.get("error") or f"the markers process exited with code {rc}"}
            if "markers" in r:
                with open(dst, "w", encoding="utf-8") as f:
                    f.writelines(" ".join(f"{v:.6f}" for v in m) + "\n" for m in r["markers"])
                r = {"markers": len(r["markers"]), "path": dst}
            out[sid] = r
        return out


def fuse(proj, dests, planes=None, objects=None):
    """Fuse the sessions {session id: dst} of project folder `proj`; see the module docstring."""
    why = available()
    if why:
        return {sid: {"error": why} for sid in dests}
    with _cloned(proj, dests) as (tmp, clone, err):
        if err:
            return {sid: {"error": err} for sid in dests}
        sids = list(dests)
        cleaned, crc = _clean_child(clone, tmp, sids, planes, objects)
        cleaned = {sid: cleaned.get(sid) or {"error": cleaned.get("error") or f"the cleaning process exited with code {crc}"}
                   for sid in sids}
        if any("refused" in c or "bad_choice" in c for c in cleaned.values()):
            return {sid: _refusal(cleaned[sid], dst) for sid, dst in dests.items()}
        fused, frc = _child("fuse", clone, tmp, sids)
        out = {}
        for sid, dst in dests.items():
            r = fused.get(sid) or {"error": fused.get("error") or f"the fusion process exited with code {frc}"}
            c = _verified(cleaned[sid], r.pop("raw_points", None), crc)
            png = c.pop("png", None)
            if "fused" in r:
                try:
                    shutil.copyfile(r.pop("fused"), dst)
                    r["path"] = dst
                except OSError as e:
                    r = {"error": f"copying the fused file failed: {e}"}
                if "path" in r:
                    _copy_picture(c, png, dst)
            r["clean"] = c
            out[sid] = r
        return out


def preview(proj, dests, planes=None, objects=None):
    """Only the cleaning of the sessions {session id: dst} of project folder `proj`, the one fuse()
    does first, on the clone, nothing fused: {session id: its cleaning result} as in fuse()'s
    `clean`, or {"error": ...}, or {"refused": reason, "png": ...} where clean.detect cannot choose
    the plane, or {"bad_choice": reason} for an id the session does not have; the picture is
    copied to DST without ".ply" + "_clean.png" (or "_planes.png")."""
    why = available()
    if why:
        return {sid: {"error": why} for sid in dests}
    with _cloned(proj, dests) as (tmp, clone, err):
        if err:
            return {sid: {"error": err} for sid in dests}
        cleaned, crc = _clean_child(clone, tmp, list(dests), planes, objects)
        out = {}
        for sid, dst in dests.items():
            c = cleaned.get(sid) or {"error": cleaned.get("error") or f"the cleaning process exited with code {crc}"}
            if "refused" in c:
                c = _refusal(c, dst)
            else:
                _copy_picture(c, c.pop("png", None), dst)
            out[sid] = c
        return out


def _clean_child(clone, tmp, sids, planes, objects):
    """Run the "clean" child on the clone with the agent's choices (clean.detect's plane and obj per
    session); its results and exit code."""
    with open(os.path.join(tmp, "choices.json"), "w", encoding="utf-8") as f:
        json.dump({"planes": planes or {}, "objects": objects or {}}, f)
    return _child("clean", clone, tmp, sids)


def _copy_picture(c, png, dst):
    """Copy the cleaning picture `png` (when there is one) to DST without ".ply" + "_clean.png" and
    record that in the cleaning result `c` as "png"; "png_error" instead when the copy failed."""
    if not png:
        return
    try:
        c["png"] = dst[:-4] + "_clean.png"
        shutil.copyfile(png, c["png"])
    except OSError as e:
        c.pop("png")
        c["png_error"] = f"copying the picture failed: {e}"


def _refusal(c, dst):
    """What fuse() returns for a session when it stops before fusion, from its cleaning result `c`:
    the refusal with its picture copied to DST without ".ply" + "_planes.png", the id it does not
    have, or waiting for the other sessions."""
    if "refused" in c:
        png = dst[:-4] + "_planes.png"
        shutil.copyfile(c["png"], png)
        return {"refused": c["refused"], "png": png}
    if "bad_choice" in c:
        return {"bad_choice": c["bad_choice"]}
    return {"waiting": True}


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


# -E, not -I: -I also hides the user site-packages, where pip puts numpy and scipy when the
# Python's own are read-only (Apple's Command Line Tools Python, Windows)
CHILD_FLAGS = ["-E"]


def missing_modules():
    """Which of numpy, scipy and Pillow, needed by the cleaning in the "clean" child, this Python
    does not find when started as the children are."""
    code = "import importlib.util as u; print(*(m for m in ('numpy', 'scipy', 'PIL') if u.find_spec(m) is None))"
    return subprocess.run([sys.executable, *CHILD_FLAGS, "-c", code], capture_output=True, text=True).stdout.split()


def _child(mode, clone, tmp, sids):
    """Run this file as a child on the clone (mode "clean", "fuse" or "markers"); its results and
    exit code."""
    res_path = os.path.join(tmp, f"{mode}.json")
    with open(os.path.join(tmp, f"{mode}.log"), "wb") as log:
        rc = subprocess.run([sys.executable, *CHILD_FLAGS, os.path.abspath(__file__), mode, clone, res_path] + sids,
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


class Markers(Structure):
    # obscan_scan_get_markers: num markers, then float4 centres and float4 normals (4th = 0) and a
    # float radius each, metres, owned by the library until the session is destroyed
    _fields_ = [("num", c_uint32), ("points", c_void_p), ("normals", c_void_p), ("radius", c_void_p)]


PROGRESS_CB = CFUNCTYPE(None, c_float)
STATUS_CB = CFUNCTYPE(None, c_int32)
RESULT_STATUS_CB = CFUNCTYPE(None, c_int32, c_void_p)
EDIT_CB = CFUNCTYPE(None, c_void_p)


class Message(Structure):
    # OBScanDataMessage / OBScanProcessMessage
    _fields_ = [("msg_id", c_int32), ("data", c_void_p)]


if WIN:
    # The message is passed by value, which on x64 Windows means a pointer to a copy (a 16-byte
    # struct does not fit a register).
    MSG_CB = CFUNCTYPE(None, POINTER(Message))

    def _msg_cb(handler):
        return MSG_CB(lambda p: handler(p.contents.msg_id & 0xffffffff, p.contents.data))
else:
    # on arm64 the message arrives in x0 (msg_id in the low 32 bits) and x1 (data)
    MSG_CB = CFUNCTYPE(None, c_uint64, c_void_p)

    def _msg_cb(handler):
        return MSG_CB(handler)


class Listener(Structure):
    _fields_ = [("on_message", MSG_CB)]


def _load(path):
    if WIN:
        # the library's neighbours, also those it loads by name at run time
        d = os.path.dirname(path)
        os.add_dll_directory(d)
        os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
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
        "obscan_scan_get_markers": [c_void_p, POINTER(Markers)],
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


# paths go to the library as the C runtime's narrow strings: the ANSI code page on Windows
_ENC = "mbcs" if WIN else "utf-8"


def _path(p):
    return p.encode(_ENC)


class LibraryError(Exception):
    pass


def _check(status, what):
    if status != OB_SCAN_SUCCESS:
        raise LibraryError(f"{what} returned {status & 0xffffffff:#x}")


def _voxel_range(lib, scan):
    """opt_voxel_size_range of OBScanInformation (min, max in mm): the two floats just before
    the struct's bools, which start at byte 48 (super_detail_state at byte 51 flips with
    obscan_scan_config_super_detail). The dump gives the field order, not the array sizes."""
    buf = ctypes.create_string_buffer(4096)  # the struct's size is not known; it is smaller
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
    # a fresh fps folder per process: on Windows the library crashes in obscan_context_create
    # (access violation) when the folder already held fps.obconfig before the process started,
    # e.g. after the cleaning child
    shutil.rmtree(fps_dir, ignore_errors=True)
    os.makedirs(fps_dir)
    # The library takes a folder for its computer-performance test result (fps.obconfig):
    # a copy of the app's file in the temp folder, so nothing is written next to the app's.
    if os.path.isfile(APP_FPS_CONFIG):
        shutil.copyfile(APP_FPS_CONFIG, os.path.join(fps_dir, "fps.obconfig"))
    lib = _load(library())
    streaming = os.path.join(CACHE, "StreamingAssets")
    cfg = ContextConfig(_path(streaming), _path(log_dir), _path(log_dir), _path(fps_dir))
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

    data_listener, process_listener = Listener(_msg_cb(on_data)), Listener(_msg_cb(on_proc))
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
        _check(lib.obscan_context_import_session(ctx, keep[-2], _path(os.path.join(proj, "project.obp")), keep[-1], False),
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
            handles[os.path.basename(os.path.normpath(ctypes.string_at(p.value).decode(_ENC, "replace")))] = h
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


def _session_markers(lib, scan, sid, env):
    """The session's markers in its own frame: {"markers": [[x, y, z, nx, ny, nz, radius], ...]},
    mm, in the library's order."""
    m = Markers()
    _check(lib.obscan_scan_get_markers(scan, byref(m)), "obscan_scan_get_markers")
    if not m.num:
        return {"markers": []}
    P = (c_float * (4 * m.num)).from_address(m.points)
    N = (c_float * (4 * m.num)).from_address(m.normals)
    R = (c_float * m.num).from_address(m.radius)
    return {"markers": [[P[4 * k] * 1000.0, P[4 * k + 1] * 1000.0, P[4 * k + 2] * 1000.0,
                         N[4 * k], N[4 * k + 1], N[4 * k + 2], R[k] * 1000.0] for k in range(m.num)]}


def _clean_session(lib, scan, sid, env, planes, objects):
    """Delete the support and what is not on it from the session's raw cloud (clean.detect); the
    edit reaches the session's files when the session is destroyed. Returns the summary and the
    picture's path, or {"removed": 0} when there is nothing to delete, or {"refused": reason,
    "png": the candidate planes' picture} when clean.detect cannot choose the plane, or
    {"bad_choice": reason} when the plane or object id chosen for the session is not one it has."""
    import numpy as np
    import clean
    pc = _raw_points(lib, scan)
    pts = np.ctypeslib.as_array((c_float * (4 * pc.num)).from_address(pc.points)).reshape(-1, 4)
    nrm = np.ctypeslib.as_array((c_float * (4 * pc.num)).from_address(pc.normals)).reshape(-1, 4)
    # the library works in metres; float64 as clean.py's own reading of model.ply: in float32 the
    # same session can get another decision (a refusal became "nothing to clean")
    P, N = pts[:, :3].astype(np.float64) * 1000.0, nrm[:, :3].astype(np.float64)
    try:
        res = clean.detect(P, N, plane=planes.get(sid), obj=objects.get(sid))
    except clean.BadChoice as e:
        return {"bad_choice": str(e)}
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
    # child process of fuse(), preview() and markers(): clean|fuse|markers PROJECT (the clone) RESULT_JSON SESSION_ID...
    mode, proj, res_path, sids = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
    import faulthandler
    faulthandler.enable()  # a crash in the library leaves the Python stack in the child's log
    os.chdir(os.path.dirname(res_path))  # the library's device layer works in the current folder
    try:
        if mode == "clean":
            with open(os.path.join(os.path.dirname(res_path), "choices.json"), encoding="utf-8") as f:
                _run(proj, res_path, sids, functools.partial(_clean_session, **json.load(f)))
        elif mode == "markers":
            _run(proj, res_path, sids, _session_markers)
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
    # skip the library's static destructors, which may crash at exit; on Windows os._exit still
    # runs every DLL's detach code, where the library crashes, so the process terminates itself
    if WIN:
        k32 = ctypes.WinDLL("kernel32")
        k32.GetCurrentProcess.restype = c_void_p
        k32.TerminateProcess.argtypes = [c_void_p, c_uint32]
        k32.TerminateProcess(k32.GetCurrentProcess(), code)
    os._exit(code)
