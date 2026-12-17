# Installing the `pointcloud` skill (for the agent doing it)

You are setting this skill up on someone's machine. Do every step yourself and
check it; ask the person only for what is theirs to know (where their scans are).

## 1. Put it where your client loads skills

Claude Code: `~/.claude/skills/pointcloud/` (this folder as is: `SKILL.md`,
`INSTALL.md`, `scripts/`, `pcl/`). Other clients: wherever they read `SKILL.md`
skills from. `<skill>` in SKILL.md means this folder.

## 2. Build `pcl` (Rust, one time, ~1 min)

```sh
# Rust >= 1.85 (edition 2024). Install with https://rustup.rs if `cargo` is missing.
cd <skill>/pcl
cargo build --release
./target/release/pcl            # no arguments: prints the command list
```

- Windows: the binary is `target\release\pcl.exe`. macOS / Linux: `target/release/pcl`.
- `pcl/.cargo/config.toml` builds with `target-cpu=native`: fast, but the binary
  only runs on CPUs like the build machine's. Building a binary for other machines:
  delete that file first.
- macOS on Apple silicon: builds natively (arm64), nothing to change. Xcode
  command-line tools are needed for the linker: `xcode-select --install`.
- No GPU, no system libraries; all crates are pure Rust.

## 3. Python side

Python 3.10+ with `numpy`, `scipy` and `Pillow` (`pip install numpy scipy pillow`).
That is all `pcv.py`, `crealityscan.py` and `clean.py` (the turntable cleaning of
`export`) import. Check:

```sh
python -c "import sys; sys.path.insert(0, '<skill>/scripts'); import pcv, clean, crealityscan; print('ok')"
```

Labels on pictures need a TrueType font with Cyrillic; `pcv._font` tries Arial /
Segoe (Windows), DejaVu (Linux), `/System/Library/Fonts/Supplemental/Arial.ttf`
(macOS). If labels come out as boxes, add a font path there.

## 4. Where the scans are

Ask the person which scanner and app they use, then look; do not ask them to
export unless the raw data cannot be found.

- **Creality Scan** (Raptor, Otter, Pika, Ferret): `python <skill>/scripts/crealityscan.py list`.
  Windows: `%LOCALAPPDATA%\Creality\CrealityScan\Projects`. macOS:
  `~/Library/CrealityScan/Projects` (Creality Scan 4.3.5). Elsewhere the script
  searches `~/Library` and `~` for a folder holding `project.obp`. If it finds none,
  search yourself (`find ~ -name project.obp 2>/dev/null`) and pass the folder as
  `CREALITYSCAN_PROJECTS=/path/to/Projects`. Each session's cloud is
  `<project>/<session>/result/Fused.ply` once the app has fused it, else the raw
  `<project>/<session>/result/model.ply` (x y z intensity nx ny nz).
  `export` fuses a session the app has not fused itself, through the app's scan
  library 3.5.7: that needs Creality Scan installed — in `/Applications` on macOS, in
  `C:\Program Files\CrealityScan` on Windows (64-bit Python, numpy and scipy). On first
  use the library is copied into a cache (macOS: `~/Library/Caches/pointcloud-skill/`,
  Windows: `%LOCALAPPDATA%\pointcloud-skill\`); another version in the app and no cache:
  it exports model.ply instead and prints a request to press Fusion in the app, as on Linux.
  Fusing on Windows copies the sessions it fuses into `%TEMP%` (1–2 GB each) and removes
  the copy afterwards. The library also looks for scanners on USB and the network while it
  works; fusion itself does not need either.
  The SQLite files (`resources.obscan`) are encrypted: do not decode them.
- **Other scanners** (Revopoint Revo Scan, Shining3D EXStar/EXScan, Artec Studio):
  find their project folder the same way (newest large `.ply`/`.asc`/`.xyz` files
  under the app's data folder or `~/Documents`) and check `pcl info` on each.
  Prefer per-pass point clouds over the app's fused mesh. If only an export
  exists, ask for "point cloud, ASC or PLY, with normals, per pass, not fused".
- Exports the person hands over: `.asc` / `.xyz` (x y z [nx ny nz]), `.ply`
  (binary or ASCII), `.stl` per pass all load in `pcl` and `pcv`.

Write down what you found (scanner, app, project folder) in your own memory or
notes so the next session does not search again.

## 5. Smoke test

```sh
pcl info <a scan>                       # count, normals, bbox, spacing
pcl planes <a scan> --json planes.json  # should list planes with rms ~0.01-0.1 mm
```

then `pcv.render("look.png", P, N)` on it and look at the picture. When these
work, read SKILL.md from the top: it is the method.

## Notes

- SKILL.md refers to `hammerola` (a CAD-from-code hub the original author uses) for
  the modelling step after the numbers; without it, model in whatever CAD tool you
  have and use `pcl dist` for scan-vs-model deviation.
- Speed figures in SKILL.md are from a 32-thread desktop; expect 2-4x slower on a
  laptop. While the person is still scanning, cap threads (`RAYON_NUM_THREADS=4`)
  so the scanner app keeps its real-time tracking.
