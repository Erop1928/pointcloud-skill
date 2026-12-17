# pointcloud — an agent skill: 3D-scanner point clouds to CAD numbers

A skill (`SKILL.md`) for coding agents (Claude Code and similar) that turns raw
3D-scanner output — several partial scans of one part — into one registered cloud
in the part's own datum frame, measures it (planes, sections, heights, walls) and
asks the person for the caliper readings and photos the scan cannot give.

- `pcl/` — Rust CLI: load ASC/XYZ/PLY/STL, ICP and FPFH+RANSAC registration, merge,
  plane extraction, deviation, mesh export. Fast on millions of points, CPU only.
- `scripts/pcv.py` — Python: renders, sections on a mm grid, datum frames,
  annotated measurement and photo requests.
- `scripts/crealityscan.py` — per-session point clouds straight out of Creality Scan
  project folders (no export, no fusion).

Setting it up on a new machine (Windows, macOS, Linux): **[INSTALL.md](INSTALL.md)** —
written for the agent doing the install. The method itself: **[SKILL.md](SKILL.md)**.

Tested on Windows with Creality Scan 4.x (Pika; fusion through the app's library 3.5.7) and on
macOS with Creality Scan 4.3.5
(Raptor).
