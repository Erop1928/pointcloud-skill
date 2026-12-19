---
name: pointcloud
description: Turn raw 3D-scanner output — several partial scans of one object as point clouds (.asc/.xyz/.ply) or per-pass meshes (.stl) — into one registered, cleaned cloud in the part's own datum frame, then measure it (planes, sections, heights, wall positions) and ask the owner for the photos and caliper readings the scan cannot give. Fast Rust tool (`pcl`) for loading, registration (ICP, FPFH+RANSAC), merging, plane extraction and deviation; Python (`pcv`) for pictures, sections and annotated measurement requests. Use whenever there is MORE THAN ONE scan of a part, a point cloud rather than a clean mesh, a scan that the scanner software could not fuse or that lost detail when fused, or a request like "сшей сканы", "облако точек", "point cloud", "склей проходы сканера", "выровнять сканы", "смоделировать по облаку точек", "скан с нескольких сторон", "реверс по сканам". Before modelling in hammerola from a scan, this skill produces the cloud, frame and numbers; hammerola's references/scan.md then governs the modelling and validation.
version: 1
---

# Point clouds to CAD numbers

Professional reverse engineers skip the scanner's mesh fusion — it eats edges and
small features — and model straight on the point cloud. This skill does the
same: register the passes yourself, keep every point, measure on the cloud. The one
fusion worth taking is Creality Scan's per-session Fused.ply: it is rebuilt from all of
the session's frames and keeps the edges (see the Creality Scan section).

```
<skill>/pcl/target/release/pcl[.exe]  Rust, rayon; all heavy lifting
<skill>/scripts/pcv.py                 Python: read PLY, render, sections, frames, annotate
<skill>/scripts/crealityscan.py        Python: session clouds out of Creality Scan project folders
<skill>/scripts/crealityfuse.py        Python: Creality Scan's own Fusion on a copy of a project (macOS, Windows)
<skill>/scripts/clean.py              Python: remove the turntable, table and background from a session cloud
<skill>/scripts/markers.py            Python: register Creality Scan sessions by the markers the scanner saw
```

Build once (Rust ≥ 1.85; setup on a new machine: INSTALL.md): `cargo build --release` in `<skill>/pcl`. Run `pcl` with no
arguments for the command list. Python side: `sys.path.insert(0, r"<skill>/scripts"); import pcv`.

Speed reference (32 threads, this machine): read a 1.7 M-point ASC 0.08 s (numpy
`fromstring` 20 s+); align four 1.4–2.2 M-point passes 19 s; plane extraction on 3 M
points 2.5 s. CPU is enough at these sizes; do not reach for the GPU until a step
takes minutes.

## Straight from the scanner's project folder (Creality Scan)

An ASC/STL the owner exported is one session, often the fused or worst one. The
scanner app keeps every session's cloud in its project folder: take them from there.

```
python <skill>/scripts/crealityscan.py list               # projects, sessions, result files, newest first
python <skill>/scripts/crealityscan.py export "My scan" OUT --dry-run # the cleaning only, seconds: pictures, nothing fused
python <skill>/scripts/crealityscan.py export "My scan" OUT # OUT/<project>_s<i>.ply + a 4-view sheet each
```

- Root: `%LOCALAPPDATA%\Creality\CrealityScan\Projects\<project>` on Windows,
  `~/Library/CrealityScan/Projects/<project>` on macOS; elsewhere the script searches
  (or set `CREALITYSCAN_PROJECTS`). `project.obp` lists
  the sessions in scan order. `export` takes each session's `result/Fused.ply` when the
  app has fused it (Fusion). A session the app has not fused, export fuses itself on
  macOS or Windows with Creality Scan installed: `crealityfuse.py` runs the app's scan
  library on a copy of the project (the owner's folder is only read): an APFS clone of the
  whole project on macOS, on Windows a copy of only the sessions asked for (1–2 GB each,
  seconds on an SSD) in `%TEMP%`. The skill is pinned to that library's version 3.5.7: on
  first use it and the libraries it loads are copied out of the app — into
  `~/Library/Caches/pointcloud-skill/liborbbec_scan-3.5.7/` (207 MB) on macOS, the whole
  `Plugins\x86_64` folder into `%LOCALAPPDATA%\pointcloud-skill\lib_orbbec_scan-3.5.7\`
  (330 MB) on Windows — and that copy is
  used from then on, so an app update cannot change the calls under the skill; with no copy
  and another version in the app, index.txt names that version and export falls back to
  model.ply (below). Fusion runs with super detail on, the
  library's default voxel capped at 0.06 mm but not below the finest voxel the library
  allows for the scan after cleaning: 0.09–0.1 mm while a whole turntable and background are
  left in, 0.04–0.05 mm for the same sessions after deleting them in the app. So before
  fusing, export removes the turntable or table and the background from every session it
  fuses itself (`clean.py`, through the library, on the clone): the owner does not clean
  in the app. It finds the plane the object stands on and drops everything below it, a
  ~0.6 mm strip above it where the object touches it (the object's own bottom at the
  contact goes with the strip), and every piece not attached to the object; a marker
  anchor touching the object stays. The object is the piece nearest the middle of the
  table's visible surface, so marker anchors at the turntable's rim go even when they are
  larger than the part, and a part held on a stand the scanner does not see stays. A cloud with no support plane loses only the small
  pieces not attached to the object. Fusion
  takes 0.5–5 min per session on an M4 laptop (262 s for 5 100 frames), so give export
  minutes when several sessions need it. index.txt says it was fused here and at what
  voxel, and what the cleaning removed; `<project>_s<i>_clean.png` shows the cloud before
  (grey below the plane, red the strip, orange the pieces dropped) and after: look at it.
  Fusion brings back fragments the raw cloud did not have (streaks at the level of the
  table that was cut off), so export then drops the small pieces (under 1 % of the object)
  of the fused cloud not attached to it: the session's line says how many ("after
  fusion: ..."), and
  `<project>_s<i>_detached.png` shows them.
  Fusion takes minutes and a wrong cut shows only after it, so run `export --dry-run` first:
  it runs only this cleaning, on the same cloud in the same way, so its ids are the ones the
  real export uses, fuses and copies nothing, and writes for each session export would clean
  `<project>_s<i>_clean.png` with the id of every candidate piece for the object drawn
  beside it and joined to it by a line, or `<project>_s<i>_planes.png` where the detector
  cannot tell which plane the object stands on (its line in index.txt is REFUSED, with the
  reason; the other sessions are still cleaned and drawn; exit code 2). Open every picture
  and decide, as the agent: for a refusal take the id of the plane directly under the
  object (the turntable disc, not the table under it), or `none` if the session has no
  table, and pass `--plane s<i>=<id>` (or `=none`); when `_clean.png` kept the wrong piece
  (a marker anchor instead of the part), pass `--object s<i>=<id>`, the id joined to the
  right piece in the "before" views. Repeat the dry run with those choices until every
  picture is right, then run export without `--dry-run` with the same choices; without
  `--dry-run` a refusal or an id the session does not have (a FAILED line) still stops the
  run before any fusion.
  The detector cuts only by a plane that has almost nothing under it and reaches well
  beyond what stands on it; a base or ledge of the part that looks like a table from above
  leads to a refusal, and the answer is then the table's id, never the part's. A turntable
  almost entirely covered by a large part may be left in ("cleaning: nothing to remove" or
  "no support plane found").
  When `_clean.png` shows a wrong cut that `--plane` and `--object` cannot fix (the table
  left in, the part cut), clean that session in the app
  by hand AND press Fusion there, then export again: export copies app-fused sessions as
  they are, while a session the app has not fused is cleaned again by the detector. When the scan's minimum still held the voxel
  above 0.06 mm after the cleaning, the line says so: relay it to the owner. Where fusion is unavailable or fails, export copies the raw
  `result/model.ply` (x y z intensity nx ny nz, ~0.07–0.14 mm spacing) cleaned the same
  way and prints a line asking for Fusion on that session in the app: relay it to the
  owner. `pcl` and `pcv` read either file as is. Fusion rebuilds the session
  from all of its frames: 7.9 M points against 0.36 M in model.ply for one session of a
  90 mm part. In a Fused.ply the app made, the turntable, table and clutter around the
  part are gone only where they were deleted in the app, and a deletion made on the fused
  mesh reaches Fused.ply alone; export copies those as they are. Export cleans each session
  it fuses itself and the raw model.ply it falls back to; left in, they can be larger than
  the part and outweigh it in registration. Pieces missing from model.ply can come back
  in Fused.ply: in one project up to 3.6 % of a session's vertices, fragments up to 30 mm
  across and 20 mm off the raw surface. The export sheet shows them.
  On that 90 mm cylinder Fused.ply was as flat and as sharp as model.ply (end face rms
  0.029 vs 0.031 mm, rim at full radius 0.1 mm below the face in both) with fewer
  outliers. `--fused` also copies the app's merged `Mesh.ply`.
- Sessions of one project are in separate frames: `pcl align OUT s1.ply s2.ply ...
  --global 1`. Three sessions of a sprayed medium-format holder registered at p50
  0.04–0.08 mm, overlap 46–91 %. Check the merged sheet coloured by session: a
  door or slide that moved between sessions shows as two copies.
- `resources.obscan` (SQLite) holds the raw frames, poses and markers, but its
  blobs are encrypted (the app ships aes256.dll). Leave them alone: Fused.ply is that
  data reconstructed by the app's own library, and export fuses a session the app has not.
- The app may still be writing (`-wal` files): copy, never write into its folders.
- Look at older projects too: the camera body or the part's mating piece is often
  already scanned there (a camera body next to its film holder).

## The pipeline

1. **Look at what came in.** `pcl info *.asc *.stl` — counts, normals, bbox, spacing.
   Scanner ASC exports usually carry normals (x y z nx ny nz) — keep them, they
   orient everything downstream. An STL of a pass is the same points triangulated;
   `pcl` reads either.
   Then one picture per pass (`pcv.render`) to know what each saw.
   - **Cut off a marker anchor set on the part** in each pass's own file before `align`:
     moved between passes, it lands in the merge and in the mesh once per pass.
     `pcl planes pass.ply --json p.json --out p_labels.ply` numbers the faces; render
     `p_labels.ply` coloured by tag with the ids at the centroids (`pcv.annotate`) and
     pick the face the anchor stands on. Flip that plane's `n`, `d` if the median of
     `P @ n - d` over the pass is positive (the part then lies on the negative side), and
     render the points with `P @ n - d > 0.5` in another colour: if they are the anchor
     alone, drop them all; if a feature of the part sticks out of that face too (a boss, a
     cable gland), limit the mask to a box around the anchor. Write a PLY pass with
     `clean.read_ply` and `clean.write_ply(dst, head, V, keep, F)`, which keeps the
     triangles whose three corners stay, so a fused session still meshes; another format
     with `pcv.write_ply`. On a power supply case with the anchor on opposite faces in its
     two sessions this dropped 1.58 M points of 8.8 M and of 9.3 M; the patch under the
     anchor's foot that each session never saw is covered by the other in the merge, and
     the second session's pose changed by under 0.001 mm.
2. **Register.** `pcl align OUT 1.asc 2.asc 3.asc 4.asc`
   - Passes from one scanner project usually share a coordinate system to a few mm
     (check: equal bboxes). Then ICP from identity is enough. Passes with
     unrelated frames (separate projects, the part flipped and re-zeroed):
     add `--global 1` (FPFH features + RANSAC, candidate poses refined by ICP; below).
   - **Two sides of a part (flipped between passes) overlap little — often 8–15 %.**
     ICP is then weakly constrained and drifts (0.77 mm in one round on a snap-fit case
     half), worse if a loose part moved between passes. If the scanner aligned the
     sides by its markers (equal bboxes), `--keep 1` keeps that alignment; compare
     both with `pcl dist` (more matched points at the same p50 wins). The report
     flags pairs under 15 % overlap.
   - **Bboxes that differ by centimetres mean separate frames: use `--global 1`.**
     ICP from identity lands in a false minimum that looks fine by rmse: on the
     front half of a snap-fit case it gave 11–13 % overlap and p50 0.065 mm, while FPFH+RANSAC
     gave 70–74 % overlap and p50 0.024 mm. Low overlap after plain ICP is the
     tell; try `--global 1` before `--keep 1`.
   - **How `--global 1` picks a pose.** It starts coarse: a voxel that leaves about 3000
     points in the larger scan, FPFH features, RANSAC. The 5 best RANSAC poses that lie at
     least 10 voxels apart (RMS over the scan) are each refined with the same multiscale
     ICP as the rest of `align`, on the full 0.25 mm clouds. After each coarse ICP stage a
     pose drops out when it reaches a pose another one reached after the same stage and
     went on from (followed once, not twice), when its fitness is under 0.3 of the best
     one, or when its rmse is over 2.5× the best. Levels only add poses: the winner is the lowest final rmse among all poses
     refined so far, at any level. A level is unresolved when RANSAC found no pose, when
     under 22 % of the winner's points found a surface, or when a different pose comes
     within 1.2× of its rmse — a cylinder end for end, a square box turned 90°. Then the
     next level doubles the points, down to `--voxel` (default 1 mm). An unresolved level
     that found no pose the earlier levels had not (all its poses within 1 mm of ones
     already refined) ends the search too: more points would not change the choice. The
     result is the same for any thread count. The log of a rounded square box:

         global probe: 657 pts at 4 mm, ICP pyramid 0.1s
         global level 1: voxel 1.87 mm, 2813 / 2787 pts, 385 correspondences, 5 poses, ransac 0.1s, icp 1.4s
           pose 0: 18 inliers -> fitness 0.392 rmse 0.2265 mm (36 it)  <- pick
           pose 1: 13 inliers -> fitness 0.406 rmse 0.2454 mm (40 it), 57.69 mm from pick
           ...
           pose 4: 8 inliers -> fitness 0.038 rmse 1.9615 mm (2 it), stopped at voxel 2.00, 88.06 mm from pick
           pick so far: level 1 pose 0 fitness 0.392 rmse 0.2265 mm, runner-up level 1 pose 1 rmse 0.2454 mm, 57.69 mm away
           unresolved (runner-up within 1.2x of its rmse) -> next level
         global level 2: voxel 1.32 mm, 5473 / 5406 pts, 744 correspondences, 5 poses, ransac 0.1s, icp 0.3s
           pose 0: 17 inliers -> fitness 0.392 rmse 0.2265 mm (36 it), same as level 1 pose 0, 44.91 mm from pick
           pose 1: 13 inliers -> fitness 0.888 rmse 1.5634 mm (40 it), stopped at voxel 2.00, 43.43 mm from pick
           pose 2: 15 inliers -> fitness 0.316 rmse 0.0425 mm (40 it)  <- pick
           ...
           pick so far: level 2 pose 2 fitness 0.316 rmse 0.0425 mm, runner-up level 1 pose 0 rmse 0.2265 mm, 44.91 mm away
         global: level 2, voxel 1.32 mm, 5473 / 5406 pts, pick level 2 pose 2 fitness 0.316 rmse 0.0425 mm, 15 inliers of 744 correspondences, 2.0s

     `stopped at voxel` — dropped after that ICP stage, its numbers are from there;
     `same as level L pose P` — reached a pose already refined, not refined again;
     `pick so far` — the winner over all levels up to this one;
     `unresolved (...) -> next level` — the level did not decide; `... -> stop` — it did
     not decide and found nothing new, so the search ends there. Level 1 here picked a
     wrong turn of the box, but another turn came within 1.2× of its rmse; level 2 found
     the right one at a fifth of that rmse.
   - **`WARNING <scan>:` lines** open `report.txt` (and appear in the log). *Ambiguous
     down to voxel 1.00 mm* or *ambiguous at voxel N mm, which found no pose the coarser
     levels had not*: two different poses fit about equally; the lower rmse is
     used — look at the merge coloured by scan and decide on a chiral feature, as for a
     near-symmetric part above. *Only N % of its points found a surface on the
     reference* (under 22 %): the scan probably shows a different object or shares no
     surface with the reference, and its place in `merged.ply` is not to be trusted. When
     several scans get it, the reference may be the odd one out: try another `--ref` or
     align a subset of the scans. Correctly registered Creality Scan sessions reached
     26–96 %, and two sides of a flipped part (8–15 % overlap, above) fall under the line
     too: check such a scan with sections against the others before dropping it. The
     line does not catch a small scan of another object laid onto a large reference with
     a table or clutter in it: such a scan finds 20–45 % somewhere on it.
   - **Creality Scan sessions the clouds do not register** (`WARNING` lines, sheet.png
     wrong) are registered by their markers: export wrote `<project>_s<i>_markers.txt`
     next to each session of a project with two or more. `python <skill>/scripts/markers.py
     align OUT/mk s0.ply s1.ply ...` (`--ref` as in align) leaves out the table's markers,
     finds groups of markers that sit alike in a session and the reference, takes the
     group whose pose lands most of the cloud on the reference and writes `T{i}.txt`
     (align's convention) and `report.txt`. Then `pcl apply s1.ply s1_m.ply --T
     OUT/mk/T1.txt` for each session and `pcl align OUT s0.ply s1_m.ply ... --keep 1` for
     sheet.png, judged as usual. On an egg the 18 markers on the part gave the library's
     own marker pose to 0.0001 mm, fit 81 %. Markers only on anchors that stayed while the
     part was turned give the anchors' pose, not the part's: on a cylinder and a power
     supply the anchors' group fit 29.5 % and 33 %, and sheet.png showed two copies of the
     part; so a group under 50 % is not taken. Two sides of a part that overlap little fall
     under 50 % too (the right pose of the power supply: 37 %). Exit 2 refuses a session (no
     group, the best under 50 %, or two that fit alike): open its `OUT/mk/markers_s<i>.png`
     and the reference's (every marker numbered; grey the table's, green the group taken,
     orange other groups, red the rest). Orange markers on the part are a group found but
     not taken: name three of them, or any three stickers on the part seen in both, with
     `--pick i:a,b,c=x,y,z` (session i's ids = the reference's). With stickers only on
     anchors or the table, markers cannot register the part: stay with the clouds. Run
     markers.py on the exported files (the `_markers.txt` sit next to them); a pass with an
     anchor cut off keeps its frame, so the same `T{i}.txt` applies to it.
   - It registers every pass to `--ref` (default the first), then refines each pass
     against the UNION of all others for `--rounds` rounds, so the error is spread
     instead of piled on the pair that overlaps least.
   - Writes `T{i}.txt` (4×4, row-major, pass → ref frame), `aligned{i}.ply` (0.25 mm,
     tag = pass), `merged.ply` (the raw points without the covered edge bands (below),
     voxel-averaged at `--merge`, default 0.1 mm, tag = pass), `sheet.png` (one row per
     pass, alone in the ref frame, and a last row with the merge coloured by pass, from
     four views), `report.txt`.
   - **The merge leaves out each pass's edge band where another pass covers it.** A pass's
     last ~0.5 mm along its open edge sits off the surface: on Creality Scan sessions the
     p90 distance to the other pass peaks 0.1–0.3 mm from the edge at 4–6× its level
     inside and is down to 1.3–2× by 0.5–0.6 mm; averaged in, it leaves a step along the
     seam. A point within 0.5 mm of its pass's edge is dropped where another pass, at
     least as dense there, lies within 0.2 mm of it, facing the same way, farther from its
     own edge; the log counts the drops per pass.
   - Open `sheet.png` and look at it yourself before trusting the merge. `report.txt`
     cannot see a scan placed end for end on a symmetric part: on a cylinder the wrong
     pose scored p50 0.09 mm and more overlap than the right one. A rigid feature of the
     part must sit at the same place in every row; what was moved between passes — a
     marker anchor set on another face, a cable lying loose — sits differently by
     design and says nothing about the registration.
3. **Datum frame from planes.** `pcl planes merged.ply --json planes.json --out labels.ply`
   lists every plane patch: normal, offset, rms, centroid, in-plane extent.
   `pcv.plane_families` groups them; three families near 90° = a box-like part.
   `pcv.frame_from_axes(x, z, origin)` gives a right-handed world→part 4×4 (it
   refuses a mirror); write it with `np.savetxt("frame.txt", M)`. Origin on fitted
   faces — the mid-plane between two opposite outer faces, a datum face — never on the
   bounding box. `pcl down merged.ply part.ply --voxel 0 --sor 0 --T frame.txt`
   applies it.
   - **Crop the part.** Whatever stands on the part or hangs off it and is not the
     part — a marker anchor, a loose cable — is still in `part.ply`, and its faces end
     up among the planes and stretch every picture's colour range. In the part frame
     keep the box of the outer faces plus a margin (a numpy mask on `part.ply`), and add
     back by hand a named feature that sticks out of it (a cable gland). An anchor moved
     between passes shows up twice, on two faces: that is the anchor, not the
     registration. Re-run `planes` on the cropped cloud: normals read as ±X/±Y/±Z and
     offsets are the dimensions of walls square to the frame.
   - **A wall with draft is two planes.** A moulded case's side wall comes out as two
     patches tilted a few degrees either way (±2.7–3.2° on one case) that meet at the
     parting line; `plane_families` (8° tolerance) merges them, and
     the mid-offset of such a family is no real dimension (one case: 74.23 mm from the
     family, 75.00 at the parting line, 73.55 at the faces). Read such a dimension off
     sections at named heights and give the height with it.
4. **Prove the registration before using it.** Read `report.txt`: pairwise
   point-to-plane distance on the overlap, p50/p90. Then cut sections coloured by
   pass (`pcv.section_png(..., tag=T)`) across thin walls and corners, in the part
   frame: in the reference pass's frame an axis-aligned section crosses the part
   obliquely. One line per surface = good; two parallel lines of different colours = a
   pass is off, and its offset is readable straight off the grid. Do this at 2–3
   places, not one.
5. **Measure.** Pictures to find, numbers from fits:
   - `pcv.render(..., values=P[:,2])` — depth-coloured orthographic views
     (`view=(270, 90)` from +Z, `(270, -90)` from −Z, `(270, 0)` from −Y, `(0, 0)` from +X).
   - `pcv.section_png(path, P, axis, value, width, tag=T, box=..., pix=0.02)` —
     a slab of the cloud on a mm grid. The cloud has no "inside": a section shows
     only surfaces the scanner saw, which is exactly the honesty you want.
   - Heights / positions along a feature: percentile of the coordinate in small
     windows swept along it (p99.5 for a top, p0.5 for a bottom) — a sweep, never
     one window. Planes: `planes_f.json` offsets, with rms as the face's noise.
6. **Hand the hub a mesh.** `pcl mesh scan.stl s0.ply:T0.txt s1.ply:T1.txt --T frame.txt --voxel 0.3`
   takes the sessions as exported (STL or PLY meshes; a PLY needs its face list),
   transforms them into the part frame and decimates by vertex clustering — the
   `ref/scan.stl` that hammerola's `checklib.deviation` needs.
   Keep it under ~50 MB (`--voxel 0.4–0.5`, or only the cleanest passes).
   Offline, `pcl dist cloud.ply model_points.ply --out dev.ply` gives signed
   point-to-plane deviation per point (tag = µm) without any mesh.

Then model per hammerola `references/scan.md`: class and tolerance, inventory, the
one question, the deviation loop.

## What goes wrong with scans of real parts

- **Two specimens of one part are two parts.** Register them for comparison only
  through faces that cannot move (the outer shell), never through a loose piece, and
  build each frame from its own planes. Try both orientations of a near-symmetric
  part and decide on a chiral feature, not on ICP fitness alone.
- **A matte spray (primer, chalk spray) is worth it**: plane rms fell from
  0.03–0.07 mm on black glossy PS to 0.009–0.024 mm primed. A light coat adds
  ~0.01–0.03 mm per face; note it, it is under the tolerance of a moulding.

- **Thin walls pull scans together.** The nearest point to an outer-wall point is
  often the inner face 0.8 mm away. ICP here only pairs points whose normals agree
  (dot ≥ 0.7); plain nearest-neighbour ICP collapses walls. Same rule for any
  deviation you compute yourself.
- **Inner faces of thin walls and deep pockets are mostly missing.** A wall
  thickness off a scan is usually one face fitted + the other guessed. Say so and
  ask for a caliper reading (below).
- **Marker stickers** leave round holes 3–6 mm across, or discs proud by the sticker
  thickness, on flat faces. They are not features. Fill them as the surrounding
  face. Ask if unsure whether a round spot is a marker or a dimple.
- **Dark and glossy plastic** scans noisy (plane rms 0.07 mm vs 0.025 on matte);
  the pass that saw a face most squarely is the clean one — `aligned{i}.ply` shows
  which. Average, do not pick, unless one pass is visibly worse there.
- **A fused mesh may round edges and drop sub-mm detail**: check one sharp edge
  against the raw cloud before trusting it (Creality's per-session Fused.ply passed
  that check, see above). Do not smooth the cloud before measuring; noise
  averages out in a fit, an edge smoothed away does not come back.
- **The scanner's own mesh export may be skin + cap** — see the `scan-to-cad` skill.

## Asking the owner: photos and measurements

They hold the part; you hold a cloud with holes in it. Ask instead of guessing,
whenever a number matters and the scan cannot settle it to the tolerance:
a wall's thickness, the inside of a pocket, the far side of a boss, whether a
round spot is a hole, a dimple or a marker, through or blind.

**First try to settle it yourself.** Cluster the cloud's points by position along the
wall normal in thin windows at several heights and positions (`P[:, axis]` sorted, split
on gaps > 0.25 mm, each cluster's mean normal tells which side it faces). Two clusters
with opposite normals ARE the wall: thickness read, no question needed. Ask only for
what has one face or none on the scan.

**A distance request is a measure sheet, never a bare arrow on an overview.** On an
overview "the wall" can be the wall, its outer rib, or wall + flange — the owner has to
guess which two faces you mean (it happened: "B1/B2 — непонятно, какие точки").

```python
pcv.measure_sheet(out, P, N, axis=0, value=x, box=(y0, y1, z0, z1), tag=T,
                  items=[("B", (x, ya, z), (x, yb, z)), ("?", (x, y, z), None)],
                  title="what and why, in the owner's words")
```

draws the section with the two points of each item, and the whole part from two angles
with the section plane and the same items, so the place is found on the real part.
Under it, one line per label: from which face to which, with what tool, how many times.
Check the jaws can reach: a wall under an overhanging lip cannot be calipered.

**A photo request is a photo sheet**: `pcv.photo_sheet(out, P, N, view=(azim, elev),
region=(x0, x1, y0, y1, z0, z1), label="F", title=...)` renders the part from the
camera direction you want and frames what to photograph.

**A reading that disagrees with the scan is first an address problem.** Before
doubting the scan's scale, sweep the same dimension over every place the owner could
have measured it (heights, sides, flanges) and find where the scan gives their
number. (Length: 88.9 between the main end faces, 89.65 by caliper, 89.63–89.77 on the
scan at the height the jaws actually sat — the scale was fine, the address was not.)
A real scale error shows the same ratio on two independent dimensions.

Photos: name the view and what it is for ("чтобы понять, сквозное ли отверстие"). Do
not tell the owner the scan's number before they measure — it biases the reading;
compare afterwards and quote both.

Show the picture in the chat (`hqc_attach` in hqc sessions, or whatever your client uses to show an image) — a path alone is not enough.
Readings go into `ref/measurements.md` as `caliper` lines, beside the scan's value
for the same place; where they disagree by more than the tolerance, the caliper
wins and the line says why.

## Files a job leaves

```
work/align/T*.txt, report.txt   registration, per pass
work/align/merged.ply           all passes, 0.1 mm, tag = pass
work/align/sheet.png            each pass and the merge, four views: look before trusting it
work/T_frame.txt                world -> part frame (det +1), from planes listed in measurements.md
work/part.ply                   merged cloud in the part frame
work/planes_f.json              planes in the part frame: the dimension list
```
