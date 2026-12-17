//! pcl — fast point-cloud tool for scan-to-CAD work. See ../SKILL.md.
mod fpfh;
mod geom;
mod grid;
mod io;
mod planes;
mod sheet;
mod trim;

use anyhow::{bail, Context, Result};
use geom::*;
use io::*;
use rayon::prelude::*;
use std::collections::HashMap;
use std::time::Instant;

const HELP: &str = "pcl <command> [args] [--flag value]

  info   FILE...                       count, bbox, normals, mean spacing
  down   IN OUT [--voxel 0.2] [--sor 1] [--normals 0|K] [--T m.txt]
                                       voxel-average, outlier removal, PCA normals, transform
  apply  IN OUT --T m.txt              transform a cloud
  reg    SRC TGT [--global 1] [--voxel 1.0] [--fine 0.25] [--T init.txt] [--out T.txt]
                                       register SRC onto TGT (FPFH+RANSAC, then multiscale ICP)
  align  OUTDIR FILE... [--global 0] [--keep 0] [--fine 0.25] [--rounds 3] [--merge 0.1] [--ref 0]
                                       register N scans of one object into the frame of scan REF,
                                       refine each against the union of the others, merge without
                                       each scan's edge band where another covers it, sheet.png
  dist   A B [--max 2] [--out A_dev.ply]
                                       A->B signed point-to-plane distance stats, deviation as tag (um)
  mesh   OUT.stl MESH.stl|.ply[:T.txt]... [--voxel 0.25] [--T frame.txt]
                                       transform scan meshes (each by its own T, then all by --T), merge,
                                       decimate by vertex clustering -> one binary STL for deviation maps
  planes IN [--voxel 0.3] [--eps 0.2] [--angle 12] [--min 400] [--max 60] [--out labels.ply] [--json planes.json]
                                       sequential RANSAC + connectivity: planes with extents, labelled cloud

Files: .asc/.xyz/.txt/.pts (x y z [nx ny nz]), .stl, .ply. Output is binary PLY.";

struct Args {
    pos: Vec<String>,
    kv: HashMap<String, String>,
}
impl Args {
    fn parse() -> Args {
        let mut pos = vec![];
        let mut kv = HashMap::new();
        let a: Vec<String> = std::env::args().skip(1).collect();
        let mut i = 0;
        while i < a.len() {
            if let Some(k) = a[i].strip_prefix("--") {
                kv.insert(k.to_string(), a.get(i + 1).cloned().unwrap_or_default());
                i += 2;
            } else {
                pos.push(a[i].clone());
                i += 1;
            }
        }
        Args { pos, kv }
    }
    fn f(&self, k: &str, d: f32) -> f32 {
        self.kv.get(k).and_then(|v| v.parse().ok()).unwrap_or(d)
    }
    fn u(&self, k: &str, d: usize) -> usize {
        self.kv.get(k).and_then(|v| v.parse().ok()).unwrap_or(d)
    }
    fn s(&self, k: &str) -> Option<&str> {
        self.kv.get(k).map(|s| s.as_str())
    }
}

fn load(path: &str) -> Result<Cloud> {
    let t = Instant::now();
    let c = read_any(path)?;
    eprintln!("  read {path}: {} pts{} in {:.2}s", c.len(), if c.has_normals() { " +normals" } else { "" }, t.elapsed().as_secs_f32());
    Ok(c)
}

/// a registration-ready cloud: voxel-averaged, outliers gone, PCA normals oriented by the scanner's
pub fn prep(c: &Cloud, v: f32) -> Cloud {
    let mut d = voxel_down(c, v);
    d = sor(&d, 12, 2.5, v * 8.0);
    pca_normals(&mut d, 16, v * 6.0);
    d
}

fn mean_spacing(c: &Cloud) -> f32 {
    let step = (c.len() / 20000).max(1);
    let (lo, hi) = c.bbox();
    let diag = ((hi[0] - lo[0]).powi(2) + (hi[1] - lo[1]).powi(2) + (hi[2] - lo[2]).powi(2)).sqrt();
    let g = grid::Grid::new(&c.p, diag / 200.0);
    let idx: Vec<usize> = (0..c.len()).step_by(step).collect();
    let mut ds: Vec<f32> = idx
        .par_iter()
        .map_init(Vec::new, |b, &i| {
            g.knn(&c.p[i], 2, diag / 50.0, b);
            if b.len() == 2 { b[1].1.sqrt() } else { f32::NAN }
        })
        .filter(|x| x.is_finite())
        .collect();
    ds.sort_by(|a, b| a.partial_cmp(b).unwrap());
    ds.get(ds.len() / 2).copied().unwrap_or(f32::NAN)
}

/// The stages of multiscale ICP: both clouds prepped at coarse, coarse/2, ... above `fine`,
/// then the clouds as given (already prepared at `fine`). Built once, it serves any number
/// of starting poses.
struct Pyramid<'a> {
    src: &'a Cloud,
    tgt: &'a Cloud,
    /// (voxel, src, tgt); None: the clouds as given
    stages: Vec<(f32, Option<(Cloud, Cloud)>)>,
}

impl<'a> Pyramid<'a> {
    fn new(src: &'a Cloud, tgt: &'a Cloud, fine: f32, coarse: f32) -> Pyramid<'a> {
        let mut stages = vec![];
        let mut v = coarse.max(fine);
        loop {
            let last = v <= fine * 1.01;
            stages.push((v, if last { None } else { Some((prep(src, v), prep(tgt, v))) }));
            if last {
                return Pyramid { src, tgt, stages };
            }
            v = (v / 2.0).max(fine);
        }
    }

    /// multiscale ICP: coarse stages pull in, fine stages settle.
    fn icp(&self, init: Mat4, verbose: bool) -> IcpResult {
        let mut t = init;
        let mut out = None;
        for (v, c) in &self.stages {
            let (s, g) = match c {
                Some((s, g)) => (s, g),
                None => (self.src, self.tgt),
            };
            let r = icp(s, g, t, v * 3.0, 40, 0.7);
            if verbose {
                eprintln!("    icp voxel {v:.3}: fitness {:.3} rmse {:.4} mm ({} it)", r.fitness, r.rmse, r.iters);
            }
            t = r.t;
            out = Some(r);
        }
        out.expect("a pyramid has at least one stage")
    }

    /// Multiscale ICP from several starting poses, stage by stage, each start on a new track
    /// appended to `tracks` (which holds the tracks of earlier calls). After each stage but the
    /// last, a track that has come within `same` mm (RMS by `gap`) of the pose an earlier track
    /// had after the same stage, where that track went on to the next stage, joins it and
    /// stops: both lead to one minimum, followed once. A track stops too when its fitness is
    /// under `floor` × the best of this call's tracks, or its rmse is over `worse` × the lowest
    /// among those above the floor. Returns each start's track.
    fn icp_many(&self, starts: &[Mat4], label: &[String], floor: f64, worse: f64, gap: &PoseGap, same: f64, tracks: &mut Vec<Track>) -> Vec<usize> {
        let first = tracks.len();
        for (t, l) in starts.iter().zip(label) {
            tracks.push(Track { label: l.clone(), poses: vec![], last: IcpResult { t: *t, fitness: 0.0, rmse: 0.0, iters: 0 }, voxel: 0.0, into: None, inliers: 0, corr: 0 });
        }
        let mut live: Vec<usize> = (first..tracks.len()).collect();
        for (k, (v, c)) in self.stages.iter().enumerate() {
            let (s, g) = match c {
                Some((s, g)) => (s, g),
                None => (self.src, self.tgt),
            };
            for &i in &live {
                let r = icp(s, g, tracks[i].last.t, v * 3.0, 40, 0.7);
                tracks[i].poses.push(r.t);
                tracks[i].last = r;
                tracks[i].voxel = *v;
            }
            if k + 1 == self.stages.len() {
                break;
            }
            let fmax = live.iter().map(|&i| tracks[i].last.fitness).fold(0.0, f64::max);
            let fit: Vec<usize> = live.iter().copied().filter(|&i| tracks[i].last.fitness >= floor * fmax).collect();
            let rbest = fit.iter().map(|&i| tracks[i].last.rmse).fold(f64::MAX, f64::min);
            let mut next: Vec<usize> = vec![];
            for &i in &live {
                let p = tracks[i].poses[k];
                let went_on = |j: usize| if j >= first { next.contains(&j) } else { tracks[j].poses.len() > k + 1 };
                if let Some(j) = (0..i).find(|&j| went_on(j) && gap.rms(&tracks[j].poses[k], &p) <= same) {
                    tracks[i].into = Some(j);
                } else if fit.contains(&i) && tracks[i].last.rmse <= worse * rbest {
                    next.push(i);
                }
            }
            live = next;
        }
        (first..tracks.len()).collect()
    }
}

/// One starting pose's way through the ICP stages: the pose after each stage it ran, the
/// result of the last one, the track it joined, if it stopped by reaching another's pose, and
/// its RANSAC inliers out of the level's correspondences.
struct Track {
    label: String,
    poses: Vec<Mat4>,
    last: IcpResult,
    voxel: f32,
    into: Option<usize>,
    inliers: usize,
    corr: usize,
}

/// the track a track ends in, following joins
fn root(tracks: &[Track], mut i: usize) -> usize {
    while let Some(j) = tracks[i].into {
        i = j;
    }
    i
}

fn icp_multiscale(src: &Cloud, tgt: &Cloud, init: Mat4, fine: f32, coarse: f32, verbose: bool) -> IcpResult {
    Pyramid::new(src, tgt, fine, coarse).icp(init, verbose)
}

fn signed_p2p(s: &Cloud, t: &Cloud, maxd: f32, min_dot: f32) -> Vec<f32> {
    let g = grid::Grid::new(&t.p, maxd);
    s.p.par_iter()
        .zip(s.n.par_iter())
        .map(|(p, n)| match g.nearest_compatible(p, n, &t.n, maxd, min_dot) {
            Some((j, _)) => {
                let q = t.p[j as usize];
                let m = t.n[j as usize];
                (p[0] - q[0]) * m[0] + (p[1] - q[1]) * m[1] + (p[2] - q[2]) * m[2]
            }
            None => f32::NAN,
        })
        .collect()
}

fn pct(d: &[f32]) -> (Vec<f32>, f32) {
    let mut ab: Vec<f32> = d.iter().filter(|x| x.is_finite()).map(|x| x.abs()).collect();
    ab.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let frac = ab.len() as f32 / d.len().max(1) as f32;
    (ab, frac)
}
fn q(ab: &[f32], x: f32) -> f32 {
    ab.get(((ab.len() as f32 - 1.0) * x) as usize).copied().unwrap_or(f32::NAN)
}

fn main() -> Result<()> {
    let a = Args::parse();
    if a.pos.is_empty() {
        println!("{HELP}");
        return Ok(());
    }
    let t0 = Instant::now();
    match a.pos[0].as_str() {
        "info" => {
            for f in &a.pos[1..] {
                let c = load(f)?;
                let (lo, hi) = c.bbox();
                println!(
                    "{f}: {} pts, normals {}, bbox [{:.2} {:.2} {:.2}]..[{:.2} {:.2} {:.2}] size [{:.2} {:.2} {:.2}], spacing {:.3} mm",
                    c.len(), c.has_normals(), lo[0], lo[1], lo[2], hi[0], hi[1], hi[2],
                    hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], mean_spacing(&c)
                );
            }
        }
        "down" => {
            let mut c = load(&a.pos[1])?;
            if let Some(m) = a.s("T") {
                transform(&mut c, &read_mat(m)?);
            }
            let v = a.f("voxel", 0.2);
            let mut d = if v > 0.0 { voxel_down(&c, v) } else { c };
            if a.u("sor", 1) > 0 {
                let n0 = d.len();
                d = sor(&d, 12, 2.5, v.max(0.05) * 8.0);
                eprintln!("  sor removed {}", n0 - d.len());
            }
            let k = a.u("normals", if d.has_normals() { 0 } else { 16 });
            if k > 0 {
                pca_normals(&mut d, k, v.max(0.05) * 6.0);
            }
            write_ply(&a.pos[2], &d)?;
            println!("{} -> {} pts", a.pos[2], d.len());
        }
        "apply" => {
            let mut c = load(&a.pos[1])?;
            transform(&mut c, &read_mat(a.s("T").unwrap_or("T.txt"))?);
            write_ply(&a.pos[2], &c)?;
        }
        "reg" => {
            let src = load(&a.pos[1])?;
            let tgt = load(&a.pos[2])?;
            let fine = a.f("fine", 0.25);
            let (ps, pt) = (prep(&src, fine), prep(&tgt, fine));
            let r = if a.u("global", 0) > 0 {
                let (r, warnings) = global_init(&src, &tgt, &ps, &pt, fine, a.f("coarse", 2.0), a.f("voxel", 1.0));
                for w in &warnings {
                    eprintln!("  WARNING {}: {w}", a.pos[1]);
                }
                r
            } else {
                let init = match a.s("T") {
                    Some(p) => read_mat(p)?,
                    None => identity(),
                };
                icp_multiscale(&ps, &pt, init, fine, a.f("coarse", 2.0), true)
            };
            println!("fitness {:.4} rmse {:.4}\n{}", r.fitness, r.rmse, mat_str(&r.t));
            std::fs::write(a.s("out").unwrap_or("T.txt"), mat_str(&r.t))?;
        }
        "align" => align(&a)?,
        "dist" => {
            let mut s = load(&a.pos[1])?;
            let mut t = load(&a.pos[2])?;
            let maxd = a.f("max", 2.0);
            if !s.has_normals() {
                pca_normals(&mut s, 16, 2.0);
            }
            if !t.has_normals() {
                pca_normals(&mut t, 16, 2.0);
            }
            let d = signed_p2p(&s, &t, maxd, 0.5);
            let (ab, frac) = pct(&d);
            println!(
                "matched {:.1}% within {maxd} mm; |point-to-plane| p50 {:.3} p75 {:.3} p90 {:.3} p95 {:.3} mm",
                100.0 * frac, q(&ab, 0.5), q(&ab, 0.75), q(&ab, 0.9), q(&ab, 0.95)
            );
            if let Some(o) = a.s("out") {
                let mut s2 = s.clone();
                s2.tag = d.iter().map(|x| if x.is_finite() { (x * 1000.0) as i32 } else { i32::MIN }).collect();
                write_ply(o, &s2)?;
            }
        }
        "mesh" => mesh(&a)?,
        "planes" => planes::run(&a.pos[1], a.f("voxel", 0.3), a.f("eps", 0.2), a.f("angle", 12.0), a.u("min", 400), a.u("max", 60), a.s("out"), a.s("json"))?,
        c => bail!("unknown command {c}\n{HELP}"),
    }
    eprintln!("done in {:.2}s", t0.elapsed().as_secs_f32());
    Ok(())
}

/// Global registration (`--global 1`): points per cloud on the first level
const GLOBAL_N0: f32 = 3000.0;
/// RANSAC poses refined per level
const GLOBAL_K: usize = 5;
/// RANSAC iterations per level
const GLOBAL_ITERS: usize = 200_000;
/// RANSAC poses closer than this many level voxels (RMS over the cloud, `PoseGap`) count as one
const RANSAC_SEP: f64 = 10.0;
/// refined poses closer than this many mm (RMS) are one pose
const SAME_POSE: f64 = 1.0;
/// a pose whose fitness is under this × the best one's cannot win and stops after a coarse ICP stage
const FIT_FLOOR: f64 = 0.3;
/// after a coarse ICP stage, a pose whose rmse is over this × the best one's stops
const WORSE: f64 = 2.5;
/// a distinct runner-up whose rmse is under this × the winner's makes the level ambiguous
const CLOSE: f64 = 1.2;
/// a winner whose fitness is under this gets the no-match warning
const MIN_OVERLAP: f64 = 0.22;

/// Global registration, coarse to fine. A level preps both raw clouds at the voxel that leaves
/// about `n` points in the larger one (starting from GLOBAL_N0, estimated from one probe at
/// 4 × `vmin`), matches FPFH features (radius 5 voxels), keeps the GLOBAL_K best distinct RANSAC
/// poses (inlier distance 1.5 voxels) and refines each with multiscale ICP on `pre_s`/`pre_t`,
/// the clouds prepared at `fine`; a pose that reaches one already refined, at this level or an
/// earlier one, is not refined again. Levels only add poses: the winner is chosen among all
/// fully refined poses so far (`pick`). The next level doubles `n`, down to `vmin`, while the
/// level is unresolved: RANSAC found no pose, the winner's fitness is under MIN_OVERLAP, or a
/// distinct runner-up comes within CLOSE of its rmse (ambiguous). An unresolved level whose
/// refined poses all lie within SAME_POSE of poses refined before it ends the search as well.
/// Returns the winner's ICP result (nothing more to refine) and warnings: still ambiguous
/// where the search ended, or the winner's fitness under MIN_OVERLAP.
fn global_init(src: &Cloud, tgt: &Cloud, pre_s: &Cloud, pre_t: &Cloud, fine: f32, coarse: f32, vmin: f32) -> (IcpResult, Vec<String>) {
    let t0 = Instant::now();
    let pyr = Pyramid::new(pre_s, pre_t, fine, coarse);
    let stages = pyr.stages.len();
    let gap = PoseGap::new(&pre_s.p);
    // probe: points per cloud scale as 1/voxel²
    let vp = 4.0 * vmin;
    let np = voxel_down(src, vp).len().max(voxel_down(tgt, vp).len()) as f32;
    eprintln!("    global probe: {np} pts at {vp} mm, ICP pyramid {:.1}s", t0.elapsed().as_secs_f32());
    let mut n = GLOBAL_N0;
    let mut tracks: Vec<Track> = vec![];
    let mut level = 0;
    let (v, npts) = loop {
        level += 1;
        let tl = Instant::now();
        let mut v = vp * (np / n).sqrt();
        if v < vmin * 1.25 {
            v = vmin;
        }
        let last = v <= vmin;
        let s = prep(src, v);
        let g = prep(tgt, v);
        let fs = fpfh::fpfh(&s, v * 5.0);
        let ft = fpfh::fpfh(&g, v * 5.0);
        let corr = fpfh::matches(&fs, &ft);
        let mut cands = fpfh::ransac(&s, &g, &corr, v * 1.5, GLOBAL_ITERS, GLOBAL_K, &gap, RANSAC_SEP * v as f64);
        let tr = tl.elapsed().as_secs_f32();
        let head = format!("    global level {level}: voxel {v:.2} mm, {} / {} pts, {} correspondences", s.len(), g.len(), corr.len());
        if cands.is_empty() {
            if !last {
                eprintln!("{head}, no RANSAC pose -> next level");
                n *= 2.0;
                continue;
            }
            if pick(&tracks, stages, &gap).is_some() {
                eprintln!("{head}, no RANSAC pose");
                break (v, (s.len(), g.len()));
            }
            cands.push(fpfh::Cand { t: identity(), inliers: 0 });
        }
        let starts: Vec<Mat4> = cands.iter().map(|c| c.t).collect();
        let labels: Vec<String> = (0..cands.len()).map(|i| format!("level {level} pose {i}")).collect();
        let earlier = tracks.len();
        let ids = pyr.icp_many(&starts, &labels, FIT_FLOOR, WORSE, &gap, SAME_POSE, &mut tracks);
        for (&i, c) in ids.iter().zip(&cands) {
            tracks[i].inliers = c.inliers;
            tracks[i].corr = corr.len();
        }
        let ends: Vec<usize> = ids.iter().map(|&i| root(&tracks, i)).collect();
        let (best, rival) = pick(&tracks, stages, &gap).expect("a refined level leaves at least one track at the last stage");
        let b = &tracks[best].last;
        let ambiguous = rival.is_some_and(|r| tracks[r].last.rmse < CLOSE * b.rmse);
        let weak = b.fitness < MIN_OVERLAP;
        // a pose is new when no track refined before this level ended within SAME_POSE of it
        let found: Vec<usize> = (0..earlier).filter(|&j| tracks[j].poses.len() == stages).collect();
        let new_pose = ends.iter().any(|&e| e >= earlier && tracks[e].poses.len() == stages && found.iter().all(|&j| gap.rms(&tracks[j].last.t, &tracks[e].last.t) > SAME_POSE));
        let stale = level > 1 && !new_pose;
        eprintln!("{head}, {} poses, ransac {tr:.1}s, icp {:.1}s", cands.len(), tl.elapsed().as_secs_f32() - tr);
        for (i, c) in cands.iter().enumerate() {
            let (e, r) = (ends[i], &tracks[ends[i]].last);
            let same = if e != ids[i] { format!(", same as {}", tracks[e].label) } else { String::new() };
            let tag = if e == best {
                "  <- pick".to_string()
            } else if tracks[e].poses.len() < stages {
                format!(", stopped at voxel {:.2}, {:.2} mm from pick", tracks[e].voxel, gap.rms(&r.t, &b.t))
            } else {
                format!(", {:.2} mm from pick", gap.rms(&r.t, &b.t))
            };
            eprintln!("      pose {i}: {} inliers -> fitness {:.3} rmse {:.4} mm ({} it){same}{tag}", c.inliers, r.fitness, r.rmse, r.iters);
        }
        let runner = rival.map(|r| format!(", runner-up {} rmse {:.4} mm, {:.2} mm away", tracks[r].label, tracks[r].last.rmse, gap.rms(&tracks[r].last.t, &b.t))).unwrap_or_default();
        eprintln!("      pick so far: {} fitness {:.3} rmse {:.4} mm{runner}", tracks[best].label, b.fitness, b.rmse);
        if !(ambiguous || weak) || last {
            break (v, (s.len(), g.len()));
        }
        let why = if ambiguous { format!("runner-up within {CLOSE}x of its rmse") } else { format!("fitness under {MIN_OVERLAP}") };
        if stale {
            eprintln!("      unresolved ({why}), but no pose the earlier levels had not -> stop");
            break (v, (s.len(), g.len()));
        }
        eprintln!("      unresolved ({why}) -> next level");
        n *= 2.0;
    };
    let (best, rival) = pick(&tracks, stages, &gap).expect("the search ends with at least one refined track");
    let b = &tracks[best];
    eprintln!(
        "    global: level {level}, voxel {v:.2} mm, {} / {} pts, pick {} fitness {:.3} rmse {:.4} mm, {} inliers of {} correspondences, {:.1}s",
        npts.0, npts.1, b.label, b.last.fitness, b.last.rmse, b.inliers, b.corr, t0.elapsed().as_secs_f32()
    );
    let mut warnings = vec![];
    if let Some(r) = rival.filter(|&r| tracks[r].last.rmse < CLOSE * b.last.rmse) {
        let at = if v <= vmin { format!("down to voxel {v:.2} mm") } else { format!("at voxel {v:.2} mm, which found no pose the coarser levels had not") };
        let o = &tracks[r];
        warnings.push(format!(
            "global registration ambiguous {at}: {} and {}, {:.1} mm apart, fit about equally (rmse {:.4} vs {:.4} mm, fitness {:.3} vs {:.3}); the lower rmse is used, check the merge coloured by scan",
            b.label, o.label, gap.rms(&o.last.t, &b.last.t), b.last.rmse, o.last.rmse, b.last.fitness, o.last.fitness
        ));
    }
    if b.last.fitness < MIN_OVERLAP {
        warnings.push(format!(
            "only {:.0}% of its points found a surface on the reference after global registration (under {:.0}%): probably a different object, or no surface shared with the reference; do not trust it in merged.ply. If the reference is the odd one out, try another --ref or align a subset of the scans",
            100.0 * b.last.fitness, 100.0 * MIN_OVERLAP
        ));
    }
    (b.last.clone(), warnings)
}

/// The winner among the tracks that ran every ICP stage: lowest rmse among those whose fitness
/// is at least FIT_FLOOR of the best one's (ties by index), and the best of the others that is
/// more than SAME_POSE away from it, if any.
fn pick(tracks: &[Track], stages: usize, gap: &PoseGap) -> Option<(usize, Option<usize>)> {
    let done: Vec<usize> = (0..tracks.len()).filter(|&j| tracks[j].poses.len() == stages).collect();
    let fmax = done.iter().map(|&j| tracks[j].last.fitness).fold(0.0, f64::max);
    let mut order: Vec<usize> = done.into_iter().filter(|&j| tracks[j].last.fitness >= FIT_FLOOR * fmax).collect();
    order.sort_by(|&a, &b| tracks[a].last.rmse.total_cmp(&tracks[b].last.rmse).then(a.cmp(&b)));
    let best = *order.first()?;
    let rival = order.iter().copied().find(|&j| gap.rms(&tracks[j].last.t, &tracks[best].last.t) > SAME_POSE);
    Some((best, rival))
}

fn align(a: &Args) -> Result<()> {
    let out = &a.pos[1];
    std::fs::create_dir_all(out)?;
    let files = &a.pos[2..];
    if files.len() < 2 {
        bail!("align needs at least two scans");
    }
    let fine = a.f("fine", 0.25);
    let rounds = a.u("rounds", 3);
    let r0 = a.u("ref", 0);
    let raw: Vec<Cloud> = files.iter().map(|f| load(f)).collect::<Result<_>>()?;
    let pre: Vec<Cloud> = raw.iter().map(|c| prep(c, fine)).collect();
    for (f, c) in files.iter().zip(&pre) {
        eprintln!("  prepared {f}: {} pts at {fine} mm", c.len());
    }
    let mut ts: Vec<Mat4> = vec![identity(); files.len()];
    let keep = a.u("keep", 0) > 0; // trust the scanner's own (marker) alignment: no ICP at all
    let mut warnings = String::new();
    // 1) each scan onto the reference
    for i in 0..files.len() {
        if i == r0 || keep {
            continue;
        }
        eprintln!("  [{}] -> [{}]", files[i], files[r0]);
        ts[i] = if a.u("global", 0) > 0 {
            let (r, w) = global_init(&raw[i], &raw[r0], &pre[i], &pre[r0], fine, a.f("coarse", 2.0), a.f("voxel", 1.0));
            for w in w {
                let line = format!("WARNING {}: {w}\n", files[i]);
                eprint!("  {line}");
                warnings.push_str(&line);
            }
            r.t
        } else {
            icp_multiscale(&pre[i], &pre[r0], identity(), fine, a.f("coarse", 2.0), true).t
        };
    }
    // 2) each scan against the union of all the others: spreads the error instead of
    //    piling it on whichever pair happened to overlap least
    for round in 0..if keep { 0 } else { rounds } {
        let mut moved = 0.0f32;
        for i in 0..files.len() {
            if i == r0 {
                continue;
            }
            let mut others = Cloud::default();
            for j in 0..files.len() {
                if j != i {
                    let mut c = pre[j].clone();
                    transform(&mut c, &ts[j]);
                    others.append(&c);
                }
            }
            let mut others = voxel_down(&others, fine);
            pca_normals(&mut others, 16, fine * 6.0);
            let r = icp_multiscale(&pre[i], &others, ts[i], fine, fine * 2.0, false);
            let p = [50.0, 50.0, 50.0];
            let d = grid::d2(&apply(&r.t, p), &apply(&ts[i], p)).sqrt();
            moved = moved.max(d);
            eprintln!("  round {round} {}: fitness {:.3} rmse {:.4} mm, moved {:.4} mm", files[i], r.fitness, r.rmse, d);
            ts[i] = r.t;
        }
        if moved < 0.002 {
            break;
        }
    }
    // 3) pairwise agreement in the final frame
    let al: Vec<Cloud> = pre
        .iter()
        .zip(&ts)
        .map(|(c, t)| {
            let mut c = c.clone();
            transform(&mut c, t);
            c
        })
        .collect();
    let mut rep = warnings;
    rep.push_str("pairwise |point-to-plane| on overlap (normal-compatible, within 1 mm): p50 / p90 mm, overlap %\n");
    for i in 0..al.len() {
        for j in 0..al.len() {
            if i != j {
                let (ab, frac) = pct(&signed_p2p(&al[i], &al[j], 1.0, 0.7));
                rep.push_str(&format!("  {} -> {}: {:.3} / {:.3}, {:.0}%{}\n", files[i], files[j], q(&ab, 0.5), q(&ab, 0.9), 100.0 * frac,
                    if frac < 0.15 { "  <- LOW OVERLAP: ICP weakly constrained, compare with --keep 1" } else { "" }));
            }
        }
    }
    rep.push_str("sheet.png: one row per scan, alone in the reference frame, in its colour; the last row merged.ply coloured by scan.\n  The same four views and framing down each column: a feature must sit at the same place in every row\n");
    print!("{rep}");
    std::fs::write(format!("{out}/report.txt"), &rep)?;
    // 4) transforms, aligned clouds, merged cloud (tag = scan index) of the raw scans, each
    //    without the edge band another scan covers
    let mv = a.f("merge", 0.1);
    let mut placed = vec![];
    for (i, mut r) in raw.into_iter().enumerate() {
        std::fs::write(format!("{out}/T{i}.txt"), mat_str(&ts[i]))?;
        let mut c = al[i].clone();
        c.tag = vec![i as i32; c.len()];
        write_ply(&format!("{out}/aligned{i}.ply"), &c)?;
        transform(&mut r, &ts[i]);
        placed.push(r);
    }
    let (m, dropped, nraw, outliers) = trim::merge(&placed, mv);
    for (i, d) in dropped.iter().enumerate() {
        eprintln!("  {}: {d} of {} points within {} mm of its edge dropped where another scan covers them", files[i], placed[i].len(), trim::BAND);
    }
    eprintln!("  merged: {nraw} raw -> {} at {mv} mm, sor removed {outliers}", m.len());
    write_ply(&format!("{out}/merged.ply"), &m)?;
    sheet::write(&format!("{out}/sheet.png"), &placed, &m)?;
    println!("wrote {out}/T*.txt, aligned*.ply, merged.ply ({} pts), sheet.png, report.txt", m.len());
    Ok(())
}

fn mesh(a: &Args) -> Result<()> {
    use std::io::Write;
    let v = a.f("voxel", 0.25);
    let inv = 1.0 / v;
    let post = match a.s("T") { Some(p) => Some(read_mat(p)?), None => None };
    let mut tris: Vec<[[f32; 3]; 3]> = vec![];
    for spec in &a.pos[2..] {
        // FILE or FILE:T.txt (a drive letter's colon is not a separator)
        let (f, t) = match spec.rfind(':') {
            Some(k) if k > 1 => (&spec[..k], Some(&spec[k + 1..])),
            _ => (spec.as_str(), None),
        };
        let t0 = Instant::now();
        let (mut c, faces) = read_mesh(f).with_context(|| f.to_string())?;
        eprintln!("  read {f}: {} vertices, {} triangles in {:.2}s", c.len(), faces.len(), t0.elapsed().as_secs_f32());
        c.n.clear();
        if let Some(t) = t { transform(&mut c, &read_mat(t)?); }
        if let Some(m) = &post { transform(&mut c, m); }
        // cluster: vertex -> voxel id -> mean position
        let keys: Vec<u64> = c.p.par_iter().map(|p| grid::key3((p[0] * inv).floor() as i32, (p[1] * inv).floor() as i32, (p[2] * inv).floor() as i32)).collect();
        let mut sum: rustc_hash::FxHashMap<u64, ([f64; 3], u32)> = rustc_hash::FxHashMap::default();
        for (k, p) in keys.iter().zip(&c.p) {
            let e = sum.entry(*k).or_insert(([0.0; 3], 0));
            for i in 0..3 { e.0[i] += p[i] as f64; }
            e.1 += 1;
        }
        let mut seen: rustc_hash::FxHashSet<[u64; 3]> = rustc_hash::FxHashSet::default();
        let n0 = tris.len();
        for fc in &faces {
            if fc.iter().any(|&i| i as usize >= keys.len()) { bail!("{f}: face index out of range"); }
            let t = [keys[fc[0] as usize], keys[fc[1] as usize], keys[fc[2] as usize]];
            if t[0] == t[1] || t[1] == t[2] || t[0] == t[2] { continue; }
            let mut s = [t[0], t[1], t[2]];
            s.sort_unstable();
            if !seen.insert(s) { continue; }
            let m = |k: &u64| { let e = &sum[k]; let n = e.1 as f64; [(e.0[0] / n) as f32, (e.0[1] / n) as f32, (e.0[2] / n) as f32] };
            tris.push([m(&t[0]), m(&t[1]), m(&t[2])]);
        }
        eprintln!("  {f}: {} triangles -> {}", faces.len(), tris.len() - n0);
    }
    let mut w = std::io::BufWriter::new(std::fs::File::create(&a.pos[1])?);
    w.write_all(&[0u8; 80])?;
    w.write_all(&(tris.len() as u32).to_le_bytes())?;
    for t in &tris {
        let n = unit(cross(sub(t[1], t[0]), sub(t[2], t[0])));
        for x in n.iter().chain(t.iter().flatten()) { w.write_all(&x.to_le_bytes())?; }
        w.write_all(&[0, 0])?;
    }
    println!("{}: {} triangles", a.pos[1], tris.len());
    Ok(())
}
