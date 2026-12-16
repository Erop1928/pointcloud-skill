//! pcl — fast point-cloud tool for scan-to-CAD work. See ../SKILL.md.
mod fpfh;
mod geom;
mod grid;
mod io;
mod planes;

use anyhow::{bail, Result};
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
                                       refine each against the union of the others, merge
  dist   A B [--max 2] [--out A_dev.ply]
                                       A->B signed point-to-plane distance stats, deviation as tag (um)
  mesh   OUT.stl FILE.stl[:T.txt]... [--voxel 0.25] [--T frame.txt]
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

/// multiscale ICP: coarse stages pull in, fine stages settle.
fn icp_multiscale(src: &Cloud, tgt: &Cloud, init: Mat4, fine: f32, coarse: f32, verbose: bool) -> IcpResult {
    let mut t = init;
    let mut v = coarse.max(fine);
    loop {
        let last = v <= fine * 1.01;
        let (s, g) = if last { (src.clone(), tgt.clone()) } else { (prep(src, v), prep(tgt, v)) };
        let r = icp(&s, &g, t, v * 3.0, 40, 0.7);
        if verbose {
            eprintln!("    icp voxel {v:.3}: fitness {:.3} rmse {:.4} mm ({} it)", r.fitness, r.rmse, r.iters);
        }
        t = r.t;
        if last {
            return r;
        }
        v = (v / 2.0).max(fine);
    }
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
            let mut init = match a.s("T") {
                Some(p) => read_mat(p)?,
                None => identity(),
            };
            if a.u("global", 0) > 0 {
                init = global_init(&src, &tgt, a.f("voxel", 1.0))?;
            }
            let r = icp_multiscale(&prep(&src, fine), &prep(&tgt, fine), init, fine, a.f("coarse", 2.0), true);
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

fn global_init(src: &Cloud, tgt: &Cloud, v: f32) -> Result<Mat4> {
    let t = Instant::now();
    let s = prep(src, v);
    let g = prep(tgt, v);
    let fs = fpfh::fpfh(&s, v * 5.0);
    let ft = fpfh::fpfh(&g, v * 5.0);
    let (m, inl, nc) = fpfh::global(&s, &g, &fs, &ft, v * 1.5, 200_000);
    eprintln!("    global: {} / {} pts, {inl} inliers of {nc} correspondences, {:.1}s", s.len(), g.len(), t.elapsed().as_secs_f32());
    Ok(m)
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
    // 1) each scan onto the reference
    for i in 0..files.len() {
        if i == r0 || keep {
            continue;
        }
        eprintln!("  [{}] -> [{}]", files[i], files[r0]);
        let init = if a.u("global", 0) > 0 { global_init(&raw[i], &raw[r0], a.f("voxel", 1.0))? } else { identity() };
        ts[i] = icp_multiscale(&pre[i], &pre[r0], init, fine, a.f("coarse", 2.0), true).t;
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
    let mut rep = String::from("pairwise |point-to-plane| on overlap (normal-compatible, within 1 mm): p50 / p90 mm, overlap %\n");
    for i in 0..al.len() {
        for j in 0..al.len() {
            if i != j {
                let (ab, frac) = pct(&signed_p2p(&al[i], &al[j], 1.0, 0.7));
                rep.push_str(&format!("  {} -> {}: {:.3} / {:.3}, {:.0}%{}\n", files[i], files[j], q(&ab, 0.5), q(&ab, 0.9), 100.0 * frac,
                    if frac < 0.15 { "  <- LOW OVERLAP: ICP weakly constrained, compare with --keep 1" } else { "" }));
            }
        }
    }
    print!("{rep}");
    std::fs::write(format!("{out}/report.txt"), &rep)?;
    // 4) transforms, aligned clouds, merged cloud (tag = scan index)
    let mv = a.f("merge", 0.1);
    let mut merged = Cloud::default();
    for i in 0..files.len() {
        std::fs::write(format!("{out}/T{i}.txt"), mat_str(&ts[i]))?;
        let mut c = al[i].clone();
        c.tag = vec![i as i32; c.len()];
        write_ply(&format!("{out}/aligned{i}.ply"), &c)?;
        let mut r = raw[i].clone();
        transform(&mut r, &ts[i]);
        r.tag = vec![i as i32; r.len()];
        merged.append(&r);
    }
    let mut m = voxel_down(&merged, mv);
    let n0 = m.len();
    m = sor(&m, 12, 2.5, mv * 10.0);
    eprintln!("  merged: {} raw -> {} at {mv} mm, sor removed {}", merged.len(), m.len(), n0 - m.len());
    write_ply(&format!("{out}/merged.ply"), &m)?;
    println!("wrote {out}/T*.txt, aligned*.ply, merged.ply ({} pts), report.txt", m.len());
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
        let mut c = load(f)?;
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
        for t in keys.chunks_exact(3) {
            if t[0] == t[1] || t[1] == t[2] || t[0] == t[2] { continue; }
            let mut s = [t[0], t[1], t[2]];
            s.sort_unstable();
            if !seen.insert(s) { continue; }
            let m = |k: &u64| { let e = &sum[k]; let n = e.1 as f64; [(e.0[0] / n) as f32, (e.0[1] / n) as f32, (e.0[2] / n) as f32] };
            tris.push([m(&t[0]), m(&t[1]), m(&t[2])]);
        }
        eprintln!("  {f}: {} triangles -> {}", c.len() / 3, tris.len() - n0);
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
