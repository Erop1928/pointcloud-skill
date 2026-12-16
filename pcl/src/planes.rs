//! Plane extraction: sequential RANSAC seeded by point+normal hypotheses,
//! least-squares refit, then the largest connected patch only, so two coplanar
//! but separate faces come out as two planes with their own extents.
use crate::geom::pca;
use crate::grid::Grid;
use crate::io::{read_any, write_ply, Cloud};
use anyhow::Result;
use rayon::prelude::*;

pub struct Plane {
    pub n: [f64; 3],
    pub d: f64,
    pub idx: Vec<u32>,
    pub rms: f64,
}

fn fit(pts: &[[f32; 3]]) -> ([f64; 3], f64, [f64; 3]) {
    let (n, _) = pca(pts);
    let mut c = [0f64; 3];
    for p in pts {
        for k in 0..3 {
            c[k] += p[k] as f64;
        }
    }
    for k in 0..3 {
        c[k] /= pts.len() as f64;
    }
    let n = [n[0] as f64, n[1] as f64, n[2] as f64];
    (n, n[0] * c[0] + n[1] * c[1] + n[2] * c[2], c)
}

pub fn run(path: &str, voxel: f32, eps: f32, angle: f32, min_pts: usize, max_planes: usize, out: Option<&str>, json: Option<&str>) -> Result<()> {
    let raw = read_any(path)?;
    let mut c = if voxel > 0.0 { crate::geom::voxel_down(&raw, voxel) } else { raw };
    let var = crate::geom::pca_normals(&mut c, 16, voxel.max(0.1) * 6.0);
    let n = c.len();
    let cosa = angle.to_radians().cos();
    let g = Grid::new(&c.p, voxel.max(0.1) * 2.5);
    let mut free = vec![true; n];
    let mut label = vec![-1i32; n];
    let mut planes: Vec<Plane> = vec![];
    let mut seed = 0x1234_5678_9abc_def1u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut fails = 0;
    while planes.len() < max_planes && fails < 3 {
        // seeds: free points in flat neighbourhoods
        let cand: Vec<u32> = (0..n as u32).filter(|&i| free[i as usize] && var[i as usize] < 0.01).collect();
        if cand.len() < min_pts {
            break;
        }
        let seeds: Vec<u32> = (0..512).map(|_| cand[(rnd() % cand.len() as u64) as usize]).collect();
        let score = |nn: [f32; 3], d: f32| -> usize {
            (0..n)
                .filter(|&i| {
                    free[i] && {
                        let p = c.p[i];
                        let q = c.n[i];
                        (nn[0] * p[0] + nn[1] * p[1] + nn[2] * p[2] - d).abs() < eps && (nn[0] * q[0] + nn[1] * q[1] + nn[2] * q[2]).abs() > cosa
                    }
                })
                .count()
        };
        let best = seeds
            .par_iter()
            .map(|&s| {
                let nn = c.n[s as usize];
                let p = c.p[s as usize];
                let d = nn[0] * p[0] + nn[1] * p[1] + nn[2] * p[2];
                (score(nn, d), s)
            })
            .max()
            .unwrap();
        let s = best.1 as usize;
        let mut nn = [c.n[s][0] as f64, c.n[s][1] as f64, c.n[s][2] as f64];
        let mut d = nn[0] * c.p[s][0] as f64 + nn[1] * c.p[s][1] as f64 + nn[2] * c.p[s][2] as f64;
        let mut comp: Vec<u32> = vec![];
        for _ in 0..3 {
            let inl: Vec<bool> = (0..n)
                .into_par_iter()
                .map(|i| {
                    free[i] && {
                        let p = c.p[i];
                        let q = c.n[i];
                        (nn[0] * p[0] as f64 + nn[1] * p[1] as f64 + nn[2] * p[2] as f64 - d).abs() < eps as f64
                            && (nn[0] * q[0] as f64 + nn[1] * q[1] as f64 + nn[2] * q[2] as f64).abs() > cosa as f64
                    }
                })
                .collect();
            // connected component containing the seed (or the largest one)
            comp = largest_component(&c, &g, &inl, voxel.max(0.1) * 2.5);
            if comp.len() < 3 {
                break;
            }
            let pts: Vec<[f32; 3]> = comp.iter().map(|&i| c.p[i as usize]).collect();
            let (n2, d2, _) = fit(&pts);
            let sgn = if n2[0] * nn[0] + n2[1] * nn[1] + n2[2] * nn[2] < 0.0 { -1.0 } else { 1.0 };
            nn = [n2[0] * sgn, n2[1] * sgn, n2[2] * sgn];
            d = d2 * sgn;
        }
        if comp.len() < min_pts {
            // this seed's patch was small: retire it so the next pass tries others
            fails += 1;
            for &i in &comp {
                free[i as usize] = false;
            }
            continue;
        }
        fails = 0;
        let rms = (comp
            .iter()
            .map(|&i| {
                let p = c.p[i as usize];
                (nn[0] * p[0] as f64 + nn[1] * p[1] as f64 + nn[2] * p[2] as f64 - d).powi(2)
            })
            .sum::<f64>()
            / comp.len() as f64)
            .sqrt();
        for &i in &comp {
            free[i as usize] = false;
            label[i as usize] = planes.len() as i32;
        }
        planes.push(Plane { n: nn, d, idx: comp, rms });
    }
    // report: in-plane extents along the patch's principal axes
    let mut js = String::from("[\n");
    println!("id   npts   area~mm2  rms    normal                      d         centroid                    extent (u x v) mm");
    for (k, pl) in planes.iter().enumerate() {
        let pts: Vec<[f32; 3]> = pl.idx.iter().map(|&i| c.p[i as usize]).collect();
        let (_, _, cen) = fit(&pts);
        // in-plane axes
        let nn = pl.n;
        let a = if nn[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        let mut u = cross64(nn, a);
        let l = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
        u = [u[0] / l, u[1] / l, u[2] / l];
        let v = cross64(nn, u);
        let (mut u0, mut u1, mut v0, mut v1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
        for p in &pts {
            let dp = [p[0] as f64 - cen[0], p[1] as f64 - cen[1], p[2] as f64 - cen[2]];
            let pu = dp[0] * u[0] + dp[1] * u[1] + dp[2] * u[2];
            let pv = dp[0] * v[0] + dp[1] * v[1] + dp[2] * v[2];
            u0 = u0.min(pu);
            u1 = u1.max(pu);
            v0 = v0.min(pv);
            v1 = v1.max(pv);
        }
        let area = pl.idx.len() as f64 * (voxel as f64).powi(2);
        println!(
            "{k:<3} {:>6} {:>9.0} {:>6.3}  [{:>7.4} {:>7.4} {:>7.4}] {:>9.3}  [{:>7.2} {:>7.2} {:>7.2}]  {:.1} x {:.1}",
            pl.idx.len(), area, pl.rms, nn[0], nn[1], nn[2], pl.d, cen[0], cen[1], cen[2], u1 - u0, v1 - v0
        );
        js.push_str(&format!(
            "  {{\"id\": {k}, \"n\": [{:.6}, {:.6}, {:.6}], \"d\": {:.5}, \"npts\": {}, \"area\": {:.1}, \"rms\": {:.4}, \"centroid\": [{:.4}, {:.4}, {:.4}], \"extent\": [{:.2}, {:.2}]}}{}\n",
            nn[0], nn[1], nn[2], pl.d, pl.idx.len(), area, pl.rms, cen[0], cen[1], cen[2], u1 - u0, v1 - v0,
            if k + 1 < planes.len() { "," } else { "" }
        ));
    }
    js.push_str("]\n");
    if let Some(j) = json {
        std::fs::write(j, js)?;
    }
    if let Some(o) = out {
        let mut c2: Cloud = c.clone();
        c2.tag = label;
        write_ply(o, &c2)?;
    }
    Ok(())
}

fn cross64(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn largest_component(c: &Cloud, g: &Grid, inl: &[bool], r: f32) -> Vec<u32> {
    let n = c.len();
    let mut seen = vec![false; n];
    let mut best: Vec<u32> = vec![];
    let mut buf = vec![];
    let mut covered = 0usize;
    let total = inl.iter().filter(|&&x| x).count();
    for s in 0..n {
        if !inl[s] || seen[s] {
            continue;
        }
        if total - covered <= best.len() {
            break;
        }
        let mut comp = vec![s as u32];
        seen[s] = true;
        let mut h = 0;
        while h < comp.len() {
            let i = comp[h] as usize;
            h += 1;
            g.radius(&c.p[i], r, &mut buf);
            for &j in &buf {
                let j = j as usize;
                if inl[j] && !seen[j] {
                    seen[j] = true;
                    comp.push(j as u32);
                }
            }
        }
        covered += comp.len();
        if comp.len() > best.len() {
            best = comp;
        }
    }
    best
}
