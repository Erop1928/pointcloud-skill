//! FPFH features + RANSAC: global registration for scans with no usable initial pose.
use crate::geom::{apply, kabsch};
use crate::grid::{d2, Grid};
use crate::io::{dot, Cloud, Mat4};
use rayon::prelude::*;

pub const NB: usize = 33;

fn pair(p1: [f32; 3], n1: [f32; 3], p2: [f32; 3], n2: [f32; 3]) -> Option<(f32, f32, f32)> {
    let mut d = [p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]];
    let dist = dot(d, d).sqrt();
    if dist < 1e-9 {
        return None;
    }
    for k in 0..3 {
        d[k] /= dist;
    }
    let (mut ns, mut nt) = (n1, n2);
    let a1 = dot(n1, d);
    let a2 = dot(n2, d);
    let f3;
    if a1.abs().acos() > a2.abs().acos() {
        ns = n2;
        nt = n1;
        d = [-d[0], -d[1], -d[2]];
        f3 = -a2;
    } else {
        f3 = a1;
    }
    let mut v = crate::io::cross(d, ns);
    let vl = dot(v, v).sqrt();
    if vl < 1e-9 {
        return None;
    }
    for k in 0..3 {
        v[k] /= vl;
    }
    let w = crate::io::cross(ns, v);
    let f2 = dot(v, nt);
    let f1 = dot(w, nt).atan2(dot(ns, nt));
    Some((f1, f2, f3))
}

fn bin(x: f32, lo: f32, hi: f32) -> usize {
    (((x - lo) / (hi - lo) * 11.0).floor() as i32).clamp(0, 10) as usize
}

pub fn fpfh(c: &Cloud, radius: f32) -> Vec<[f32; NB]> {
    let g = Grid::new(&c.p, radius);
    let nbrs: Vec<Vec<u32>> = c
        .p
        .par_iter()
        .map(|q| {
            let mut v = Vec::new();
            g.radius(q, radius, &mut v);
            v
        })
        .collect();
    let spfh: Vec<[f32; NB]> = (0..c.len())
        .into_par_iter()
        .map(|i| {
            let mut h = [0f32; NB];
            let nb = &nbrs[i];
            let mut cnt = 0;
            for &j in nb {
                let j = j as usize;
                if j == i {
                    continue;
                }
                if let Some((f1, f2, f3)) = pair(c.p[i], c.n[i], c.p[j], c.n[j]) {
                    h[bin(f1, -std::f32::consts::PI, std::f32::consts::PI)] += 1.0;
                    h[11 + bin(f2, -1.0, 1.0)] += 1.0;
                    h[22 + bin(f3, -1.0, 1.0)] += 1.0;
                    cnt += 1;
                }
            }
            if cnt > 0 {
                for x in h.iter_mut() {
                    *x *= 100.0 / cnt as f32;
                }
            }
            h
        })
        .collect();
    (0..c.len())
        .into_par_iter()
        .map(|i| {
            let mut f = spfh[i];
            let mut acc = [0f32; NB];
            let mut k = 0;
            for &j in &nbrs[i] {
                let j = j as usize;
                if j == i {
                    continue;
                }
                let w = 1.0 / d2(&c.p[i], &c.p[j]).sqrt().max(1e-6);
                for b in 0..NB {
                    acc[b] += w * spfh[j][b];
                }
                k += 1;
            }
            if k > 0 {
                for b in 0..NB {
                    f[b] += acc[b] / k as f32;
                }
            }
            for blk in 0..3 {
                let s: f32 = f[blk * 11..blk * 11 + 11].iter().sum();
                if s > 0.0 {
                    for b in blk * 11..blk * 11 + 11 {
                        f[b] *= 100.0 / s;
                    }
                }
            }
            f
        })
        .collect()
}

fn fdist(a: &[f32; NB], b: &[f32; NB]) -> f32 {
    let mut s = 0.0;
    for k in 0..NB {
        let d = a[k] - b[k];
        s += d * d;
    }
    s
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Feature matching (mutual nearest) + RANSAC over correspondences.
/// Returns (transform src->tgt, inlier count, correspondence count).
pub fn global(src: &Cloud, tgt: &Cloud, fs: &[[f32; NB]], ft: &[[f32; NB]], inlier: f32, iters: usize) -> (Mat4, usize, usize) {
    let s2t: Vec<u32> = fs
        .par_iter()
        .map(|a| {
            let mut best = (0u32, f32::MAX);
            for (j, b) in ft.iter().enumerate() {
                let d = fdist(a, b);
                if d < best.1 {
                    best = (j as u32, d);
                }
            }
            best.0
        })
        .collect();
    let t2s: Vec<u32> = ft
        .par_iter()
        .map(|a| {
            let mut best = (0u32, f32::MAX);
            for (j, b) in fs.iter().enumerate() {
                let d = fdist(a, b);
                if d < best.1 {
                    best = (j as u32, d);
                }
            }
            best.0
        })
        .collect();
    let mut corr: Vec<(u32, u32)> = s2t
        .iter()
        .enumerate()
        .filter(|(i, j)| t2s[**j as usize] as usize == *i)
        .map(|(i, j)| (i as u32, *j))
        .collect();
    if corr.len() < 30 {
        // mutual filter too strict on low overlap: fall back to one-way
        corr = s2t.iter().enumerate().map(|(i, j)| (i as u32, *j)).collect();
    }
    let ncorr = corr.len();
    let i2 = inlier * inlier;
    let nthreads = rayon::current_num_threads();
    let per = iters / nthreads + 1;
    let best = (0..nthreads)
        .into_par_iter()
        .map(|th| {
            let mut rng = Rng(0x9E3779B97F4A7C15 ^ (th as u64 + 1) * 0x2545F4914F6CDD1D);
            let mut best = (crate::io::identity(), 0usize);
            for _ in 0..per {
                let s = [rng.below(ncorr), rng.below(ncorr), rng.below(ncorr)];
                let a: Vec<[f32; 3]> = s.iter().map(|&k| src.p[corr[k].0 as usize]).collect();
                let b: Vec<[f32; 3]> = s.iter().map(|&k| tgt.p[corr[k].1 as usize]).collect();
                // edge-length consistency prunes most bad samples before any fit
                let mut ok = true;
                for (u, v) in [(0, 1), (1, 2), (0, 2)] {
                    let la = d2(&a[u], &a[v]).sqrt();
                    let lb = d2(&b[u], &b[v]).sqrt();
                    if la < 3.0 * inlier || lb < 3.0 * inlier || la.min(lb) / la.max(lb) < 0.9 {
                        ok = false;
                    }
                }
                if !ok {
                    continue;
                }
                let t = kabsch(&a, &b, None);
                let mut n = 0;
                for &(i, j) in &corr {
                    if d2(&apply(&t, src.p[i as usize]), &tgt.p[j as usize]) < i2 {
                        n += 1;
                    }
                }
                if n > best.1 {
                    best = (t, n);
                }
            }
            best
        })
        .reduce(|| (crate::io::identity(), 0), |a, b| if a.1 >= b.1 { a } else { b });
    // refit on inliers
    let t = best.0;
    let inl: Vec<(u32, u32)> = corr
        .iter()
        .copied()
        .filter(|&(i, j)| d2(&apply(&t, src.p[i as usize]), &tgt.p[j as usize]) < i2)
        .collect();
    if inl.len() >= 3 {
        let a: Vec<[f32; 3]> = inl.iter().map(|x| src.p[x.0 as usize]).collect();
        let b: Vec<[f32; 3]> = inl.iter().map(|x| tgt.p[x.1 as usize]).collect();
        return (kabsch(&a, &b, None), inl.len(), ncorr);
    }
    (t, best.1, ncorr)
}
