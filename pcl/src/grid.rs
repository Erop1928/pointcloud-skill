//! Uniform hash grid: the spatial index. Scans are near-uniformly sampled
//! surfaces, so a grid beats a kd-tree on build time and is as fast to query.
use rayon::prelude::*;
use rustc_hash::FxHashMap;

pub struct Grid<'a> {
    pub pts: &'a [[f32; 3]],
    pub cell: f32,
    inv: f32,
    map: FxHashMap<u64, (u32, u32)>,
    idx: Vec<u32>,
}

#[inline]
pub fn key3(i: i32, j: i32, k: i32) -> u64 {
    let o = 1 << 20;
    (((i + o) as u64) << 42) | (((j + o) as u64) << 21) | ((k + o) as u64)
}

impl<'a> Grid<'a> {
    pub fn new(pts: &'a [[f32; 3]], cell: f32) -> Self {
        let inv = 1.0 / cell;
        let mut kv: Vec<(u64, u32)> = pts
            .par_iter()
            .enumerate()
            .map(|(i, p)| {
                (key3((p[0] * inv).floor() as i32, (p[1] * inv).floor() as i32, (p[2] * inv).floor() as i32), i as u32)
            })
            .collect();
        kv.par_sort_unstable();
        let mut map = FxHashMap::default();
        map.reserve(kv.len() / 4);
        let mut s = 0;
        while s < kv.len() {
            let mut e = s + 1;
            while e < kv.len() && kv[e].0 == kv[s].0 {
                e += 1;
            }
            map.insert(kv[s].0, (s as u32, e as u32));
            s = e;
        }
        let idx = kv.into_iter().map(|x| x.1).collect();
        Grid { pts, cell, inv, map, idx }
    }

    #[inline]
    fn cell_of(&self, q: &[f32; 3]) -> [i32; 3] {
        [(q[0] * self.inv).floor() as i32, (q[1] * self.inv).floor() as i32, (q[2] * self.inv).floor() as i32]
    }

    #[inline]
    fn bucket(&self, i: i32, j: i32, k: i32) -> &[u32] {
        match self.map.get(&key3(i, j, k)) {
            Some(&(s, e)) => &self.idx[s as usize..e as usize],
            None => &[],
        }
    }

    /// nearest point within rmax: (index, squared distance)
    pub fn nearest(&self, q: &[f32; 3], rmax: f32) -> Option<(u32, f32)> {
        let c = self.cell_of(q);
        let r = (rmax * self.inv).ceil() as i32;
        let mut best = (u32::MAX, rmax * rmax);
        for i in -r..=r {
            for j in -r..=r {
                for k in -r..=r {
                    for &ix in self.bucket(c[0] + i, c[1] + j, c[2] + k) {
                        let p = &self.pts[ix as usize];
                        let d = d2(p, q);
                        if d < best.1 {
                            best = (ix, d);
                        }
                    }
                }
            }
        }
        if best.0 == u32::MAX { None } else { Some(best) }
    }

    /// nearest point whose normal agrees with `n` (dot >= min_dot)
    pub fn nearest_compatible(&self, q: &[f32; 3], n: &[f32; 3], normals: &[[f32; 3]], rmax: f32, min_dot: f32) -> Option<(u32, f32)> {
        let c = self.cell_of(q);
        let r = (rmax * self.inv).ceil() as i32;
        let mut best = (u32::MAX, rmax * rmax);
        for i in -r..=r {
            for j in -r..=r {
                for k in -r..=r {
                    for &ix in self.bucket(c[0] + i, c[1] + j, c[2] + k) {
                        let p = &self.pts[ix as usize];
                        let d = d2(p, q);
                        if d < best.1 {
                            let m = &normals[ix as usize];
                            if m[0] * n[0] + m[1] * n[1] + m[2] * n[2] >= min_dot {
                                best = (ix, d);
                            }
                        }
                    }
                }
            }
        }
        if best.0 == u32::MAX { None } else { Some(best) }
    }

    pub fn radius(&self, q: &[f32; 3], rad: f32, out: &mut Vec<u32>) {
        out.clear();
        let c = self.cell_of(q);
        let r = (rad * self.inv).ceil() as i32;
        let r2 = rad * rad;
        for i in -r..=r {
            for j in -r..=r {
                for k in -r..=r {
                    for &ix in self.bucket(c[0] + i, c[1] + j, c[2] + k) {
                        if d2(&self.pts[ix as usize], q) <= r2 {
                            out.push(ix);
                        }
                    }
                }
            }
        }
    }

    /// k nearest (index, d2), sorted; expands rings until certain or `rmax` reached
    pub fn knn(&self, q: &[f32; 3], k: usize, rmax: f32, out: &mut Vec<(u32, f32)>) {
        out.clear();
        let c = self.cell_of(q);
        let rlim = (rmax * self.inv).ceil() as i32;
        let mut r: i32 = 0;
        let mut cand: Vec<(u32, f32)> = Vec::with_capacity(64);
        loop {
            // add shell r
            for i in -r..=r {
                for j in -r..=r {
                    for kk in -r..=r {
                        if i.abs() != r && j.abs() != r && kk.abs() != r {
                            continue;
                        }
                        for &ix in self.bucket(c[0] + i, c[1] + j, c[2] + kk) {
                            cand.push((ix, d2(&self.pts[ix as usize], q)));
                        }
                    }
                }
            }
            // points within distance r*cell are guaranteed complete
            let safe = (r as f32) * self.cell;
            if cand.len() >= k {
                cand.sort_unstable_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
                if cand[k - 1].1 <= safe * safe || r >= rlim {
                    out.extend_from_slice(&cand[..k]);
                    return;
                }
            }
            if r >= rlim {
                cand.sort_unstable_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
                out.extend_from_slice(&cand);
                return;
            }
            r += 1;
        }
    }
}

#[inline]
pub fn d2(a: &[f32; 3], b: &[f32; 3]) -> f32 {
    let x = a[0] - b[0];
    let y = a[1] - b[1];
    let z = a[2] - b[2];
    x * x + y * y + z * z
}
