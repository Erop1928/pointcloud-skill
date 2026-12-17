//! The edge band of each scan, trimmed before the merge. A scan's last few tenths of a mm
//! along its open edge sit off the surface its interior and the other scans agree on;
//! averaged into the merge, that band leaves a step where one scan's edge lies on another
//! scan's surface.
use crate::geom::{pca_normals, sor, voxel_down};
use crate::grid::{key3, Grid};
use crate::io::{cross, dot, sub, unit, Cloud};
use rayon::prelude::*;
use rustc_hash::FxHashSet;

/// a scan's points closer than this (mm) to its own open edge are dropped where another scan
/// covers them from farther inside. On Creality Scan sessions the p90 point-to-plane distance
/// to the other scan peaks 0.1–0.3 mm from the edge at 4–6× its level 2–3 mm inside and is
/// down to 1.3–2× at 0.5–0.6 mm.
pub const BAND: f32 = 0.5;
/// another scan covers a point when it has at least as many voxels as the point's own scan within
/// this distance (mm) of the point, along its tangent plane and along its normal, with normals
/// that agree. A sparser scan left alone where a band was dropped opens holes.
const COVER: f32 = 0.2;
/// the edge test looks at the neighbours within the radius that holds this many around the
/// median point
const EDGE_K: usize = 30;

/// The merge of `scans` (in one frame) at voxel `v`, tag = scan index: every scan without its
/// covered edge band (`trim`), voxel-averaged, then without the voxels the outlier removal
/// finds in the merge of all the points, untrimmed. Judged after the trim, the other scan's
/// points left alone where a band was dropped can be sparse enough to be taken for outliers
/// and leave holes. Returns the merge, the points dropped per scan, the raw points merged and
/// the voxels the outlier removal took.
pub fn merge(scans: &[Cloud], v: f32) -> (Cloud, Vec<usize>, usize, usize) {
    let keep = trim(scans, v);
    let mut all = Cloud::default();
    for (i, c) in scans.iter().enumerate() {
        let mut c = c.clone();
        c.tag = vec![i as i32; c.len()];
        all.append(&c);
    }
    let key = |p: &[f32; 3]| voxel_key(p, 1.0 / v);
    let inliers: FxHashSet<u64> = sor(&voxel_down(&all, v), 12, 2.5, v * 10.0).p.iter().map(key).collect();
    // the kept raw points, compacted in place
    let nrm = all.has_normals();
    let mut w = 0;
    for (j, k) in keep.iter().flatten().enumerate() {
        if *k {
            all.p[w] = all.p[j];
            if nrm {
                all.n[w] = all.n[j];
            }
            all.tag[w] = all.tag[j];
            w += 1;
        }
    }
    all.p.truncate(w);
    all.n.truncate(if nrm { w } else { 0 });
    all.tag.truncate(w);
    let m = voxel_down(&all, v);
    let idx: Vec<u32> = (0..m.len() as u32).filter(|&j| inliers.contains(&key(&m.p[j as usize]))).collect();
    let dropped = keep.iter().map(|k| k.iter().filter(|x| !**x).count()).collect();
    (m.subset(&idx), dropped, w, m.len() - idx.len())
}

/// Which points of each scan go into the merge (`scans` in one frame, `v` the merge voxel).
/// Each scan is voxel-averaged at `v`; a voxel of scan i is dropped when it lies within BAND
/// of scan i's edge and another scan j covers it (COVER) while that place is farther from j's
/// edge than from i's. Where two edge bands overlap, the scan whose edge is farther away keeps
/// the place; where no other scan covers a point, it stays. Raw points are kept or dropped
/// with their voxel.
pub fn trim(scans: &[Cloud], v: f32) -> Vec<Vec<bool>> {
    let vox: Vec<Cloud> = scans
        .iter()
        .map(|c| {
            let mut d = voxel_down(c, v);
            if !d.has_normals() {
                pca_normals(&mut d, 16, v * 6.0);
            }
            d
        })
        .collect();
    let seeds: Vec<(Vec<[f32; 3]>, Vec<f32>)> = vox.iter().map(|d| edge_seeds(d, v)).collect();
    let near: Vec<Grid> = vox.iter().map(|d| Grid::new(&d.p, COVER * std::f32::consts::SQRT_2)).collect();
    let edge: Vec<Grid> = seeds.iter().map(|s| Grid::new(&s.0, BAND)).collect();
    let key = |p: &[f32; 3]| voxel_key(p, 1.0 / v);
    (0..scans.len())
        .map(|i| {
            let d = &vox[i];
            let drop: FxHashSet<u64> = d
                .p
                .par_iter()
                .zip(d.n.par_iter())
                .map_init(Vec::new, |buf, (p, n)| {
                    let e = edge_dist(&edge[i], &seeds[i].1, p, BAND, buf);
                    if e >= BAND {
                        return None;
                    }
                    let own = covering(&near[i], &vox[i], p, n, buf);
                    let covered = (0..vox.len()).any(|j| {
                        j != i
                            && covering(&near[j], &vox[j], p, n, buf) >= own
                            && edge_dist(&edge[j], &seeds[j].1, p, BAND, buf) > e
                    });
                    covered.then(|| key(p))
                })
                .flatten()
                .collect();
            scans[i].p.par_iter().map(|p| !drop.contains(&key(p))).collect()
        })
        .collect()
}

/// the key of the voxel of size 1/`inv` holding `p`, as `voxel_down` groups points
fn voxel_key(p: &[f32; 3], inv: f32) -> u64 {
    key3((p[0] * inv).floor() as i32, (p[1] * inv).floor() as i32, (p[2] * inv).floor() as i32)
}

/// how many voxels of `d` (indexed by `g`) lie within COVER of `p` both along the tangent
/// plane of normal `n` and along `n`, their normals within acos(0.7) of `n`
fn covering(g: &Grid, d: &Cloud, p: &[f32; 3], n: &[f32; 3], buf: &mut Vec<u32>) -> usize {
    g.radius(p, COVER * std::f32::consts::SQRT_2, buf);
    buf.iter()
        .filter(|&&j| {
            let e = sub(d.p[j as usize], *p);
            let a = dot(e, *n);
            a.abs() <= COVER && dot(e, e) - a * a <= COVER * COVER && dot(d.n[j as usize], *n) >= 0.7
        })
        .count()
}

/// The points of a voxel-averaged scan near its open edge, each with its estimated distance
/// to the edge. A point's neighbours within r (the radius holding EDGE_K of them around the
/// median point), projected on its tangent plane, cover every direction inside the surface;
/// a largest angular gap over 90° puts the point near the edge, about r·cos(gap/2) from it
/// (a half-disc, gap 180°, is on the edge itself; under three neighbours counts as on it).
pub fn edge_seeds(d: &Cloud, v: f32) -> (Vec<[f32; 3]>, Vec<f32>) {
    let r = knn_radius(d, EDGE_K, v);
    let g = Grid::new(&d.p, r);
    let depth: Vec<Option<f32>> = d
        .p
        .par_iter()
        .zip(d.n.par_iter())
        .map_init(
            || (Vec::new(), Vec::new()),
            |(buf, ang), (p, n)| {
                if dot(*n, *n) < 0.25 {
                    return None;
                }
                let a = if n[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
                let u = unit(cross(*n, a));
                let w = cross(*n, u);
                g.radius(p, r, buf);
                ang.clear();
                for &j in buf.iter() {
                    let e = sub(d.p[j as usize], *p);
                    let (x, y) = (dot(e, u), dot(e, w));
                    if x != 0.0 || y != 0.0 {
                        ang.push(y.atan2(x));
                    }
                }
                if ang.len() < 3 {
                    return Some(0.0);
                }
                ang.sort_unstable_by(f32::total_cmp);
                let wrap = ang[0] + std::f32::consts::TAU - ang[ang.len() - 1];
                let gap = ang.windows(2).map(|w| w[1] - w[0]).fold(wrap, f32::max);
                (gap > std::f32::consts::FRAC_PI_2).then(|| (r * (gap / 2.0).cos()).max(0.0))
            },
        )
        .collect();
    let mut pts = vec![];
    let mut dep = vec![];
    for (p, e) in d.p.iter().zip(depth) {
        if let Some(e) = e {
            pts.push(*p);
            dep.push(e);
        }
    }
    (pts, dep)
}

/// Distance from `x` to a scan's edge: the least |x - s| + depth(s) over its edge points s
/// within `cap` (indexed by `g`); infinite when that is `cap` or more.
pub fn edge_dist(g: &Grid, depth: &[f32], x: &[f32; 3], cap: f32, buf: &mut Vec<u32>) -> f32 {
    g.radius(x, cap, buf);
    let e = buf.iter().map(|&s| crate::grid::d2(&g.pts[s as usize], x).sqrt() + depth[s as usize]).fold(f32::INFINITY, f32::min);
    if e < cap { e } else { f32::INFINITY }
}

/// the radius that holds `k` neighbours around the median point (sampled) of a cloud
/// voxel-averaged at `v`, at most 50 `v`
fn knn_radius(d: &Cloud, k: usize, v: f32) -> f32 {
    let rmax = 50.0 * v;
    let g = Grid::new(&d.p, 2.0 * v);
    let idx: Vec<usize> = (0..d.len()).step_by((d.len() / 20000).max(1)).collect();
    let mut rs: Vec<f32> = idx
        .par_iter()
        .map_init(Vec::new, |b, &i| {
            g.knn(&d.p[i], k + 1, rmax, b);
            if b.len() == k + 1 { b[k].1.sqrt() } else { rmax }
        })
        .collect();
    rs.sort_by(f32::total_cmp);
    rs.get(rs.len() / 2).copied().unwrap_or(rmax).min(rmax)
}
