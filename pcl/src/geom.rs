//! Downsampling, normals, outlier removal, rigid fitting, ICP.
use crate::grid::{key3, Grid};
use crate::io::{unit, Cloud, Mat4};
use nalgebra::{Matrix3, Matrix6, SymmetricEigen, Vector3, Vector6};
use rayon::prelude::*;

/// Voxel downsampling: one point per occupied voxel, position = mean,
/// normal = normalised mean (scanner normals are oriented, so averaging is safe).
/// Tags: majority is overkill; first point's tag is kept.
pub fn voxel_down(c: &Cloud, v: f32) -> Cloud {
    let inv = 1.0 / v;
    let mut kv: Vec<(u64, u32)> = c
        .p
        .par_iter()
        .enumerate()
        .map(|(i, p)| (key3((p[0] * inv).floor() as i32, (p[1] * inv).floor() as i32, (p[2] * inv).floor() as i32), i as u32))
        .collect();
    kv.par_sort_unstable();
    let mut starts = vec![0usize];
    for i in 1..kv.len() {
        if kv[i].0 != kv[i - 1].0 {
            starts.push(i);
        }
    }
    starts.push(kv.len());
    let nrm = c.has_normals();
    let tag = c.tag.len() == c.p.len() && !c.p.is_empty();
    let res: Vec<([f32; 3], [f32; 3], i32)> = starts
        .par_windows(2)
        .map(|w| {
            let mut s = [0f64; 3];
            let mut n = [0f32; 3];
            for &(_, i) in &kv[w[0]..w[1]] {
                let p = c.p[i as usize];
                for k in 0..3 {
                    s[k] += p[k] as f64;
                }
                if nrm {
                    let q = c.n[i as usize];
                    for k in 0..3 {
                        n[k] += q[k];
                    }
                }
            }
            let m = (w[1] - w[0]) as f64;
            let t = if tag { c.tag[kv[w[0]].1 as usize] } else { 0 };
            ([(s[0] / m) as f32, (s[1] / m) as f32, (s[2] / m) as f32], unit(n), t)
        })
        .collect();
    let mut o = Cloud::default();
    o.p = res.iter().map(|r| r.0).collect();
    if nrm {
        o.n = res.iter().map(|r| r.1).collect();
    }
    if tag {
        o.tag = res.iter().map(|r| r.2).collect();
    }
    o
}

/// PCA normals from k neighbours. Orientation follows the existing normal if the
/// cloud has one, otherwise points away from the cloud centroid (a guess).
/// Returns per-point "surface variation" λ0/(λ0+λ1+λ2): ~0 on planes, up to 1/3 on noise/edges.
pub fn pca_normals(c: &mut Cloud, k: usize, rmax: f32) -> Vec<f32> {
    let cell = rmax / 2.0;
    let g = Grid::new(&c.p, cell);
    let cen = {
        let mut s = [0f64; 3];
        for p in &c.p {
            for i in 0..3 {
                s[i] += p[i] as f64;
            }
        }
        let n = c.p.len().max(1) as f64;
        [(s[0] / n) as f32, (s[1] / n) as f32, (s[2] / n) as f32]
    };
    let had = c.has_normals();
    let old = &c.n;
    let out: Vec<([f32; 3], f32)> = c
        .p
        .par_iter()
        .enumerate()
        .map_init(Vec::new, |buf, (i, q)| {
            g.knn(q, k, rmax, buf);
            if buf.len() < 3 {
                return (if had { old[i] } else { [0.0; 3] }, 1.0);
            }
            let (nv, var) = pca(&buf.iter().map(|x| c.p[x.0 as usize]).collect::<Vec<_>>());
            let mut n = nv;
            let refd = if had { old[i] } else { [q[0] - cen[0], q[1] - cen[1], q[2] - cen[2]] };
            if n[0] * refd[0] + n[1] * refd[1] + n[2] * refd[2] < 0.0 {
                n = [-n[0], -n[1], -n[2]];
            }
            (n, var)
        })
        .collect();
    c.n = out.iter().map(|x| x.0).collect();
    out.iter().map(|x| x.1).collect()
}

pub fn pca(pts: &[[f32; 3]]) -> ([f32; 3], f32) {
    let n = pts.len() as f64;
    let mut m = [0f64; 3];
    for p in pts {
        for k in 0..3 {
            m[k] += p[k] as f64;
        }
    }
    for k in 0..3 {
        m[k] /= n;
    }
    let mut c = Matrix3::<f64>::zeros();
    for p in pts {
        let d = Vector3::new(p[0] as f64 - m[0], p[1] as f64 - m[1], p[2] as f64 - m[2]);
        c += d * d.transpose();
    }
    let e = SymmetricEigen::new(c);
    let mut idx = [0, 1, 2];
    idx.sort_by(|&a, &b| e.eigenvalues[a].partial_cmp(&e.eigenvalues[b]).unwrap());
    let v = e.eigenvectors.column(idx[0]);
    let s = e.eigenvalues.sum().max(1e-30);
    ([v[0] as f32, v[1] as f32, v[2] as f32], (e.eigenvalues[idx[0]] / s) as f32)
}

/// Statistical outlier removal: drop points whose mean k-NN distance is
/// more than `nsig` standard deviations above the cloud's mean.
pub fn sor(c: &Cloud, k: usize, nsig: f32, rmax: f32) -> Cloud {
    let g = Grid::new(&c.p, rmax / 2.0);
    let md: Vec<f32> = c
        .p
        .par_iter()
        .map_init(Vec::new, |buf, q| {
            g.knn(q, k + 1, rmax, buf);
            if buf.len() < 2 {
                return f32::INFINITY;
            }
            buf[1..].iter().map(|x| x.1.sqrt()).sum::<f32>() / (buf.len() - 1) as f32
        })
        .collect();
    let fin: Vec<f64> = md.iter().filter(|x| x.is_finite()).map(|&x| x as f64).collect();
    let mean = fin.iter().sum::<f64>() / fin.len() as f64;
    let sd = (fin.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / fin.len() as f64).sqrt();
    let thr = (mean + nsig as f64 * sd) as f32;
    let keep: Vec<u32> = (0..c.len() as u32).filter(|&i| md[i as usize] <= thr).collect();
    c.subset(&keep)
}

// ------------------------------------------------------------ rigid fits

/// Weighted Kabsch: R,t minimising Σ w |R a + t - b|²
pub fn kabsch(a: &[[f32; 3]], b: &[[f32; 3]], w: Option<&[f64]>) -> Mat4 {
    let mut sw = 0.0;
    let mut ca = Vector3::<f64>::zeros();
    let mut cb = Vector3::<f64>::zeros();
    for i in 0..a.len() {
        let wi = w.map_or(1.0, |w| w[i]);
        sw += wi;
        ca += wi * v3(a[i]);
        cb += wi * v3(b[i]);
    }
    ca /= sw;
    cb /= sw;
    let mut h = Matrix3::<f64>::zeros();
    for i in 0..a.len() {
        let wi = w.map_or(1.0, |w| w[i]);
        h += wi * (v3(a[i]) - ca) * (v3(b[i]) - cb).transpose();
    }
    let svd = h.svd(true, true);
    let u = svd.u.unwrap();
    let vt = svd.v_t.unwrap();
    let mut d = Matrix3::<f64>::identity();
    if (vt.transpose() * u.transpose()).determinant() < 0.0 {
        d[(2, 2)] = -1.0;
    }
    let r = vt.transpose() * d * u.transpose();
    let t = cb - r * ca;
    to_mat(&r, &t)
}

pub fn v3(p: [f32; 3]) -> Vector3<f64> {
    Vector3::new(p[0] as f64, p[1] as f64, p[2] as f64)
}

pub fn to_mat(r: &Matrix3<f64>, t: &Vector3<f64>) -> Mat4 {
    let mut m = [[0.0; 4]; 4];
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] = r[(i, j)];
        }
        m[i][3] = t[i];
    }
    m[3][3] = 1.0;
    m
}

#[inline]
pub fn apply(m: &Mat4, p: [f32; 3]) -> [f32; 3] {
    let (x, y, z) = (p[0] as f64, p[1] as f64, p[2] as f64);
    [
        (m[0][0] * x + m[0][1] * y + m[0][2] * z + m[0][3]) as f32,
        (m[1][0] * x + m[1][1] * y + m[1][2] * z + m[1][3]) as f32,
        (m[2][0] * x + m[2][1] * y + m[2][2] * z + m[2][3]) as f32,
    ]
}
#[inline]
pub fn rot(m: &Mat4, p: [f32; 3]) -> [f32; 3] {
    let (x, y, z) = (p[0] as f64, p[1] as f64, p[2] as f64);
    [
        (m[0][0] * x + m[0][1] * y + m[0][2] * z) as f32,
        (m[1][0] * x + m[1][1] * y + m[1][2] * z) as f32,
        (m[2][0] * x + m[2][1] * y + m[2][2] * z) as f32,
    ]
}

/// How far apart two rigid poses put a cloud: the RMS distance between A·p and B·p over its
/// points, from the cloud's centroid c and covariance S alone:
/// mean |A p - B p|² = |A c - B c|² + tr(D S Dᵀ), D = R_A - R_B.
pub struct PoseGap {
    c: [f32; 3],
    s: Matrix3<f64>,
}

impl PoseGap {
    pub fn new(pts: &[[f32; 3]]) -> PoseGap {
        let n = pts.len().max(1) as f64;
        let mut m = Vector3::<f64>::zeros();
        for p in pts {
            m += v3(*p);
        }
        m /= n;
        let mut s = Matrix3::<f64>::zeros();
        for p in pts {
            let d = v3(*p) - m;
            s += d * d.transpose();
        }
        PoseGap { c: [m[0] as f32, m[1] as f32, m[2] as f32], s: s / n }
    }

    /// RMS displacement in mm between the cloud placed by `a` and by `b`
    pub fn rms(&self, a: &Mat4, b: &Mat4) -> f64 {
        let ca = apply(a, self.c);
        let cb = apply(b, self.c);
        let dc = v3(ca) - v3(cb);
        let d = Matrix3::<f64>::from_fn(|i, j| a[i][j] - b[i][j]);
        (dc.norm_squared() + (d * self.s * d.transpose()).trace()).max(0.0).sqrt()
    }
}

#[derive(Clone)]
pub struct IcpResult {
    pub t: Mat4,
    pub fitness: f64,
    pub rmse: f64,
    pub iters: usize,
}

/// Robust point-to-plane ICP. Correspondences must have compatible normals
/// (dot >= min_dot): on thin-walled parts the nearest point is often the
/// OTHER side of the wall, and matching to it pulls the scans into each other.
/// Weights: Tukey biweight with scale = `maxd`/2 shrinking towards 3*sigma.
pub fn icp(src: &Cloud, tgt: &Cloud, init: Mat4, maxd: f32, iters: usize, min_dot: f32) -> IcpResult {
    let g = Grid::new(&tgt.p, maxd);
    let mut t = init;
    let mut last = (0.0, 0.0);
    let mut it = 0;
    let mut scale = maxd as f64;
    for k in 0..iters {
        it = k + 1;
        let corr: Vec<Option<(f64, [f64; 6], f64)>> = src
            .p
            .par_iter()
            .zip(src.n.par_iter())
            .map(|(p, n)| {
                let q = apply(&t, *p);
                let nn = rot(&t, *n);
                let (j, _) = g.nearest_compatible(&q, &nn, &tgt.n, maxd, min_dot)?;
                let qt = tgt.p[j as usize];
                let nt = tgt.n[j as usize];
                let r = ((q[0] - qt[0]) * nt[0] + (q[1] - qt[1]) * nt[1] + (q[2] - qt[2]) * nt[2]) as f64;
                // J = [ q x n , n ]
                let c = io_cross(q, nt);
                Some((r, [c[0] as f64, c[1] as f64, c[2] as f64, nt[0] as f64, nt[1] as f64, nt[2] as f64], 0.0))
            })
            .collect();
        let rs: Vec<f64> = corr.iter().flatten().map(|c| c.0.abs()).collect();
        if rs.len() < 10 {
            break;
        }
        // robust scale from the median absolute residual
        let mut srt = rs.clone();
        let mid = srt.len() / 2;
        srt.select_nth_unstable_by(mid, |a, b| a.partial_cmp(b).unwrap());
        let sigma = 1.4826 * srt[mid];
        scale = (4.685 * sigma).max(1e-4).min(maxd as f64);
        // summed over fixed chunks, then the chunk sums in order: the same rounding for any
        // thread count
        let (ata, atb, sw, se) = corr
            .par_chunks(4096)
            .map(|ch| {
                ch.iter().flatten().fold(
                    (Matrix6::<f64>::zeros(), Vector6::<f64>::zeros(), 0.0, 0.0),
                    |(mut a, mut b, mut sw, mut se), (r, j, _)| {
                        let u = r / scale;
                        if u.abs() < 1.0 {
                            let w = (1.0 - u * u).powi(2);
                            let jv = Vector6::from_row_slice(j);
                            a += w * jv * jv.transpose();
                            b += -w * r * jv;
                            sw += w;
                            se += w * r * r;
                        }
                        (a, b, sw, se)
                    },
                )
            })
            .collect::<Vec<_>>()
            .into_iter()
            .fold((Matrix6::zeros(), Vector6::zeros(), 0.0, 0.0), |x, y| (x.0 + y.0, x.1 + y.1, x.2 + y.2, x.3 + y.3));
        let Some(ch) = ata.cholesky() else { break };
        let x = ch.solve(&atb);
        let r = nalgebra::Rotation3::from_euler_angles(x[0], x[1], x[2]).into_inner();
        let dt = to_mat(&r, &Vector3::new(x[3], x[4], x[5]));
        t = crate::io::mat_mul(&dt, &t);
        last = (rs.len() as f64 / src.len() as f64, (se / sw.max(1e-12)).sqrt());
        let step = x.fixed_rows::<3>(0).norm() * 50.0 + x.fixed_rows::<3>(3).norm();
        if step < 1e-6 {
            break;
        }
    }
    let _ = scale;
    IcpResult { t, fitness: last.0, rmse: last.1, iters: it }
}

fn io_cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    crate::io::cross(a, b)
}
