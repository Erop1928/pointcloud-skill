//! align's sheet.png: one row per scan, each alone in the reference frame, and a last row
//! with the merged cloud coloured by scan, from the four views of crealityscan.py's sheets.
//! Every cell of a column has the same scale and centre, so a feature sits at the same place
//! in every row. Drawn like pcv.render: orthographic, nearest point wins, shaded by its
//! normal, the same palette.
use crate::io::{cross, dot, unit, Cloud};
use anyhow::Result;
use rayon::prelude::*;

/// pcv.PALETTE: scan i is drawn in colour i % 10
const PALETTE: [[u8; 3]; 10] = [
    [31, 119, 180], [214, 39, 40], [44, 160, 44], [255, 127, 14], [148, 103, 189],
    [140, 86, 75], [227, 119, 194], [23, 190, 207], [188, 189, 34], [127, 127, 127],
];
/// (azimuth, elevation) in degrees of the direction each column is seen from
const VIEWS: [(f32, f32); 4] = [(235.0, 28.0), (55.0, 28.0), (0.0, 90.0), (0.0, -90.0)];
/// a cell's longer side in pixels, margins included
const CELL: f32 = 420.0;
const MARGIN: f32 = 12.0;
/// a cell draws every k-th point, at most this many
const MAX_PTS: usize = 300_000;

/// one column's projection: right, up and towards-the-viewer axes, the frame's lower corner in
/// (right, up) mm, pixels per mm, cell size
struct View {
    r: [f32; 3],
    u: [f32; 3],
    f: [f32; 3],
    lo: [f32; 2],
    sc: f32,
    w: usize,
    h: usize,
}

impl View {
    /// pcv.view_basis, framed on `c`'s extent
    fn new(c: &Cloud, azim: f32, elev: f32) -> View {
        let (a, e) = (azim.to_radians(), elev.to_radians());
        let f = [e.cos() * a.cos(), e.cos() * a.sin(), e.sin()];
        let up = if f[2].abs() < 0.95 { [0.0, 0.0, 1.0] } else { [0.0, 1.0, 0.0] };
        let r = unit(cross(up, f));
        let u = cross(f, r);
        let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
        for p in &c.p {
            let x = [dot(*p, r), dot(*p, u)];
            for k in 0..2 {
                lo[k] = lo[k].min(x[k]);
                hi[k] = hi[k].max(x[k]);
            }
        }
        let ext = (hi[0] - lo[0]).max(hi[1] - lo[1]).max(1e-3);
        let sc = (CELL - 2.0 * MARGIN) / ext;
        let w = ((hi[0] - lo[0]) * sc + 2.0 * MARGIN) as usize + 1;
        let h = ((hi[1] - lo[1]) * sc + 2.0 * MARGIN) as usize + 1;
        View { r, u, f, lo, sc, w, h }
    }

    /// RGB pixels of `c`, point i coloured by `tag(i)`; a point covers 2×2 pixels, so a
    /// subsampled surface or the lattice of a voxel-averaged one draws without gaps
    fn draw(&self, c: &Cloud, tag: impl Fn(usize) -> usize) -> Vec<u8> {
        let l = unit([0.3, 0.5, 0.8]);
        let lw: [f32; 3] = std::array::from_fn(|k| l[0] * self.r[k] + l[1] * self.u[k] + l[2] * self.f[k]);
        let mut depth = vec![f32::NEG_INFINITY; self.w * self.h];
        let mut rgb = vec![255u8; self.w * self.h * 3];
        let nrm = c.has_normals();
        for i in (0..c.len()).step_by(c.len().div_ceil(MAX_PTS).max(1)) {
            let p = c.p[i];
            let x = (dot(p, self.r) - self.lo[0]) * self.sc + MARGIN;
            let y = self.h as f32 - MARGIN - (dot(p, self.u) - self.lo[1]) * self.sc;
            if x < 0.0 || y < 0.0 || x + 1.0 >= self.w as f32 || y + 1.0 >= self.h as f32 {
                continue;
            }
            let d = dot(p, self.f);
            let shade = if nrm {
                let n = c.n[i];
                let s = if dot(n, self.f) < 0.0 { -1.0 } else { 1.0 };
                0.35 + 0.65 * (s * dot(n, lw)).clamp(0.0, 1.0)
            } else {
                0.8
            };
            let base = PALETTE[tag(i) % PALETTE.len()];
            let k0 = y as usize * self.w + x as usize;
            for k in [k0, k0 + 1, k0 + self.w, k0 + self.w + 1] {
                if d > depth[k] {
                    depth[k] = d;
                    for ch in 0..3 {
                        rgb[3 * k + ch] = (base[ch] as f32 * shade).min(255.0) as u8;
                    }
                }
            }
        }
        rgb
    }
}

/// Writes the sheet of `scans` (in the reference frame, row i in colour i) and `merged`
/// (coloured by its tag), framed on `merged`.
pub fn write(path: &str, scans: &[Cloud], merged: &Cloud) -> Result<()> {
    let views: Vec<View> = VIEWS.iter().map(|&(a, e)| View::new(merged, a, e)).collect();
    let rows = scans.len() + 1;
    let cells: Vec<Vec<u8>> = (0..rows * views.len())
        .into_par_iter()
        .map(|k| {
            let (row, v) = (k / views.len(), &views[k % views.len()]);
            match scans.get(row) {
                Some(c) => v.draw(c, |_| row),
                None => v.draw(merged, |i| merged.tag.get(i).map_or(0, |&t| t.max(0) as usize)),
            }
        })
        .collect();
    // cells side by side, a grey line of one pixel between them
    let rh = views.iter().map(|v| v.h).max().unwrap_or(1);
    let x0: Vec<usize> = views.iter().scan(0, |s, v| { let x = *s; *s += v.w + 1; Some(x) }).collect();
    let w = x0[x0.len() - 1] + views[views.len() - 1].w;
    let h = rows * (rh + 1) - 1;
    let mut img = vec![255u8; w * h * 3];
    let grey = |img: &mut [u8], x: usize, y: usize| img[3 * (y * w + x)..3 * (y * w + x) + 3].copy_from_slice(&[200, 200, 200]);
    for row in 1..rows {
        (0..w).for_each(|x| grey(&mut img, x, row * (rh + 1) - 1));
    }
    for &x in &x0[1..] {
        (0..h).for_each(|y| grey(&mut img, x - 1, y));
    }
    for (k, cell) in cells.iter().enumerate() {
        let (row, col) = (k / views.len(), k % views.len());
        let v = &views[col];
        for y in 0..v.h {
            let o = 3 * ((row * (rh + 1) + y) * w + x0[col]);
            img[o..o + 3 * v.w].copy_from_slice(&cell[3 * y * v.w..3 * (y + 1) * v.w]);
        }
    }
    let mut e = png::Encoder::new(std::io::BufWriter::new(std::fs::File::create(path)?), w as u32, h as u32);
    e.set_color(png::ColorType::Rgb);
    e.set_depth(png::BitDepth::Eight);
    e.set_compression(png::Compression::Fast);
    e.write_header()?.write_image_data(&img)?;
    Ok(())
}
