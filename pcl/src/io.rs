//! Reading and writing clouds: ASC/XYZ text, binary/ASCII STL, PLY (binary LE or ASCII).
use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use std::io::{BufWriter, Write};

#[derive(Clone, Default)]
pub struct Cloud {
    pub p: Vec<[f32; 3]>,
    /// empty when the source had no normals
    pub n: Vec<[f32; 3]>,
    /// optional per-point integer tag (scan id, plane label ...); empty if absent
    pub tag: Vec<i32>,
}

impl Cloud {
    pub fn len(&self) -> usize {
        self.p.len()
    }
    pub fn has_normals(&self) -> bool {
        !self.n.is_empty() && self.n.len() == self.p.len()
    }
    pub fn bbox(&self) -> ([f32; 3], [f32; 3]) {
        let mut lo = [f32::MAX; 3];
        let mut hi = [f32::MIN; 3];
        for q in &self.p {
            for k in 0..3 {
                lo[k] = lo[k].min(q[k]);
                hi[k] = hi[k].max(q[k]);
            }
        }
        (lo, hi)
    }
    pub fn subset(&self, idx: &[u32]) -> Cloud {
        Cloud {
            p: idx.iter().map(|&i| self.p[i as usize]).collect(),
            n: if self.has_normals() { idx.iter().map(|&i| self.n[i as usize]).collect() } else { vec![] },
            tag: if self.tag.len() == self.p.len() { idx.iter().map(|&i| self.tag[i as usize]).collect() } else { vec![] },
        }
    }
    pub fn append(&mut self, o: &Cloud) {
        let had_tag = !self.tag.is_empty() || self.p.is_empty();
        self.p.extend_from_slice(&o.p);
        self.n.extend_from_slice(&o.n);
        if had_tag && o.tag.len() == o.p.len() {
            self.tag.extend_from_slice(&o.tag);
        }
    }
}

pub fn read_any(path: &str) -> Result<Cloud> {
    let lower = path.to_lowercase();
    let file = std::fs::File::open(path).with_context(|| format!("open {path}"))?;
    let mm = unsafe { memmap2::Mmap::map(&file)? };
    let b: &[u8] = &mm;
    if lower.ends_with(".stl") {
        read_stl(b)
    } else if lower.ends_with(".ply") {
        read_ply(b)
    } else {
        read_text(b)
    }
}

// ------------------------------------------------------------------ text

fn parse_line(line: &[u8], out: &mut Vec<f32>) -> usize {
    let s = unsafe { std::str::from_utf8_unchecked(line) };
    let mut c = 0;
    for tok in s.split(|ch: char| ch == ' ' || ch == '\t' || ch == ',' || ch == ';' || ch == '\r') {
        if tok.is_empty() {
            continue;
        }
        match tok.parse::<f32>() {
            Ok(v) => {
                out.push(v);
                c += 1
            }
            Err(_) => return 0,
        }
    }
    c
}

pub fn read_text(b: &[u8]) -> Result<Cloud> {
    // column count from the first numeric line
    let mut cols = 0;
    for line in b.split(|&c| c == b'\n').take(50) {
        let mut tmp = vec![];
        let c = parse_line(line, &mut tmp);
        if c >= 3 {
            cols = c;
            break;
        }
    }
    if cols < 3 {
        bail!("no numeric x y z lines found");
    }
    // chunk at newlines, parse in parallel
    let nchunks = rayon::current_num_threads() * 4;
    let step = b.len() / nchunks + 1;
    let mut cuts = vec![0usize];
    for k in 1..nchunks {
        let mut i = (k * step).min(b.len());
        while i < b.len() && b[i] != b'\n' {
            i += 1;
        }
        let i = (i + 1).min(b.len());
        if i > *cuts.last().unwrap() {
            cuts.push(i);
        }
    }
    if *cuts.last().unwrap() != b.len() {
        cuts.push(b.len());
    }
    let parts: Vec<Vec<f32>> = cuts
        .par_windows(2)
        .map(|w| {
            let mut v = Vec::with_capacity((w[1] - w[0]) / 8);
            let mut row = Vec::with_capacity(8);
            for line in b[w[0]..w[1]].split(|&c| c == b'\n') {
                row.clear();
                if parse_line(line, &mut row) >= cols {
                    v.extend_from_slice(&row[..cols]);
                }
            }
            v
        })
        .collect();
    let tot: usize = parts.iter().map(|v| v.len() / cols).sum();
    let mut c = Cloud { p: Vec::with_capacity(tot), n: vec![], tag: vec![] };
    let normals = cols >= 6;
    if normals {
        c.n.reserve(tot);
    }
    for v in parts {
        for r in v.chunks_exact(cols) {
            c.p.push([r[0], r[1], r[2]]);
            if normals {
                c.n.push(unit([r[3], r[4], r[5]]));
            }
        }
    }
    Ok(c)
}

pub fn unit(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if l > 1e-20 { [v[0] / l, v[1] / l, v[2] / l] } else { [0.0, 0.0, 0.0] }
}

// ------------------------------------------------------------------- stl

/// STL -> one point per triangle CENTROID-weighted vertex set. Vertices carry the
/// face normal; voxel downsampling then averages them into vertex normals.
pub fn read_stl(b: &[u8]) -> Result<Cloud> {
    let binary = b.len() >= 84 && {
        let n = u32::from_le_bytes([b[80], b[81], b[82], b[83]]) as usize;
        84 + n * 50 == b.len()
    };
    let tris: Vec<[[f32; 3]; 3]> = if binary {
        let n = u32::from_le_bytes([b[80], b[81], b[82], b[83]]) as usize;
        (0..n)
            .into_par_iter()
            .map(|i| {
                let o = 84 + i * 50 + 12;
                let f = |k: usize| f32::from_le_bytes(b[o + 4 * k..o + 4 * k + 4].try_into().unwrap());
                [[f(0), f(1), f(2)], [f(3), f(4), f(5)], [f(6), f(7), f(8)]]
            })
            .collect()
    } else {
        let s = std::str::from_utf8(b)?;
        let mut v = vec![];
        for l in s.lines() {
            let t: Vec<&str> = l.split_whitespace().collect();
            if t.len() == 4 && t[0] == "vertex" {
                v.push([t[1].parse()?, t[2].parse()?, t[3].parse()?]);
            }
        }
        v.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect()
    };
    let mut c = Cloud::default();
    c.p.reserve(tris.len() * 3);
    c.n.reserve(tris.len() * 3);
    for t in &tris {
        let e1 = sub(t[1], t[0]);
        let e2 = sub(t[2], t[0]);
        let n = cross(e1, e2); // area-weighted
        if n == [0.0; 3] {
            continue;
        }
        for v in t {
            c.p.push(*v);
            c.n.push(n);
        }
    }
    Ok(c)
}

pub fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
pub fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
pub fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

// ------------------------------------------------------------------- ply

/// One PLY property: `ty` is the value type (the item type for a list), `count_ty` the list
/// length type, `None` for a scalar.
struct PlyProp {
    ty: String,
    name: String,
    count_ty: Option<String>,
}

struct PlyElem {
    name: String,
    count: usize,
    props: Vec<PlyProp>,
}

struct PlyHeader {
    ascii: bool,
    /// byte offset of the first data byte
    end: usize,
    elems: Vec<PlyElem>,
}

fn parse_ply_header(b: &[u8]) -> Result<PlyHeader> {
    let end = b.windows(11).position(|w| w == b"end_header\n").context("ply: no end_header")? + 11;
    let head = std::str::from_utf8(&b[..end])?;
    let mut fmt = "";
    let mut elems: Vec<PlyElem> = vec![];
    for l in head.lines() {
        let t: Vec<&str> = l.split_whitespace().collect();
        match t.as_slice() {
            ["format", f, ..] => fmt = if *f == "ascii" { "ascii" } else if *f == "binary_little_endian" { "le" } else { "be" },
            ["element", name, n] => elems.push(PlyElem { name: name.to_string(), count: n.parse()?, props: vec![] }),
            ["property", "list", cnt, ty, name] => {
                if let Some(e) = elems.last_mut() {
                    e.props.push(PlyProp { ty: ty.to_string(), name: name.to_string(), count_ty: Some(cnt.to_string()) });
                }
            }
            ["property", ty, name] => {
                if let Some(e) = elems.last_mut() {
                    e.props.push(PlyProp { ty: ty.to_string(), name: name.to_string(), count_ty: None });
                }
            }
            _ => {}
        }
    }
    if fmt == "be" {
        bail!("big-endian PLY not supported");
    }
    Ok(PlyHeader { ascii: fmt == "ascii", end, elems })
}

fn ply_size(t: &str) -> usize {
    match t {
        "char" | "uchar" | "int8" | "uint8" => 1,
        "short" | "ushort" | "int16" | "uint16" => 2,
        "double" | "float64" => 8,
        _ => 4,
    }
}

/// Little-endian value of type `ty` at the start of `b`.
fn ply_num(b: &[u8], ty: &str) -> f64 {
    match ty {
        "float" | "float32" => f32::from_le_bytes(b[..4].try_into().unwrap()) as f64,
        "double" | "float64" => f64::from_le_bytes(b[..8].try_into().unwrap()),
        "int" | "int32" => i32::from_le_bytes(b[..4].try_into().unwrap()) as f64,
        "uint" | "uint32" => u32::from_le_bytes(b[..4].try_into().unwrap()) as f64,
        "short" | "int16" => i16::from_le_bytes(b[..2].try_into().unwrap()) as f64,
        "ushort" | "uint16" => u16::from_le_bytes(b[..2].try_into().unwrap()) as f64,
        "char" | "int8" => b[0] as i8 as f64,
        _ => b[0] as f64,
    }
}

/// The vertex element: it must come first and hold scalar properties only.
fn ply_vertex_elem(h: &PlyHeader) -> Result<&PlyElem> {
    let v = h.elems.first().filter(|e| e.name == "vertex").context("ply: first element is not vertex")?;
    if v.props.iter().any(|p| p.count_ty.is_some()) {
        bail!("ply: list property in vertex element");
    }
    Ok(v)
}

pub fn read_ply(b: &[u8]) -> Result<Cloud> {
    let h = parse_ply_header(b)?;
    let vert = ply_vertex_elem(&h)?;
    let (end, nvert, props) = (h.end, vert.count, &vert.props);
    let pos = |n: &str| props.iter().position(|p| p.name == n);
    let (ix, iy, iz) = (pos("x").context("x")?, pos("y").context("y")?, pos("z").context("z")?);
    let inrm = match (pos("nx"), pos("ny"), pos("nz")) {
        (Some(a), Some(b), Some(c)) => Some((a, b, c)),
        _ => None,
    };
    let itag = pos("tag").or(pos("label")).or(pos("scalar_tag"));
    let mut c = Cloud::default();
    if h.ascii {
        let s = std::str::from_utf8(&b[end..])?;
        for l in s.lines().take(nvert) {
            let v: Vec<f64> = l.split_whitespace().map(|x| x.parse().unwrap_or(0.0)).collect();
            c.p.push([v[ix] as f32, v[iy] as f32, v[iz] as f32]);
            if let Some((a, bb, cc)) = inrm {
                c.n.push([v[a] as f32, v[bb] as f32, v[cc] as f32]);
            }
            if let Some(t) = itag {
                c.tag.push(v[t] as i32);
            }
        }
        return Ok(c);
    }
    let offs: Vec<usize> = props.iter().scan(0, |s, p| {
        let o = *s;
        *s += ply_size(&p.ty);
        Some(o)
    }).collect();
    let stride: usize = props.iter().map(|p| ply_size(&p.ty)).sum();
    let get = |row: &[u8], k: usize| ply_num(&row[offs[k]..], &props[k].ty);
    let data = &b[end..end + nvert * stride];
    c.p = data.par_chunks_exact(stride).map(|r| [get(r, ix) as f32, get(r, iy) as f32, get(r, iz) as f32]).collect();
    if let Some((a, bb, cc)) = inrm {
        c.n = data.par_chunks_exact(stride).map(|r| [get(r, a) as f32, get(r, bb) as f32, get(r, cc) as f32]).collect();
    }
    if let Some(t) = itag {
        c.tag = data.par_chunks_exact(stride).map(|r| get(r, t) as i32).collect();
    }
    Ok(c)
}

/// Faces of a PLY mesh: the `vertex_indices` / `vertex_index` list of the `face` element that
/// follows the vertex element, each polygon fan-triangulated.
fn read_ply_faces(b: &[u8], h: &PlyHeader) -> Result<Vec<[u32; 3]>> {
    let vert = ply_vertex_elem(h)?;
    let face = h.elems.get(1).filter(|e| e.name == "face").context("ply: no face element, mesh needs a mesh")?;
    let ilist = face
        .props
        .iter()
        .position(|p| p.count_ty.is_some() && (p.name == "vertex_indices" || p.name == "vertex_index"))
        .context("ply: face element has no vertex_indices list")?;
    let mut tris: Vec<[u32; 3]> = Vec::with_capacity(face.count);
    let mut fan = |poly: &[u32]| {
        for k in 1..poly.len().saturating_sub(1) {
            tris.push([poly[0], poly[k], poly[k + 1]]);
        }
    };
    if h.ascii {
        let s = std::str::from_utf8(&b[h.end..])?;
        let mut poly: Vec<u32> = vec![];
        for l in s.lines().skip(vert.count).take(face.count) {
            // a line holds the scalar properties and lists in header order
            let mut it = l.split_whitespace();
            for (k, p) in face.props.iter().enumerate() {
                if p.count_ty.is_none() {
                    it.next();
                    continue;
                }
                let n: usize = it.next().context("ply: short face line")?.parse()?;
                if k != ilist {
                    // another list (texcoord floats, …): skip its items unparsed
                    for _ in 0..n {
                        it.next().context("ply: short face line")?;
                    }
                    continue;
                }
                poly.clear();
                for _ in 0..n {
                    poly.push(it.next().context("ply: short face line")?.parse()?);
                }
                fan(&poly);
            }
        }
        return Ok(tris);
    }
    let mut o = h.end + vert.count * vert.props.iter().map(|p| ply_size(&p.ty)).sum::<usize>();
    let mut poly: Vec<u32> = vec![];
    for _ in 0..face.count {
        for (k, p) in face.props.iter().enumerate() {
            let Some(cty) = &p.count_ty else {
                o += ply_size(&p.ty);
                continue;
            };
            if o + ply_size(cty) > b.len() {
                bail!("ply: truncated face data");
            }
            let n = ply_num(&b[o..], cty) as usize;
            o += ply_size(cty);
            let sz = ply_size(&p.ty);
            if o + n * sz > b.len() {
                bail!("ply: truncated face data");
            }
            if k == ilist {
                poly.clear();
                poly.extend((0..n).map(|j| ply_num(&b[o + j * sz..], &p.ty) as u32));
                fan(&poly);
            }
            o += n * sz;
        }
    }
    Ok(tris)
}

/// A mesh for `pcl mesh`: its vertices and triangles as indices into them. An STL is a triangle
/// soup (three vertices per triangle); a PLY needs a face element.
pub fn read_mesh(path: &str) -> Result<(Cloud, Vec<[u32; 3]>)> {
    let lower = path.to_lowercase();
    let file = std::fs::File::open(path).with_context(|| format!("open {path}"))?;
    let mm = unsafe { memmap2::Mmap::map(&file)? };
    let b: &[u8] = &mm;
    if lower.ends_with(".stl") {
        let c = read_stl(b)?;
        let tris = (0..c.len() as u32 / 3).map(|i| [3 * i, 3 * i + 1, 3 * i + 2]).collect();
        Ok((c, tris))
    } else if lower.ends_with(".ply") {
        let h = parse_ply_header(b)?;
        let tris = read_ply_faces(b, &h)?;
        Ok((read_ply(b)?, tris))
    } else {
        bail!("{path}: mesh needs an STL or PLY mesh")
    }
}

/// Binary little-endian PLY: x y z [nx ny nz] [int tag]. CloudCompare, MeshLab and numpy read it.
pub fn write_ply(path: &str, c: &Cloud) -> Result<()> {
    let f = std::fs::File::create(path).with_context(|| format!("create {path}"))?;
    let mut w = BufWriter::with_capacity(1 << 22, f);
    let nrm = c.has_normals();
    let tag = c.tag.len() == c.p.len() && !c.p.is_empty();
    write!(w, "ply\nformat binary_little_endian 1.0\nelement vertex {}\n", c.len())?;
    write!(w, "property float x\nproperty float y\nproperty float z\n")?;
    if nrm {
        write!(w, "property float nx\nproperty float ny\nproperty float nz\n")?;
    }
    if tag {
        write!(w, "property int tag\n")?;
    }
    write!(w, "end_header\n")?;
    let stride = 12 + if nrm { 12 } else { 0 } + if tag { 4 } else { 0 };
    let mut buf = vec![0u8; c.len() * stride];
    buf.par_chunks_exact_mut(stride).enumerate().for_each(|(i, r)| {
        let mut o = 0;
        for k in 0..3 {
            r[o..o + 4].copy_from_slice(&c.p[i][k].to_le_bytes());
            o += 4;
        }
        if nrm {
            for k in 0..3 {
                r[o..o + 4].copy_from_slice(&c.n[i][k].to_le_bytes());
                o += 4;
            }
        }
        if tag {
            r[o..o + 4].copy_from_slice(&c.tag[i].to_le_bytes());
        }
    });
    w.write_all(&buf)?;
    Ok(())
}

// ------------------------------------------------------------- transforms

pub type Mat4 = [[f64; 4]; 4];

pub fn identity() -> Mat4 {
    let mut m = [[0.0; 4]; 4];
    for i in 0..4 {
        m[i][i] = 1.0;
    }
    m
}

pub fn mat_mul(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut m = [[0.0; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            for k in 0..4 {
                m[i][j] += a[i][k] * b[k][j];
            }
        }
    }
    m
}

pub fn read_mat(path: &str) -> Result<Mat4> {
    let s = std::fs::read_to_string(path)?;
    let v: Vec<f64> = s
        .split(|c: char| c.is_whitespace() || c == ',' || c == '[' || c == ']')
        .filter(|t| !t.is_empty())
        .filter_map(|t| t.parse().ok())
        .collect();
    if v.len() < 16 {
        bail!("{path}: need 16 numbers, got {}", v.len());
    }
    let mut m = [[0.0; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            m[i][j] = v[i * 4 + j];
        }
    }
    Ok(m)
}

pub fn mat_str(m: &Mat4) -> String {
    m.iter()
        .map(|r| r.iter().map(|x| format!("{x:.9}")).collect::<Vec<_>>().join(" "))
        .collect::<Vec<_>>()
        .join("\n")
}

pub fn transform(c: &mut Cloud, m: &Mat4) {
    let m32: [[f32; 4]; 4] = std::array::from_fn(|i| std::array::from_fn(|j| m[i][j] as f32));
    c.p.par_iter_mut().for_each(|q| {
        let (x, y, z) = (q[0] as f64, q[1] as f64, q[2] as f64);
        *q = [
            (m[0][0] * x + m[0][1] * y + m[0][2] * z + m[0][3]) as f32,
            (m[1][0] * x + m[1][1] * y + m[1][2] * z + m[1][3]) as f32,
            (m[2][0] * x + m[2][1] * y + m[2][2] * z + m[2][3]) as f32,
        ];
    });
    c.n.par_iter_mut().for_each(|q| {
        let r = &m32;
        *q = [
            r[0][0] * q[0] + r[0][1] * q[1] + r[0][2] * q[2],
            r[1][0] * q[0] + r[1][1] * q[1] + r[1][2] * q[2],
            r[2][0] * q[0] + r[2][1] * q[1] + r[2][2] * q[2],
        ];
    });
}
