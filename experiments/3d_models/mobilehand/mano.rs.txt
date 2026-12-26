//! MANO hand model in pure Rust (linear blend skinning only).
//!
//! Reads `mano_right.bin` (exported from MANO_RIGHT.pkl by
//! experiments/3d_models/mobilehand/export_lab_data.py). Given the 39 numbers
//! that MobileHand predicts (scale, tx, ty, rvec, beta[10], ang[23]) it
//! returns the 21 joints in millimetres (MANO units * 1000), in the same
//! layout as MobileHand's PyTorch code, and the 778 mesh vertices in
//! millimetres for the wireframe. Faces (MNH2 files) are the MANO triangles.
//! No torch, no Python, no DLL.

use std::path::Path;

pub struct Mano {
    v: Vec<f32>,    // 778 * 3
    s: Vec<f32>,    // 778 * 3 * 10
    p: Vec<f32>,    // 135 * 778 * 3
    j: Vec<f32>,    // 16 * 778
    w: Vec<f32>,    // 778 * 16
    k: [i32; 16],   // parents (-1 for root)
    z: Vec<f32>,    // 23 * 45
    ft: [usize; 5], // fingertip vertex ids
    remap: [usize; 21],
    faces: Vec<[u32; 3]>, // 1538 triangles (empty in old MNH1 files)
}

const NV: usize = 778;
const NJ: usize = 16;

fn r32(b: &[u8], o: usize) -> f32 {
    f32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
fn i32le(b: &[u8], o: usize) -> i32 {
    i32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

impl Mano {
    pub fn load(path: &Path) -> Result<Mano, String> {
        let b = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        if b.len() < 4 + 28 || (&b[..4] != b"MNH1" && &b[..4] != b"MNH2") {
            return Err("bad mano_right.bin (run export_lab_data.py)".into());
        }
        let with_faces = &b[..4] == b"MNH2";
        let hdr: Vec<usize> = (0..7).map(|i| i32le(&b, 4 + i * 4) as usize).collect();
        if hdr != [NV, NJ, 10, 16, 135, 23, 45] {
            return Err(format!("unexpected mano header {hdr:?}"));
        }
        let o = &mut (4 + 28);
        let take = |n: usize, o: &mut usize| -> Vec<f32> {
            let mut v = Vec::with_capacity(n);
            for i in 0..n {
                v.push(r32(&b, *o + i * 4));
            }
            *o += n * 4;
            v
        };
        let v = take(NV * 3, o);
        let s = take(NV * 3 * 10, o);
        let p = take(135 * NV * 3, o);
        let j = take(NJ * NV, o);
        let w = take(NV * NJ, o);
        let mut k = [0i32; 16];
        for (i, item) in k.iter_mut().enumerate() {
            *item = i32le(&b, *o + i * 4);
        }
        *o += 16 * 4;
        let z = take(23 * 45, o);
        let mut ft = [0usize; 5];
        for (i, item) in ft.iter_mut().enumerate() {
            *item = i32le(&b, *o + i * 4).max(0) as usize;
        }
        *o += 5 * 4;
        let mut remap = [0usize; 21];
        for (i, item) in remap.iter_mut().enumerate() {
            *item = i32le(&b, *o + i * 4).max(0) as usize;
        }
        *o += 21 * 4;
        let mut faces = Vec::new();
        if with_faces && *o + 4 <= b.len() {
            let nf = i32le(&b, *o) as usize;
            *o += 4;
            if nf > 0 && *o + nf * 12 <= b.len() {
                faces.reserve(nf);
                for i in 0..nf {
                    let f = [
                        i32le(&b, *o + i * 12).max(0) as u32,
                        i32le(&b, *o + i * 12 + 4).max(0) as u32,
                        i32le(&b, *o + i * 12 + 8).max(0) as u32,
                    ];
                    if f[0] < NV as u32 && f[1] < NV as u32 && f[2] < NV as u32 {
                        faces.push(f);
                    }
                }
            }
        }
        Ok(Mano { v, s, p, j, w, k, z, ft, remap, faces })
    }

    /// MANO mesh triangles (1538 for the right hand; empty in MNH1 files).
    pub fn faces(&self) -> &[[u32; 3]] {
        &self.faces
    }

    /// Rotation matrix (row-major) from an axis-angle vector, same epsilon
    /// and formula as MobileHand's batch_rodrigues.
    fn rodrigues(r: &[f32; 3]) -> [[f32; 3]; 3] {
        let v = [r[0] + 1e-8, r[1] + 1e-8, r[2] + 1e-8];
        let angle = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        let (s, c) = angle.sin_cos();
        let inv = if angle > 1e-12 { 1.0 / angle } else { 0.0 };
        let (x, y, z) = (r[0] * inv, r[1] * inv, r[2] * inv);
        let kv = [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]];
        let mut k2 = [[0.0f32; 3]; 3];
        for i in 0..3 {
            for j0 in 0..3 {
                k2[i][j0] = (0..3).map(|t| kv[i][t] * kv[t][j0]).sum();
            }
        }
        let mut out = [[0.0f32; 3]; 3];
        for i in 0..3 {
            for j0 in 0..3 {
                let eye = if i == j0 { 1.0 } else { 0.0 };
                out[i][j0] = eye + s * kv[i][j0] + (1.0 - c) * k2[i][j0];
            }
        }
        out
    }

    /// 21 joints in millimetres from MobileHand's 39 parameters
    /// (scale, tx, ty, global rvec, beta 10, angles 23). Unshifted: the middle
    /// knuckle (joint 9) is not subtracted here.
    pub fn joints(&self, params: &[f32; 39]) -> [[f32; 3]; 21] {
        self.solve(params).0
    }

    /// 778 mesh vertices in millimetres, same LBS as `joints`.
    #[allow(dead_code)]
    pub fn vertices(&self, params: &[f32; 39]) -> Vec<[f32; 3]> {
        self.solve(params).1
    }

    /// Both at once (one LBS pass).
    pub fn solve(&self, params: &[f32; 39]) -> ([[f32; 3]; 21], Vec<[f32; 3]>) {
        let rvec = [params[3], params[4], params[5]];
        let beta = &params[6..16];
        let ang = &params[16..39];

        // 23 joint angles x Z (23 x 45) -> 15 joints x 3 axis-angle values.
        let mut pose = [[0.0f32; 3]; 15];
        for (j, pj) in pose.iter_mut().enumerate() {
            for (d, val) in pj.iter_mut().enumerate() {
                let c = j * 3 + d;
                let mut acc = 0.0f32;
                for (a, aa) in ang.iter().enumerate() {
                    acc += aa * self.z[a * 45 + c];
                }
                *val = acc;
            }
        }
        // full pose: root rotation + 15 joints
        let mut full = [[0.0f32; 3]; 16];
        full[0] = rvec;
        for j in 0..15 {
            full[j + 1] = pose[j];
        }

        // shape blend shapes
        let mut v_shaped = vec![0.0f32; NV * 3];
        for i in 0..NV * 3 {
            let mut acc = self.v[i];
            for l in 0..10 {
                acc += beta[l] * self.s[i * 10 + l];
            }
            v_shaped[i] = acc;
        }
        // rest joints
        let mut j_rest = [[0.0f32; 3]; NJ];
        for (j, jr) in j_rest.iter_mut().enumerate() {
            for (t, val) in jr.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                for i in 0..NV {
                    acc += self.j[j * NV + i] * v_shaped[i * 3 + t];
                }
                *val = acc;
            }
        }
        // rotation matrices
        let mut rm = [[[0.0f32; 3]; 3]; NJ];
        for (j, r) in rm.iter_mut().enumerate() {
            *r = Self::rodrigues(&full[j]);
        }
        // pose blend shapes (joints 1..15, row-major 9 values each = 135)
        let mut pf = [0.0f32; 135];
        for j in 1..NJ {
            for r in 0..3 {
                for c in 0..3 {
                    pf[(j - 1) * 9 + r * 3 + c] = rm[j][r][c] - if r == c { 1.0 } else { 0.0 };
                }
            }
        }
        let mut v_posed = vec![0.0f32; NV * 3];
        for i in 0..NV * 3 {
            let mut acc = 0.0f32;
            for (k, pk) in pf.iter().enumerate() {
                acc += pk * self.p[k * NV * 3 + i];
            }
            v_posed[i] = v_shaped[i] + acc;
        }
        // rigid transforms (4x4 row-major) and chain
        let mut chain = [[[0.0f32; 4]; 4]; NJ];
        for j in 0..NJ {
            let parent = self.k[j];
            let rel = if parent < 0 {
                j_rest[j]
            } else {
                let p = j_rest[parent as usize];
                [j_rest[j][0] - p[0], j_rest[j][1] - p[1], j_rest[j][2] - p[2]]
            };
            let mut m = [[0.0f32; 4]; 4];
            for r in 0..3 {
                for c in 0..3 {
                    m[r][c] = rm[j][r][c];
                }
                m[r][3] = rel[r];
            }
            m[3][3] = 1.0;
            if parent < 0 {
                chain[j] = m;
            } else {
                chain[j] = mat4_mul(&chain[parent as usize], &m);
            }
        }
        // A_j: last column = t - R * j_rest
        let mut a_mat = [[[0.0f32; 4]; 4]; NJ];
        for j in 0..NJ {
            a_mat[j] = chain[j];
            let r = &chain[j];
            let jr = j_rest[j];
            for row in 0..3 {
                let rj = r[row][0] * jr[0] + r[row][1] * jr[1] + r[row][2] * jr[2];
                a_mat[j][row][3] = r[row][3] - rj;
            }
        }
        // vertices skinning
        let mut verts = vec![0.0f32; NV * 3];
        for i in 0..NV {
            let pv = [v_posed[i * 3], v_posed[i * 3 + 1], v_posed[i * 3 + 2], 1.0];
            let mut acc = [0.0f32; 3];
            for j in 0..NJ {
                let w = self.w[i * NJ + j];
                if w == 0.0 {
                    continue;
                }
                for row in 0..3 {
                    let s = a_mat[j][row][0] * pv[0]
                        + a_mat[j][row][1] * pv[1]
                        + a_mat[j][row][2] * pv[2]
                        + a_mat[j][row][3];
                    acc[row] += w * s;
                }
            }
            verts[i * 3..i * 3 + 3].copy_from_slice(&acc);
        }
        // 16 posed joints + 5 fingertip vertices, then remap to 21, in mm
        let mut jall = [[0.0f32; 3]; 21];
        for j in 0..NJ {
            jall[j] = [chain[j][0][3], chain[j][1][3], chain[j][2][3]];
        }
        for (k, &vi) in self.ft.iter().enumerate() {
            let vi = vi.min(NV - 1);
            jall[NJ + k] = [verts[vi * 3], verts[vi * 3 + 1], verts[vi * 3 + 2]];
        }
        let mut out = [[0.0f32; 3]; 21];
        for (i, &ri) in self.remap.iter().enumerate() {
            let p = jall[ri.min(20)];
            out[i] = [p[0] * 1000.0, p[1] * 1000.0, p[2] * 1000.0];
        }
        let mut vout = Vec::with_capacity(NV);
        for i in 0..NV {
            vout.push([verts[i * 3] * 1000.0, verts[i * 3 + 1] * 1000.0, verts[i * 3 + 2] * 1000.0]);
        }
        (out, vout)
    }
}

fn mat4_mul(a: &[[f32; 4]; 4], b: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut o = [[0.0f32; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            o[i][j] = (0..4).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    o
}

/// 2D keypoints on the 224x224 crop (MobileHand `keypt` in compute_results):
///   keypt = joint_image.xy * scale + trans
/// where `joint_image` is the MANO joint (mm) and NOT shifted to joint 9.
/// For freihand (`stb_dataset = false`) the root midpoint rule does not run,
/// so `joints_mm` is used as returned by `Mano::joints`.
pub fn keypoints_2d(joints_mm: &[[f32; 3]; 21], params: &[f32; 39]) -> [[f32; 2]; 21] {
    let (s, tx, ty) = (params[0], params[1], params[2]);
    let mut k = [[0.0f32; 2]; 21];
    for i in 0..21 {
        k[i] = [joints_mm[i][0] * s + tx, joints_mm[i][1] * s + ty];
    }
    k
}

#[allow(dead_code)]
/// Shift joints so the middle knuckle (joint 9) is the origin (as MobileHand does).
pub fn shift_to_knuckle(joints_mm: &[[f32; 3]; 21]) -> [[f32; 3]; 21] {
    let c = joints_mm[9];
    let mut out = [[0.0f32; 3]; 21];
    for i in 0..21 {
        out[i] = [joints_mm[i][0] - c[0], joints_mm[i][1] - c[1], joints_mm[i][2] - c[2]];
    }
    out
}

/// Palm length (wrist to middle knuckle) in millimetres.
pub fn palm_mm(joints_mm: &[[f32; 3]; 21]) -> f32 {
    let (dx, dy, dz) = (
        joints_mm[9][0] - joints_mm[0][0],
        joints_mm[9][1] - joints_mm[0][1],
        joints_mm[9][2] - joints_mm[0][2],
    );
    (dx * dx + dy * dy + dz * dz).sqrt()
}
