#![no_std]

use spirv_std::glam::{Mat4, Vec3, Vec4};
use spirv_std::spirv;

const SH_C0: f32 = 0.282_094_79;
const SH_C1: f32 = 0.488_602_51;

const SH_C2_0: f32 = 1.092_548_43;
const SH_C2_1: f32 = -1.092_548_43;
const SH_C2_2: f32 = 0.315_391_57;
const SH_C2_3: f32 = -1.092_548_43;
const SH_C2_4: f32 = 0.546_274_2;

const SH_C3_0: f32 = -0.590_043_6;
const SH_C3_1: f32 = 2.890_611_4;
const SH_C3_2: f32 = -0.457_045_8;
const SH_C3_3: f32 = 0.373_176_33;
const SH_C3_4: f32 = -0.457_045_8;
const SH_C3_5: f32 = 1.445_305_7;
const SH_C3_6: f32 = -0.590_043_6;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct Uniforms {
    pub model: Mat4,
    pub view: Mat4,
    pub proj: Mat4,
    pub camera_pos: Vec4,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct SplatSh {
    pub coeffs: [Vec4; 16],
}

fn eval_sh(sh: &SplatSh, dir: Vec3) -> Vec3 {
    let c = |i: usize| sh.coeffs[i].truncate();

    let mut rgb = SH_C0 * c(0);

    let x = dir.x;
    let y = dir.y;
    let z = dir.z;
    rgb = rgb - SH_C1 * y * c(1) + SH_C1 * z * c(2) - SH_C1 * x * c(3);

    let xx = x * x;
    let yy = y * y;
    let zz = z * z;
    let xy = x * y;
    let yz = y * z;
    let xz = x * z;

    rgb = rgb
        + SH_C2_0 * xy * c(4)
        + SH_C2_1 * yz * c(5)
        + SH_C2_2 * (2.0 * zz - xx - yy) * c(6)
        + SH_C2_3 * xz * c(7)
        + SH_C2_4 * (xx - yy) * c(8);

    rgb = rgb
        + SH_C3_0 * y * (3.0 * xx - yy) * c(9)
        + SH_C3_1 * xy * z * c(10)
        + SH_C3_2 * y * (4.0 * zz - xx - yy) * c(11)
        + SH_C3_3 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * c(12)
        + SH_C3_4 * x * (4.0 * zz - xx - yy) * c(13)
        + SH_C3_5 * z * (xx - yy) * c(14)
        + SH_C3_6 * x * (xx - 3.0 * yy) * c(15);

    (rgb + Vec3::splat(0.5)).clamp(Vec3::ZERO, Vec3::ONE)
}

#[spirv(vertex)]
pub fn vs_main(
    #[spirv(vertex_index)] vertex_index: i32,
    #[spirv(location = 0)] position: Vec3,
    #[spirv(uniform, descriptor_set = 0, binding = 0)] uniforms: &Uniforms,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] sh_coeffs: &[SplatSh],
    #[spirv(position)] clip_pos: &mut Vec4,
    #[spirv(location = 0)] out_color: &mut Vec4,
) {
    let world_pos = uniforms.model * position.extend(1.0);
    *clip_pos = uniforms.proj * uniforms.view * world_pos;

    let dir = (world_pos.truncate() - uniforms.camera_pos.truncate()).normalize();
    let sh = &sh_coeffs[vertex_index as usize];
    let rgb = eval_sh(sh, dir);

    *out_color = rgb.extend(1.0);
}

#[spirv(fragment)]
pub fn fs_main(#[spirv(location = 0)] in_color: Vec4, frag_color: &mut Vec4) {
    *frag_color = in_color;
}