#![no_std]
#![feature(core_intrinsics)]

use spirv_std::glam::{Mat3, Mat4, Vec2, Vec3, Vec4};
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
    pub viewport: Vec4,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct SplatSh {
    pub coeffs: [Vec4; 16],
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct SplatCov {
    pub row0: Vec4,
    pub row1: Vec4,
    pub row2: Vec4,
}

fn cov_to_mat3(c: &SplatCov) -> Mat3 {
    Mat3::from_cols(c.row0.truncate(), c.row1.truncate(), c.row2.truncate())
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
    #[spirv(location = 0)] quad_offset: Vec2,
    #[spirv(location = 1)] splat_position: Vec3,
    #[spirv(instance_index)] instance_index: i32,
    #[spirv(uniform, descriptor_set = 0, binding = 0)] uniforms: &Uniforms,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] sh_coeffs: &[SplatSh],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] covariances: &[SplatCov],
    #[spirv(position)] clip_pos: &mut Vec4,
    #[spirv(location = 0)] out_color: &mut Vec4,
    #[spirv(location = 1)] out_local: &mut Vec2,
) {
    let idx = instance_index as usize;

    let world_pos = uniforms.model * splat_position.extend(1.0);
    let view_pos = uniforms.view * world_pos;
    let clip_center = uniforms.proj * view_pos;

    let dir = (world_pos.truncate() - uniforms.camera_pos.truncate()).normalize();
    let rgb = eval_sh(&sh_coeffs[idx], dir);

    let sigma = cov_to_mat3(&covariances[idx]);

    let m = Mat3::from_cols(
        uniforms.view.x_axis.truncate(),
        uniforms.view.y_axis.truncate(),
        uniforms.view.z_axis.truncate(),
    );
    let sigma_eye = m * sigma * m.transpose();

    let viewport_w = uniforms.viewport.x;
    let viewport_h = uniforms.viewport.y;

    let fx = viewport_w * uniforms.proj.x_axis.x * 0.5;
    let fy = viewport_h * uniforms.proj.y_axis.y * 0.5;

    let tx = view_pos.x;
    let ty = view_pos.y;
    let tz = (-view_pos.z).max(1e-4);
    let tz2 = tz * tz;

    // Jacobian of the perspective projection, linearized at the eye-space
    // centroid (Zwicker et al. 2001, EWA Volume Splatting).
    let j = Mat3::from_cols(
        Vec3::new(fx / tz, 0.0, 0.0),
        Vec3::new(0.0, fy / tz, 0.0),
        Vec3::new(-fx * tx / tz2, -fy * ty / tz2, 0.0),
    );

    let sigma_screen_full = j * sigma_eye * j.transpose();

    // Top-left 2x2 block is the screen-space covariance. +0.3 on the
    // diagonal is a small low-pass filter so sub-pixel splats don't
    // vanish/flicker — same trick the reference rasterizer uses.
    let a = sigma_screen_full.x_axis.x + 0.3;
    let b = sigma_screen_full.y_axis.x;
    let c = sigma_screen_full.y_axis.y + 0.3;

    // Eigen-decomposition of the 2x2 covariance: eigenvalues give the
    // ellipse's variances along its axes, eigenvectors give orientation.
    let mid = 0.5 * (a + c);
    let discriminant = (mid * mid - (a * c - b * b)).max(0.1);
    let radius = unsafe { core::intrinsics::sqrtf32(discriminant) };
    let lambda1 = mid + radius;
    let lambda2 = (mid - radius).max(0.0);

    let eig_dir = if b.abs() > 1e-6 {
        Vec2::new(b, lambda1 - a).normalize()
    } else if a >= c {
        Vec2::new(1.0, 0.0)
    } else {
        Vec2::new(0.0, 1.0)
    };
    let minor_dir = Vec2::new(-eig_dir.y, eig_dir.x);

    // 3 standard deviations covers ~99% of the Gaussian's mass; that's the
    // quad's half-extent along each axis.
    let major_axis = eig_dir * (3.0 * unsafe { core::intrinsics::sqrtf32(lambda1) });
    let minor_axis = minor_dir * (3.0 * unsafe { core::intrinsics::sqrtf32(lambda2) });

    let pixel_offset = major_axis * quad_offset.x + minor_axis * quad_offset.y;
    let ndc_offset = Vec2::new(
        pixel_offset.x / (viewport_w * 0.5),
        pixel_offset.y / (viewport_h * 0.5),
    );

    *clip_pos = clip_center + Vec4::new(ndc_offset.x, ndc_offset.y, 0.0, 0.0) * clip_center.w;

    *out_color = rgb.extend(1.0);
    *out_local = quad_offset;
}

#[spirv(fragment)]
pub fn fs_main(
    #[spirv(location = 0)] in_color: Vec4,
    #[spirv(location = 1)] in_local: Vec2,
    frag_color: &mut Vec4,
) {
    let d = in_local * 3.0;
    let power = -0.5 * d.dot(d);
    let alpha = unsafe { core::intrinsics::expf32(power) };
    *frag_color = Vec4::new(in_color.x, in_color.y, in_color.z, in_color.w * alpha);
}