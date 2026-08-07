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
pub struct GpuSplat {
    pub centroid_opacity: Vec4,
    pub scale: Vec4,
    pub rotation: Vec4,
}

fn eval_sh(sh: &SplatSh, dir: Vec3) -> Vec3 {
    let c = |i: usize| sh.coeffs[i].truncate();

    let x = dir.x;
    let y = dir.y;
    let z = dir.z;

    let mut rgb = SH_C0 * c(0);

    rgb = rgb
        - SH_C1 * y * c(1)
        + SH_C1 * z * c(2)
        - SH_C1 * x * c(3);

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
        + SH_C3_3
            * z
            * (2.0 * zz - 3.0 * xx - 3.0 * yy)
            * c(12)
        + SH_C3_4
            * x
            * (4.0 * zz - xx - yy)
            * c(13)
        + SH_C3_5
            * z
            * (xx - yy)
            * c(14)
        + SH_C3_6
            * x
            * (xx - 3.0 * yy)
            * c(15);

    (rgb + Vec3::splat(0.5))
        .clamp(Vec3::ZERO, Vec3::ONE)
}

fn build_covariance(splat: &GpuSplat) -> Mat3 {
    let q = splat.rotation.normalize();

    let w = q.x;
    let x = q.y;
    let y = q.z;
    let z = q.w;

    let rotation = Mat3::from_cols(
        Vec3::new(
            1.0 - 2.0 * y * y - 2.0 * z * z,
            2.0 * x * y + 2.0 * w * z,
            2.0 * x * z - 2.0 * w * y,
        ),
        Vec3::new(
            2.0 * x * y - 2.0 * w * z,
            1.0 - 2.0 * x * x - 2.0 * z * z,
            2.0 * y * z + 2.0 * w * x,
        ),
        Vec3::new(
            2.0 * x * z + 2.0 * w * y,
            2.0 * y * z - 2.0 * w * x,
            1.0 - 2.0 * x * x - 2.0 * y * y,
        ),
    );

    let sigma = Vec3::new(
        unsafe {
            core::intrinsics::expf32(splat.scale.x)
        },
        unsafe {
            core::intrinsics::expf32(splat.scale.y)
        },
        unsafe {
            core::intrinsics::expf32(splat.scale.z)
        },
    );

    let scale = Mat3::from_diagonal(sigma);

    let rs = rotation * scale;

    let covariance = rs * rs.transpose();

    // let flip =
    //     Mat3::from_diagonal(
    //         Vec3::new(
    //             1.0,
    //             -1.0,
    //             1.0,
    //         ),
    //     );

    // flip * covariance * flip
    covariance
}

#[spirv(vertex)]
pub fn vs_main(
    #[spirv(location = 0)]
    quad_offset: Vec2,

    #[spirv(instance_index)]
    instance_index: i32,

    #[spirv(
        uniform,
        descriptor_set = 0,
        binding = 0
    )]
    uniforms: &Uniforms,

    #[spirv(
        storage_buffer,
        descriptor_set = 0,
        binding = 1
    )]
    sh_coeffs: &[SplatSh],

    #[spirv(
        storage_buffer,
        descriptor_set = 0,
        binding = 2
    )]
    splats: &[GpuSplat],

    #[spirv(
        storage_buffer,
        descriptor_set = 0,
        binding = 3
    )]
    sorted_indices: &[u32],

    #[spirv(position)]
    clip_pos: &mut Vec4,

    #[spirv(location = 0)]
    out_color: &mut Vec4,

    #[spirv(location = 1)]
    out_local: &mut Vec2,
) {
    let idx =
        sorted_indices[instance_index as usize]
            as usize;

    let splat =
        &splats[idx];

    let position =
        splat.centroid_opacity.truncate();

    let world_pos =
        uniforms.model
            * position.extend(1.0);

    let view_pos =
        uniforms.view
            * world_pos;

    let clip_center =
        uniforms.proj
            * view_pos;

    let viewport_w =
        uniforms.viewport.x;

    let viewport_h =
        uniforms.viewport.y;

    if clip_center.w <= 0.0
        || view_pos.z >= -0.001
        || viewport_w <= 0.0
        || viewport_h <= 0.0
    {
        *clip_pos =
            Vec4::new(
                2.0,
                2.0,
                2.0,
                1.0,
            );

        *out_color =
            Vec4::ZERO;

        *out_local =
            quad_offset;

        return;
    }

    let direction =
        (
            world_pos.truncate()
                - uniforms.camera_pos.truncate()
        )
            .normalize();

    let rgb =
        eval_sh(
            &sh_coeffs[idx],
            direction,
        );

    let covariance =
        build_covariance(splat);

    let fx =
        uniforms.proj.x_axis.x
            * viewport_w
            * 0.5;

    let fy =
        uniforms.proj.y_axis.y
            * viewport_h
            * 0.5;

    let z =
        view_pos.z;

    let z2 =
        z * z;

    let jacobian =
        Mat3::from_cols(
            Vec3::new(
                -fx / z,
                0.0,
                0.0,
            ),
            Vec3::new(
                0.0,
                -fy / z,
                0.0,
            ),
            Vec3::new(
                fx * view_pos.x / z2,
                fy * view_pos.y / z2,
                0.0,
            ),
        );

    let view_linear =
        Mat3::from_cols(
            uniforms.view.x_axis.truncate(),
            uniforms.view.y_axis.truncate(),
            uniforms.view.z_axis.truncate(),
        );

    let transform =
        jacobian * view_linear;

    let covariance_2d =
        transform
            * covariance
            * transform.transpose();

    let a =
        covariance_2d.x_axis.x + 0.3;

    let b =
        covariance_2d.y_axis.x;

    let d =
        covariance_2d.y_axis.y + 0.3;

    let determinant =
        a * d - b * b;

    let mid =
        0.5 * (a + d);

    let radius =
        unsafe {
            core::intrinsics::sqrtf32(
                (
                    mid * mid
                        - determinant
                )
                    .max(0.0),
            )
        };

    let lambda1 =
        (mid + radius)
            .max(0.01);

    let lambda2 =
        (mid - radius)
            .max(0.01);

    let axis_direction_1 =
        if b.abs() > 0.00001 {
            Vec2::new(
                b,
                lambda1 - a,
            )
                .normalize()
        } else if a >= d {
            Vec2::new(
                1.0,
                0.0,
            )
        } else {
            Vec2::new(
                0.0,
                1.0,
            )
        };

    let axis_direction_2 =
        Vec2::new(
            -axis_direction_1.y,
            axis_direction_1.x,
        );

    let axis1 =
        axis_direction_1
            * (
                3.0
                    * unsafe {
                        core::intrinsics::sqrtf32(
                            lambda1,
                        )
                    }
            );

    let axis2 =
        axis_direction_2
            * (
                3.0
                    * unsafe {
                        core::intrinsics::sqrtf32(
                            lambda2,
                        )
                    }
            );

    let pixel_offset =
        quad_offset.x * axis1
            + quad_offset.y * axis2;

    let ndc_offset =
        Vec2::new(
            pixel_offset.x
                / (viewport_w * 0.5),
            pixel_offset.y
                / (viewport_h * 0.5),
        );

    let ndc =
        clip_center.truncate()
            / clip_center.w;

    *clip_pos =
        Vec4::new(
            ndc.x + ndc_offset.x,
            ndc.y + ndc_offset.y,
            ndc.z,
            1.0,
        );

    let opacity =
        1.0
            / (
                1.0
                    + unsafe {
                        core::intrinsics::expf32(
                            -splat.centroid_opacity.w,
                        )
                    }
            );

    *out_color =
        Vec4::new(
            rgb.x,
            rgb.y,
            rgb.z,
            opacity,
        );

    *out_local =
        quad_offset;
}

#[spirv(fragment)]
pub fn fs_main(
    #[spirv(location = 0)]
    in_color: Vec4,

    #[spirv(location = 1)]
    in_local: Vec2,

    frag_color: &mut Vec4,
) {
    let power =
        -0.5
            * 3.0
            * 3.0
            * in_local.dot(in_local);

    if power < -9.0 {
        *frag_color =
            Vec4::ZERO;
        return;
    }

    let alpha =
        (
            in_color.w
                * unsafe {
                    core::intrinsics::expf32(
                        power,
                    )
                }
        )
            .min(0.99);

    if alpha < 0.001 {
        *frag_color =
            Vec4::ZERO;
        return;
    }

    *frag_color =
        Vec4::new(
            in_color.x,
            in_color.y,
            in_color.z,
            alpha,
        );
}