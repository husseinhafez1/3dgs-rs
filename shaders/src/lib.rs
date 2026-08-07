#![no_std]

use spirv_std::glam::{Mat4, Vec3, Vec4};
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct Uniforms {
    pub model: Mat4,
    pub view: Mat4,
    pub proj: Mat4,
}

#[spirv(vertex)]
pub fn vs_main(
    #[spirv(location = 0)] position: Vec3,
    #[spirv(uniform, descriptor_set = 0, binding = 0)] uniforms: &Uniforms,
    #[spirv(position)] clip_pos: &mut Vec4,
) {
    *clip_pos = uniforms.proj * uniforms.view * uniforms.model * position.extend(1.0);
}

#[spirv(fragment)]
pub fn fs_main(frag_color: &mut Vec4) {
    *frag_color = Vec4::new(1.0, 1.0, 1.0, 1.0);
}