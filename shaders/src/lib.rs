#![no_std]

use spirv_std::spirv;
use spirv_std::glam::{Vec3, Vec4};

#[spirv(vertex)]
pub fn vs_main(
    #[spirv(location = 0)] position: Vec3,
    #[spirv(position)] clip_pos: &mut Vec4,
) {
    *clip_pos = position.extend(1.0);
}

#[spirv(fragment)]
pub fn fs_main(frag_color: &mut Vec4) {
    *frag_color = Vec4::new(1.0, 1.0, 1.0, 1.0);
}
