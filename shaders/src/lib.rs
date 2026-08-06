#![no_std]

use spirv_std::spirv;
use spirv_std::glam::UVec3;

#[spirv(compute(threads(64)))]
pub fn double_cs(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] data: &mut [f32],
) {
    let i = id.x as usize;
    if i < data.len() {
        data[i] *= 2.0;
    }
}