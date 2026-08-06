
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GaussianSplat {
    pub centroid: [f32; 3],
    pub opacity: f32,
    pub sh: [f32; 48],
    pub scale: [f32; 3],
    pub rotation: [f32; 4],
}

pub struct Scene { 
    pub splats: Vec<GaussianSplat> 
}

