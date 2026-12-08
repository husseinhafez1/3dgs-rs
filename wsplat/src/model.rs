use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read};
use std::ops::Range;

use cgmath::Vector3;

use crate::texture;

#[allow(dead_code)]
pub trait Vertex {
    fn desc() -> wgpu::VertexBufferLayout<'static>;
}

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ModelVertex {
    pub position: [f32; 3],
    pub tex_coords: [f32; 2],
    pub normal: [f32; 3],
}

impl Vertex for ModelVertex {
    fn desc() -> wgpu::VertexBufferLayout<'static> {
        use std::mem;
        wgpu::VertexBufferLayout {
            array_stride: mem::size_of::<ModelVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: mem::size_of::<[f32; 3]>() as wgpu::BufferAddress,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x2,
                },
                wgpu::VertexAttribute {
                    offset: mem::size_of::<[f32; 5]>() as wgpu::BufferAddress,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x3,
                },
            ],
        }
    }
}

pub struct Material {
    #[allow(unused)]
    pub name: String,
    #[allow(unused)]
    pub diffuse_texture: texture::Texture,
    pub bind_group: wgpu::BindGroup,
}

pub struct Mesh {
    #[allow(unused)]
    pub name: String,
    pub vertex_buffer: wgpu::Buffer,
    pub index_buffer: wgpu::Buffer,
    pub num_elements: u32,
    pub material: usize,
}

pub struct Model {
    pub meshes: Vec<Mesh>,
    pub materials: Vec<Material>,
}

pub trait DrawModel<'a> {
    #[allow(unused)]
    fn draw_mesh(
        &mut self,
        mesh: &'a Mesh,
        material: &'a Material,
        camera_bind_group: &'a wgpu::BindGroup,
    );
    fn draw_mesh_instanced(
        &mut self,
        mesh: &'a Mesh,
        material: &'a Material,
        instances: Range<u32>,
        camera_bind_group: &'a wgpu::BindGroup,
    );

    #[allow(unused)]
    fn draw_model(&mut self, model: &'a Model, camera_bind_group: &'a wgpu::BindGroup);
    fn draw_model_instanced(
        &mut self,
        model: &'a Model,
        instances: Range<u32>,
        camera_bind_group: &'a wgpu::BindGroup,
    );
}

impl<'a, 'b> DrawModel<'b> for wgpu::RenderPass<'a>
where
    'b: 'a,
{
    fn draw_mesh(
        &mut self,
        mesh: &'b Mesh,
        material: &'b Material,
        camera_bind_group: &'b wgpu::BindGroup,
    ) {
        self.draw_mesh_instanced(mesh, material, 0..1, camera_bind_group);
    }

    fn draw_mesh_instanced(
        &mut self,
        mesh: &'b Mesh,
        material: &'b Material,
        instances: Range<u32>,
        camera_bind_group: &'b wgpu::BindGroup,
    ) {
        self.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
        self.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
        self.set_bind_group(0, &material.bind_group, &[]);
        self.set_bind_group(1, camera_bind_group, &[]);
        self.draw_indexed(0..mesh.num_elements, 0, instances);
    }

    fn draw_model(&mut self, model: &'b Model, camera_bind_group: &'b wgpu::BindGroup) {
        self.draw_model_instanced(model, 0..1, camera_bind_group);
    }

    fn draw_model_instanced(
        &mut self,
        model: &'b Model,
        instances: Range<u32>,
        camera_bind_group: &'b wgpu::BindGroup,
    ) {
        for mesh in &model.meshes {
            let material = &model.materials[mesh.material];
            self.draw_mesh_instanced(mesh, material, instances.clone(), camera_bind_group);
        }
    }
}


#[allow(dead_code)]
const SH_COUNT: i32 = 16;
#[allow(dead_code)]
const SH_CHANNEL_COUNT: usize = 3;
#[allow(dead_code)]
const SH_FLOAT_COUNT: usize = SH_COUNT as usize * SH_CHANNEL_COUNT;

// The DC term (f_dc_*) accounts for one coefficient per channel, so the
// remaining spherical harmonic coefficients live in f_rest_*.
#[allow(dead_code)]
const SH_REST_FLOAT_COUNT: usize = (SH_COUNT as usize - 1) * SH_CHANNEL_COUNT;

#[derive(Debug)]
#[allow(dead_code)]
pub struct GaussianSplat {
    pub centroid: Vector3<f32>,
    pub opacity: f32,
    pub spherical_harmonics: [f32; SH_FLOAT_COUNT],
    pub scale: [f32; 3],
    pub rotation: [f32; 4],
}

#[derive(Debug)]
#[allow(dead_code)]
pub struct Scene {
    pub splats: Vec<GaussianSplat>,
}

/// GPU-side splat vertex: world position plus the full spherical harmonic set.
///
/// The 48 SH floats are stored coefficient-major (`coeff * 3 + channel`) and are
/// exposed to the shader as twelve `vec4`s (locations 1..=12).
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SplatVertex {
    pub position: [f32; 3],
    pub _pad: f32,
    pub spherical_harmonics: [f32; SH_FLOAT_COUNT],
}

impl SplatVertex {
    pub fn desc() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<SplatVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 16,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 32,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 48,
                    shader_location: 3,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 64,
                    shader_location: 4,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 80,
                    shader_location: 5,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 96,
                    shader_location: 6,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 112,
                    shader_location: 7,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 128,
                    shader_location: 8,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 144,
                    shader_location: 9,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 160,
                    shader_location: 10,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 176,
                    shader_location: 11,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 192,
                    shader_location: 12,
                    format: wgpu::VertexFormat::Float32x4,
                },
            ],
        }
    }
}

#[allow(dead_code)]
mod ply_detail {
    use super::*;

    /// One scalar property in a vertex record.
    pub struct Property {
        pub name: String,
        pub type_name: String,
        pub offset: usize,
        pub size: usize,
    }

    pub fn split_words(line: &str) -> Vec<&str> {
        line.split_ascii_whitespace().collect()
    }

    /// Size in bytes of a PLY scalar type.
    pub fn scalar_size(type_name: &str) -> anyhow::Result<usize> {
        Ok(match type_name {
            "char" | "int8" | "uchar" | "uint8" => 1,
            "short" | "int16" | "ushort" | "uint16" => 2,
            "int" | "int32" | "uint" | "uint32" | "float" | "float32" => 4,
            "double" | "float64" => 8,
            other => anyhow::bail!("Unsupported PLY scalar type: {other}"),
        })
    }

    pub fn require_property<'a>(
        lookup: &HashMap<String, usize>,
        properties: &'a [Property],
        name: &str,
    ) -> anyhow::Result<&'a Property> {
        lookup
            .get(name)
            .map(|&index| &properties[index])
            .ok_or_else(|| anyhow::anyhow!("PLY file is missing required vertex property: {name}"))
    }

    /// Read a little-endian scalar property and widen it to `f32`.
    pub fn read_as_float(row: &[u8], property: &Property) -> f32 {
        macro_rules! read {
            ($ty:ty) => {{
                debug_assert_eq!(property.size, std::mem::size_of::<$ty>());
                let end = property.offset + std::mem::size_of::<$ty>();
                let bytes: [u8; std::mem::size_of::<$ty>()] =
                    row[property.offset..end].try_into().unwrap();
                <$ty>::from_le_bytes(bytes)
            }};
        }

        match property.type_name.as_str() {
            "char" | "int8" => read!(i8) as f32,
            "uchar" | "uint8" => read!(u8) as f32,
            "short" | "int16" => read!(i16) as f32,
            "ushort" | "uint16" => read!(u16) as f32,
            "int" | "int32" => read!(i32) as f32,
            "uint" | "uint32" => read!(u32) as f32,
            "float" | "float32" => read!(f32),
            "double" | "float64" => read!(f64) as f32,
            other => unreachable!("unhandled PLY scalar type: {other}"),
        }
    }
}

/// Load a 3D Gaussian splatting scene from a binary little-endian PLY file.
#[allow(dead_code)]
pub fn load_ply(path: &str) -> anyhow::Result<Scene> {
    let file = std::fs::File::open(path)
        .map_err(|e| anyhow::anyhow!("Could not open PLY file: {path}: {e}"))?;
    let mut reader = BufReader::new(file);

    let header_start = std::time::Instant::now();
    let mut line = String::new();
    reader.read_line(&mut line)?;
    if line.trim_end_matches(['\r', '\n']) != "ply" {
        anyhow::bail!("Not a PLY file: {path}");
    }

    let mut saw_format = false;
    let mut in_vertex = false;
    let mut vertex_count = 0usize;
    let mut row_stride = 0usize;
    let mut properties: Vec<ply_detail::Property> = Vec::new();

    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            // Reached EOF before `end_header`.
            break;
        }
        let line = line.trim_end_matches(['\r', '\n']);

        if line == "end_header" {
            break;
        }

        let words = ply_detail::split_words(line);
        if words.is_empty() || words[0] == "comment" {
            continue;
        }

        match words[0] {
            "format" => {
                if words.len() < 3 || words[1] != "binary_little_endian" {
                    anyhow::bail!("Only binary_little_endian PLY files are supported");
                }
                saw_format = true;
            }
            "element" => {
                if words.len() < 3 {
                    anyhow::bail!("Malformed PLY element line: {line}");
                }
                in_vertex = words[1] == "vertex";
                if in_vertex {
                    vertex_count = words[2].parse::<usize>()?;
                }
            }
            "property" if in_vertex => {
                if words.len() < 3 || words[1] == "list" {
                    anyhow::bail!("Only scalar vertex properties are supported");
                }

                let size = ply_detail::scalar_size(words[1])?;
                properties.push(ply_detail::Property {
                    name: words[2].to_string(),
                    type_name: words[1].to_string(),
                    offset: row_stride,
                    size,
                });
                row_stride += size;
            }
            _ => {}
        }
    }

    log::debug!("PLY header parse: {:?}", header_start.elapsed());

    if !saw_format {
        anyhow::bail!("PLY file is missing a format line");
    }
    if vertex_count == 0 {
        anyhow::bail!("PLY file has no vertex records");
    }

    let mut lookup = HashMap::new();
    for (i, property) in properties.iter().enumerate() {
        lookup.insert(property.name.clone(), i);
    }

    let x = ply_detail::require_property(&lookup, &properties, "x")?;
    let y = ply_detail::require_property(&lookup, &properties, "y")?;
    let z = ply_detail::require_property(&lookup, &properties, "z")?;
    let dc_r = ply_detail::require_property(&lookup, &properties, "f_dc_0")?;
    let dc_g = ply_detail::require_property(&lookup, &properties, "f_dc_1")?;
    let dc_b = ply_detail::require_property(&lookup, &properties, "f_dc_2")?;
    let opacity = ply_detail::require_property(&lookup, &properties, "opacity")?;
    let scale0 = ply_detail::require_property(&lookup, &properties, "scale_0")?;
    let scale1 = ply_detail::require_property(&lookup, &properties, "scale_1")?;
    let scale2 = ply_detail::require_property(&lookup, &properties, "scale_2")?;
    let rot0 = ply_detail::require_property(&lookup, &properties, "rot_0")?;
    let rot1 = ply_detail::require_property(&lookup, &properties, "rot_1")?;
    let rot2 = ply_detail::require_property(&lookup, &properties, "rot_2")?;
    let rot3 = ply_detail::require_property(&lookup, &properties, "rot_3")?;

    let mut sh_rest: Vec<&ply_detail::Property> = Vec::new();
    for i in 0..SH_REST_FLOAT_COUNT {
        match lookup.get(&format!("f_rest_{i}")) {
            Some(&index) => sh_rest.push(&properties[index]),
            None => break,
        }
    }
    if lookup.contains_key(&format!("f_rest_{SH_REST_FLOAT_COUNT}")) {
        anyhow::bail!(
            "PLY has more spherical harmonic coefficients than this tutorial loads"
        );
    }

    if sh_rest.len() % SH_CHANNEL_COUNT != 0 {
        anyhow::bail!("PLY f_rest_* properties must contain the same count per RGB channel");
    }

    let rest_count_per_channel = sh_rest.len() / SH_CHANNEL_COUNT;

    let rows_start = std::time::Instant::now();
    let mut splats = Vec::with_capacity(vertex_count);
    let mut row = vec![0u8; row_stride];
    for _ in 0..vertex_count {
        reader
            .read_exact(&mut row)
            .map_err(|_| anyhow::anyhow!("PLY ended before all vertex records were read"))?;

        let mut splat = GaussianSplat {
            centroid: Vector3::new(
                ply_detail::read_as_float(&row, x),
                ply_detail::read_as_float(&row, y),
                ply_detail::read_as_float(&row, z),
            ),
            opacity: ply_detail::read_as_float(&row, opacity),
            spherical_harmonics: [0.0; SH_FLOAT_COUNT],
            scale: [
                ply_detail::read_as_float(&row, scale0),
                ply_detail::read_as_float(&row, scale1),
                ply_detail::read_as_float(&row, scale2),
            ],
            rotation: [
                ply_detail::read_as_float(&row, rot0),
                ply_detail::read_as_float(&row, rot1),
                ply_detail::read_as_float(&row, rot2),
                ply_detail::read_as_float(&row, rot3),
            ],
        };

        splat.spherical_harmonics[0] = ply_detail::read_as_float(&row, dc_r);
        splat.spherical_harmonics[1] = ply_detail::read_as_float(&row, dc_g);
        splat.spherical_harmonics[2] = ply_detail::read_as_float(&row, dc_b);
        for channel in 0..SH_CHANNEL_COUNT {
            for coeff in 0..rest_count_per_channel {
                let ply_rest_index = channel * rest_count_per_channel + coeff;
                let splat_coeff = coeff + 1;
                let splat_index = splat_coeff * SH_CHANNEL_COUNT + channel;
                splat.spherical_harmonics[splat_index] =
                    ply_detail::read_as_float(&row, sh_rest[ply_rest_index]);
            }
        }

        splats.push(splat);
    }

    log::debug!(
        "PLY row parse: {:?} ({} splats)",
        rows_start.elapsed(),
        splats.len()
    );

    Ok(Scene { splats })
}
#[cfg(test)]
mod tests {
    use super::*;

    fn write_f32(buf: &mut Vec<u8>, v: f32) {
        buf.extend_from_slice(&v.to_le_bytes());
    }

    #[test]
    fn loads_binary_ply_and_transposes_sh() {
        // Two splats with two f_rest coefficients per channel.
        let header = "\
ply
format binary_little_endian 1.0
comment synthetic test
element vertex 2
property float x
property float y
property float z
property float f_dc_0
property float f_dc_1
property float f_dc_2
property float opacity
property float scale_0
property float scale_1
property float scale_2
property float rot_0
property float rot_1
property float rot_2
property float rot_3
property float f_rest_0
property float f_rest_1
property float f_rest_2
property float f_rest_3
property float f_rest_4
property float f_rest_5
end_header
";

        let mut bytes = header.as_bytes().to_vec();
        // Splat 0: distinct value per field so ordering mistakes are visible.
        // 20 vertex properties in total.
        for v in 0..20u32 {
            write_f32(&mut bytes, v as f32);
        }
        // Splat 1: offset by 100.
        for v in 100..120u32 {
            write_f32(&mut bytes, v as f32);
        }

        let path = std::env::temp_dir().join("wsplat_synthetic_test.ply");
        std::fs::write(&path, &bytes).unwrap();
        let scene = load_ply(path.to_str().unwrap()).unwrap();
        std::fs::remove_file(&path).ok();

        assert_eq!(scene.splats.len(), 2);
        let s = &scene.splats[0];
        assert_eq!(s.centroid, Vector3::new(0.0, 1.0, 2.0));
        assert_eq!(s.opacity, 6.0);
        assert_eq!(s.scale, [7.0, 8.0, 9.0]);
        assert_eq!(s.rotation, [10.0, 11.0, 12.0, 13.0]);

        // DC terms.
        assert_eq!(s.spherical_harmonics[0], 3.0);
        assert_eq!(s.spherical_harmonics[1], 4.0);
        assert_eq!(s.spherical_harmonics[2], 5.0);

        // PLY stores f_rest_* in channel-major order (all of R, then G, then B),
        // while the splat array is coefficient-major (coeff * 3 + channel).
        assert_eq!(s.spherical_harmonics[3], 14.0); // R coeff 1 (f_rest_0)
        assert_eq!(s.spherical_harmonics[4], 16.0); // G coeff 1 (f_rest_2)
        assert_eq!(s.spherical_harmonics[5], 18.0); // B coeff 1 (f_rest_4)
        assert_eq!(s.spherical_harmonics[6], 15.0); // R coeff 2 (f_rest_1)
        assert_eq!(s.spherical_harmonics[7], 17.0); // G coeff 2 (f_rest_3)
        assert_eq!(s.spherical_harmonics[8], 19.0); // B coeff 2 (f_rest_5)
        assert_eq!(s.spherical_harmonics[9], 0.0); // remaining coeffs zeroed

        let s = &scene.splats[1];
        assert_eq!(s.centroid, Vector3::new(100.0, 101.0, 102.0));
        assert_eq!(s.spherical_harmonics[3], 114.0);
        assert_eq!(s.spherical_harmonics[8], 119.0);
    }

    #[test]
    fn rejects_ascii_ply() {
        let header = "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nend_header\n";
        let path = std::env::temp_dir().join("wsplat_ascii_test.ply");
        std::fs::write(&path, header).unwrap();
        let err = load_ply(path.to_str().unwrap()).unwrap_err();
        std::fs::remove_file(&path).ok();
        assert!(err.to_string().contains("binary_little_endian"));
    }
}
