use std::fs::File;
use std::io::{BufRead, BufReader, Read};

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
    pub splats: Vec<GaussianSplat>,
}

// Converts a linear color (as used by point-cloud viewers) into the SH DC
// coefficient convention that Gaussian-Splat PLYs store `f_dc_*` in.
const SH_C0: f32 = 0.282_094_79;

#[derive(Clone, Copy)]
enum PropType {
    F32,
    F64,
    U8,
}

impl PropType {
    fn size(self) -> usize {
        match self {
            PropType::F32 => 4,
            PropType::F64 => 8,
            PropType::U8 => 1,
        }
    }

    fn parse(name: &str) -> Option<Self> {
        match name {
            "float" | "float32" => Some(PropType::F32),
            "double" | "float64" => Some(PropType::F64),
            "uchar" | "uint8" | "char" | "int8" => Some(PropType::U8),
            _ => None,
        }
    }
}

struct Property {
    ty: PropType,
    name: String,
    offset: usize,
}

pub fn load_ply(path: &str) -> std::io::Result<Scene> {
    let mut f = BufReader::new(File::open(path)?);

    let mut count = 0usize;
    let mut properties: Vec<Property> = Vec::new();
    let mut offset = 0usize;
    let mut line = String::new();
    loop {
        line.clear();
        f.read_line(&mut line)?;
        let l = line.trim();
        if let Some(rest) = l.strip_prefix("element vertex ") {
            count = rest.trim().parse().unwrap();
        } else if let Some(rest) = l.strip_prefix("property ") {
            let mut parts = rest.split_whitespace();
            if let (Some(ty), Some(name)) = (parts.next().and_then(PropType::parse), parts.next()) {
                properties.push(Property { ty, name: name.to_string(), offset });
                offset += ty.size();
            }
        } else if l == "end_header" {
            break;
        }
    }
    let stride = offset;

    let mut bytes = vec![0u8; count * stride];
    f.read_exact(&mut bytes)?;

    let has = |name: &str| properties.iter().any(|p| p.name == name);
    let get = |row: usize, name: &str| -> f32 {
        let Some(p) = properties.iter().find(|p| p.name == name) else {
            return 0.0;
        };
        let base = row * stride + p.offset;
        match p.ty {
            PropType::F32 => f32::from_le_bytes(bytes[base..base + 4].try_into().unwrap()),
            PropType::F64 => f64::from_le_bytes(bytes[base..base + 8].try_into().unwrap()) as f32,
            PropType::U8 => bytes[base] as f32,
        }
    };

    let has_sh = has("f_dc_0");
    let has_color = has("red") && has("green") && has("blue");

    let mut splats = Vec::with_capacity(count);
    for r in 0..count {
        let mut s = GaussianSplat {
            centroid: [get(r, "x"), get(r, "y"), get(r, "z")],
            opacity: if has("opacity") { get(r, "opacity") } else { 1.0 },
            sh: [0.0; 48],
            scale: if has("scale_0") {
                [get(r, "scale_0"), get(r, "scale_1"), get(r, "scale_2")]
            } else {
                [0.01, 0.01, 0.01]
            },
            rotation: if has("rot_0") {
                [get(r, "rot_0"), get(r, "rot_1"), get(r, "rot_2"), get(r, "rot_3")]
            } else {
                [0.0, 0.0, 0.0, 1.0]
            },
        };

        if has_sh {
            s.sh[0] = get(r, "f_dc_0");
            s.sh[1] = get(r, "f_dc_1");
            s.sh[2] = get(r, "f_dc_2");
            for coeff in 1..16 {
                for ch in 0..3 {
                    let name = format!("f_rest_{}", ch * 15 + (coeff - 1));
                    s.sh[coeff * 3 + ch] = get(r, &name);
                }
            }
        } else if has_color {
            s.sh[0] = (get(r, "red") / 255.0 - 0.5) / SH_C0;
            s.sh[1] = (get(r, "green") / 255.0 - 0.5) / SH_C0;
            s.sh[2] = (get(r, "blue") / 255.0 - 0.5) / SH_C0;
        }

        splats.push(s);
    }
    Ok(Scene { splats })
}
