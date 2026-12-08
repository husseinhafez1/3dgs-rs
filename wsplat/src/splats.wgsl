// Renders the Gaussian splats as points, colored from their spherical harmonics.

struct CameraUniform {
    view_proj: mat4x4<f32>,
    // xyz = camera world position, w = padding.
    view_pos: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> camera: CameraUniform;

struct VertexInput {
    @location(0) position: vec3<f32>,
    // 48 SH floats packed as twelve vec4s (coefficient-major, coeff * 3 + channel).
    @location(1) sh0: vec4<f32>,
    @location(2) sh1: vec4<f32>,
    @location(3) sh2: vec4<f32>,
    @location(4) sh3: vec4<f32>,
    @location(5) sh4: vec4<f32>,
    @location(6) sh5: vec4<f32>,
    @location(7) sh6: vec4<f32>,
    @location(8) sh7: vec4<f32>,
    @location(9) sh8: vec4<f32>,
    @location(10) sh9: vec4<f32>,
    @location(11) sh10: vec4<f32>,
    @location(12) sh11: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec3<f32>,
};

const SH_C0: f32 = 0.28209479177387814;
const SH_C1: f32 = 0.4886025119029199;

// Real spherical harmonic basis for degree 3 (16 coefficients).
fn sh_basis(i: i32, dir: vec3<f32>) -> f32 {
    let x = dir.x;
    let y = dir.y;
    let z = dir.z;
    let xx = x * x;
    let yy = y * y;
    let zz = z * z;
    let xy = x * y;
    let yz = y * z;
    let xz = x * z;

    switch i {
        case 0: { return SH_C0; }
        case 1: { return -SH_C1 * y; }
        case 2: { return SH_C1 * z; }
        case 3: { return -SH_C1 * x; }
        case 4: { return 1.0925484305920792 * xy; }
        case 5: { return -1.0925484305920792 * yz; }
        case 6: { return 0.31539156525252005 * (2.0 * zz - xx - yy); }
        case 7: { return -1.0925484305920792 * xz; }
        case 8: { return 0.5462742152960396 * (xx - yy); }
        case 9: { return -0.5900435899266435 * y * (3.0 * xx - yy); }
        case 10: { return 2.890611442640554 * xy * z; }
        case 11: { return -0.4570457994644658 * y * (4.0 * zz - xx - yy); }
        case 12: { return 0.3731763325901154 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy); }
        case 13: { return -0.4570457994644658 * x * (4.0 * zz - xx - yy); }
        case 14: { return 1.445305721320277 * z * (xx - yy); }
        case 15: { return -0.5900435899266435 * x * (xx - 3.0 * yy); }
        default: { return 0.0; }
    }
}

@vertex
fn vs_main(model: VertexInput) -> VertexOutput {
    // Unpack the twelve vec4s back into one vec3 per SH coefficient.
    var sh: array<vec3<f32>, 16>;
    sh[0] = model.sh0.xyz;
    sh[1] = vec3<f32>(model.sh0.w, model.sh1.x, model.sh1.y);
    sh[2] = vec3<f32>(model.sh1.z, model.sh1.w, model.sh2.x);
    sh[3] = model.sh2.yzw;
    sh[4] = model.sh3.xyz;
    sh[5] = vec3<f32>(model.sh3.w, model.sh4.x, model.sh4.y);
    sh[6] = vec3<f32>(model.sh4.z, model.sh4.w, model.sh5.x);
    sh[7] = model.sh5.yzw;
    sh[8] = model.sh6.xyz;
    sh[9] = vec3<f32>(model.sh6.w, model.sh7.x, model.sh7.y);
    sh[10] = vec3<f32>(model.sh7.z, model.sh7.w, model.sh8.x);
    sh[11] = model.sh8.yzw;
    sh[12] = model.sh9.xyz;
    sh[13] = vec3<f32>(model.sh9.w, model.sh10.x, model.sh10.y);
    sh[14] = vec3<f32>(model.sh10.z, model.sh10.w, model.sh11.x);
    sh[15] = model.sh11.yzw;

    // View direction, matching the standard 3DGS convention (splat - camera).
    let dir = normalize(model.position - camera.view_pos.xyz);

    var rgb = vec3<f32>(0.5);
    for (var i = 0; i < 16; i = i + 1) {
        rgb += sh[i] * sh_basis(i, dir);
    }
    rgb = clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0));

    var out: VertexOutput;
    out.clip_position = camera.view_proj * vec4<f32>(model.position, 1.0);
    out.color = rgb;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    return vec4<f32>(in.color, 1.0);
}
