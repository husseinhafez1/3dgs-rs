// Renders Gaussian splats as screen-aligned quads.
//
// Each splat contributes one instance. The shared quad buffer supplies the four
// corners; the vertex shader projects the 3D covariance to screen space,
// eigen-decomposes the resulting 2x2 matrix, and stretches the quad along the
// principal axes. The fragment shader evaluates the Gaussian falloff.

struct CameraUniform {
    view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    projection: mat4x4<f32>,
    // xyz = camera world position, w = padding.
    view_pos: vec4<f32>,
    // xy = viewport size in pixels, zw = padding.
    viewport_size: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> camera: CameraUniform;

struct GpuGaussian {
    centroid: vec3<f32>,
    opacity: f32,
    scale: vec3<f32>,
    rotation: vec4<f32>,
};

// 48 spherical-harmonic floats per splat, coefficient-major
// (`coeff * 3 + channel`). Indexed by the original splat index.
@group(1) @binding(0)
var<storage, read> spherical_harmonics: array<f32>;

// Back-to-front permutation produced by the radix sort. Indexed by instance.
@group(1) @binding(1)
var<storage, read> sorted_indices: array<u32>;

// Original (unsorted) per-splat data. Indexed by the sorted permutation.
@group(1) @binding(2)
var<storage, read> gaussians: array<GpuGaussian>;

struct VertexInput {
    // (-1,-1), (1,-1), (-1,1), (1,1)
    @location(0) quad_corner: vec2<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) splat_coord: vec2<f32>,
    @location(1) splat_color: vec3<f32>,
    @location(2) splat_opacity: f32,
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

// Convert a (w, x, y, z) quaternion to a 3x3 rotation matrix.
fn quat_to_mat3(q_wxyz: vec4<f32>) -> mat3x3<f32> {
    let q = normalize(q_wxyz);
    // Swizzle into (x, y, z, w) for the standard formula.
    let xyz = q.yzwx;
    let x = xyz.x;
    let y = xyz.y;
    let z = xyz.z;
    let w = xyz.w;

    let xx = x * x;
    let yy = y * y;
    let zz = z * z;
    let xy = x * y;
    let xz = x * z;
    let yz = y * z;
    let wx = w * x;
    let wy = w * y;
    let wz = w * z;

    return mat3x3<f32>(
        vec3<f32>(1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz), 2.0 * (xz - wy)),
        vec3<f32>(2.0 * (xy - wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx)),
        vec3<f32>(2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (xx + yy)),
    );
}

// Sigma = R S S^T R^T, where S = diag(exp(scale)).
fn build_covariance_3d(scale: vec3<f32>, rotation: vec4<f32>) -> mat3x3<f32> {
    let r = quat_to_mat3(rotation);
    let sigma = vec3<f32>(exp(scale.x), exp(scale.y), exp(scale.z));

    let s = mat3x3<f32>(
        vec3<f32>(sigma.x, 0.0, 0.0),
        vec3<f32>(0.0, sigma.y, 0.0),
        vec3<f32>(0.0, 0.0, sigma.z),
    );

    let rs = r * s;
    return rs * transpose(rs);
}

// Project a world-space covariance to pixel space:
//   Sigma_2D = J W Sigma W^T J^T
// where W is the rotation part of the view matrix and J is the Jacobian of the
// perspective projection. The returned matrix is in pixels^2.
fn project_covariance_to_screen(
    center_camera: vec3<f32>,
    cov3d: mat3x3<f32>,
) -> mat3x3<f32> {
    let world_to_camera = mat3x3<f32>(
        camera.view[0].xyz,
        camera.view[1].xyz,
        camera.view[2].xyz,
    );
    let cov_camera = world_to_camera * cov3d * transpose(world_to_camera);

    let depth = -center_camera.z;
    let limx = 1.3 / camera.projection[0][0];
    let limy = 1.3 / camera.projection[1][1];
    let x = clamp(center_camera.x / depth, -limx, limx) * depth;
    let y = clamp(center_camera.y / depth, -limy, limy) * depth;
    let z = center_camera.z;

    // Focal lengths in pixels. The cgmath projection is OpenGL-style, so the
    // camera looks down -Z and `z` is negative for points in front.
    let fx = 0.5 * camera.viewport_size.x * camera.projection[0][0];
    let fy = 0.5 * camera.viewport_size.y * camera.projection[1][1];

    let inv_z = 1.0 / z;
    let inv_z2 = inv_z * inv_z;

    // 2x3 Jacobian embedded in a 3x3 (third row/column zero).
    let j = mat3x3<f32>(
        vec3<f32>(-fx * inv_z, 0.0, 0.0),
        vec3<f32>(0.0, -fy * inv_z, 0.0),
        vec3<f32>(fx * x * inv_z2, fy * y * inv_z2, 0.0),
    );

    return j * cov_camera * transpose(j);
}

@vertex
fn vs_main(
    input: VertexInput,
    @builtin(instance_index) instance_index: u32,
) -> VertexOutput {
    let splat_index = sorted_indices[instance_index];
    let gaussian = gaussians[splat_index];
    let centroid = gaussian.centroid;
    let raw_opacity = gaussian.opacity;

    let center_camera = (camera.view * vec4<f32>(centroid, 1.0)).xyz;

    var out: VertexOutput;
    out.splat_coord = input.quad_corner;

    // Points at or behind the camera have no meaningful projection. Emit a
    // degenerate quad that is clipped away.
    if (center_camera.z >= -0.0001) {
        out.clip_position = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.splat_color = vec3<f32>(0.0);
        out.splat_opacity = 0.0;
        return out;
    }

    let clip = camera.view_proj * vec4<f32>(centroid, 1.0);
    let ndc = clip.xyz / clip.w;

    let cov3d = build_covariance_3d(gaussian.scale, gaussian.rotation);
    let cov2d = project_covariance_to_screen(center_camera, cov3d);

    // Small regularization keeps the matrix well-conditioned for thin splats.
    let a = cov2d[0][0] + 0.3;
    let b = cov2d[1][0];
    let d = cov2d[1][1] + 0.3;

    // Closed-form eigen-decomposition of the 2x2 covariance.
    let determinant = a * d - b * b;
    let mid = 0.5 * (a + d);
    let radius = sqrt(max(mid * mid - determinant, 0.0));
    let lam1 = max(mid + radius, 0.01);
    let lam2 = max(mid - radius, 0.01);

    var e1: vec2<f32>;
    if (abs(b) > 0.00001) {
        e1 = normalize(vec2<f32>(b, lam1 - a));
    } else if (a >= d) {
        e1 = vec2<f32>(1.0, 0.0);
    } else {
        e1 = vec2<f32>(0.0, 1.0);
    }
    let e2 = vec2<f32>(-e1.y, e1.x);

    // 3-sigma principal half-axes in pixels.
    let b1 = 3.0 * sqrt(lam1) * e1;
    let b2 = 3.0 * sqrt(lam2) * e2;

    // Quad corner offset converted from pixels to NDC.
    let delta_pixel = input.quad_corner.x * b1 + input.quad_corner.y * b2;
    let delta_ndc = delta_pixel / (camera.viewport_size.xy * 0.5);

    // Preserve the splat's depth and w so the quad is clipped and depth-tested
    // exactly like the splat center.
    out.clip_position = vec4<f32>(
        (ndc.xy + delta_ndc) * clip.w,
        clip.z,
        clip.w,
    );

    // View direction, matching the standard 3DGS convention (splat - camera).
    let dir = normalize(centroid - camera.view_pos.xyz);
    let sh_base = splat_index * 48u;

    var rgb = vec3<f32>(0.5);
    for (var i = 0u; i < 16u; i = i + 1u) {
        let c = vec3<f32>(
            spherical_harmonics[sh_base + i * 3u],
            spherical_harmonics[sh_base + i * 3u + 1u],
            spherical_harmonics[sh_base + i * 3u + 2u],
        );
        rgb += c * sh_basis(i32(i), dir);
    }
    out.splat_color = clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    out.splat_opacity = 1.0 / (1.0 + exp(-raw_opacity));

    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    // G(px, py) = exp(-4.5(px^2 + py^2)).
    // Derived by substituting d_i = 3*sqrt(lambda_i)*p_i
    // into exp(-d_i^2 / (2*lambda_i)).
    let power = -4.5 * dot(in.splat_coord, in.splat_coord);
    if (power < -9.0) {
        discard; // exp(-9) is nearly transparent
    }

    let alpha = min(0.99, in.splat_opacity * exp(power));
    if (alpha < 0.001) {
        discard;
    }

    return vec4<f32>(in.splat_color, alpha);
}
