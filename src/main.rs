use std::collections::HashSet;
use std::sync::Arc;

use bytemuck::{cast_slice, Pod, Zeroable};
use glam::{Mat4, Vec3};
use pollster::block_on;
use wgpu::util::DeviceExt;
use winit::keyboard::KeyCode;
use winit::window::Window;

mod camera;
mod ply;
mod window;

use camera::{Camera, CameraMovement};
use window::{AppWindow, WindowConfig, WindowHandler};

const SHADER_SPV: &[u8] = include_bytes!(env!("SHADER_SPV_PATH"));
const PORCUPINE_PLY: &str = "models/porcupine/Fisher_and_Porcupine_point_cloud.ply";

const DEPTH_BINS: usize = 2048;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct QuadVertex {
    offset: [f32; 2],
}

const QUAD_VERTICES: [QuadVertex; 4] = [
    QuadVertex {
        offset: [-1.0, -1.0],
    },
    QuadVertex {
        offset: [1.0, -1.0],
    },
    QuadVertex {
        offset: [-1.0, 1.0],
    },
    QuadVertex {
        offset: [1.0, 1.0],
    },
];

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniforms {
    model: [[f32; 4]; 4],
    view: [[f32; 4]; 4],
    proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    viewport: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SplatSh {
    coeffs: [[f32; 4]; 16],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuSplat {
    centroid_opacity: [f32; 4],
    scale: [f32; 4],
    rotation: [f32; 4],
}

struct WgpuState {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    render_pipeline: wgpu::RenderPipeline,
    quad_vertex_buffer: wgpu::Buffer,
    uniform_buffer: wgpu::Buffer,
    sorted_index_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,

    splat_count: u32,
    visible_count: u32,

    positions: Vec<Vec3>,
    visible_indices: Vec<u32>,
    visible_depths: Vec<f32>,
    sorted_indices: Vec<u32>,

    bin_counts: Vec<u32>,
    bin_offsets: Vec<u32>,
    bin_write_offsets: Vec<u32>,

    last_camera_position: Vec3,
    last_camera_front: Vec3,
    sort_counter: u32,
}

impl WgpuState {
    async fn new(window: Arc<Window>) -> Self {
        let size = window.inner_size();

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            flags: Default::default(),
            memory_budget_thresholds: Default::default(),
            backend_options: Default::default(),
            display: None,
        });

        let surface = instance
            .create_surface(window.clone())
            .expect("failed to create surface");

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
                apply_limit_buckets: true,
            })
            .await
            .expect("NO GPU ADAPTER FOUND");

        let adapter_limits = adapter.limits();

        let required_limits = wgpu::Limits {
            max_buffer_size: adapter_limits.max_buffer_size,
            max_storage_buffer_binding_size: adapter_limits.max_storage_buffer_binding_size,
            ..wgpu::Limits::default()
        };

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("device"),
                required_features: wgpu::Features::empty(),
                required_limits,
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: Default::default(),
                trace: wgpu::Trace::Off,
            })
            .await
            .expect("FAILED TO GET DEVICE");

        let surface_caps = surface.get_capabilities(&adapter);

        let surface_format = surface_caps
            .formats
            .iter()
            .copied()
            .find(|format| format.is_srgb())
            .unwrap_or(surface_caps.formats[0]);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::Fifo,
            alpha_mode: surface_caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
            color_space: wgpu::SurfaceColorSpace::Auto,
        };

        surface.configure(&device, &config);

        let scene =
            ply::load_ply(PORCUPINE_PLY).expect("failed to load Gaussian splat PLY");

        println!(
            "loaded {} splats from {}",
            scene.splats.len(),
            PORCUPINE_PLY
        );

        let splat_count = scene.splats.len().min(u32::MAX as usize) as u32;

        let mut splat_data = Vec::with_capacity(scene.splats.len());
        let mut sh_data = Vec::with_capacity(scene.splats.len());
        let mut positions = Vec::with_capacity(scene.splats.len());

        for splat in &scene.splats {
            let position = Vec3::new(
                splat.centroid[0],
                splat.centroid[1],
                splat.centroid[2],
            );

            positions.push(position);

            splat_data.push(GpuSplat {
                centroid_opacity: [
                    position.x,
                    position.y,
                    position.z,
                    splat.opacity,
                ],
                scale: [
                    splat.scale[0],
                    splat.scale[1],
                    splat.scale[2],
                    0.0,
                ],
                rotation: splat.rotation,
            });

            let mut coeffs = [[0.0f32; 4]; 16];

            for i in 0..16 {
                let base = i * 3;

                coeffs[i] = [
                    splat.sh[base],
                    splat.sh[base + 1],
                    splat.sh[base + 2],
                    0.0,
                ];
            }

            sh_data.push(SplatSh { coeffs });
        }

        let quad_vertex_buffer =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("quad_vertex_buffer"),
                contents: cast_slice(&QUAD_VERTICES),
                usage: wgpu::BufferUsages::VERTEX,
            });

        let sh_buffer =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("sh_buffer"),
                contents: cast_slice(&sh_data),
                usage: wgpu::BufferUsages::STORAGE,
            });

        let splat_buffer =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("splat_buffer"),
                contents: cast_slice(&splat_data),
                usage: wgpu::BufferUsages::STORAGE,
            });

        let sorted_indices: Vec<u32> = (0..splat_count).collect();

        let sorted_index_buffer =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("sorted_index_buffer"),
                contents: cast_slice(&sorted_indices),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });

        let uniform_buffer =
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("uniform_buffer"),
                size: std::mem::size_of::<Uniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });

        let bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("splat_bind_group_layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage {
                                read_only: true,
                            },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage {
                                read_only: true,
                            },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage {
                                read_only: true,
                            },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        let bind_group =
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("splat_bind_group"),
                layout: &bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: sh_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: splat_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: sorted_index_buffer.as_entire_binding(),
                    },
                ],
            });

        let pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("pipeline_layout"),
                bind_group_layouts: &[Some(&bind_group_layout)],
                immediate_size: 0,
            });

        let shader_module =
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("shader_module"),
                source: wgpu::util::make_spirv(SHADER_SPV),
            });

        let render_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("render_pipeline"),
                layout: Some(&pipeline_layout),

                vertex: wgpu::VertexState {
                    module: &shader_module,
                    entry_point: Some("vs_main"),
                    compilation_options:
                        wgpu::PipelineCompilationOptions::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride:
                            std::mem::size_of::<QuadVertex>() as wgpu::BufferAddress,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![
                            0 => Float32x2
                        ],
                    })],
                },

                fragment: Some(wgpu::FragmentState {
                    module: &shader_module,
                    entry_point: Some("fs_main"),
                    compilation_options:
                        wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: config.format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),

                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleStrip,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    unclipped_depth: false,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    conservative: false,
                },

                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            });

        Self {
            surface,
            device,
            queue,
            config,
            render_pipeline,
            quad_vertex_buffer,
            uniform_buffer,
            sorted_index_buffer,
            bind_group,

            splat_count,
            visible_count: splat_count,

            positions,

            visible_indices: Vec::with_capacity(splat_count as usize),
            visible_depths: Vec::with_capacity(splat_count as usize),
            sorted_indices,

            bin_counts: vec![0; DEPTH_BINS],
            bin_offsets: vec![0; DEPTH_BINS],
            bin_write_offsets: vec![0; DEPTH_BINS],

            last_camera_position: Vec3::splat(f32::INFINITY),
            last_camera_front: Vec3::ZERO,
            sort_counter: 0,
        }
    }

    fn resize(
        &mut self,
        width: u32,
        height: u32,
    ) {
        if width == 0 || height == 0 {
            return;
        }

        self.config.width = width;
        self.config.height = height;

        self.surface.configure(
            &self.device,
            &self.config,
        );
    }

    fn maybe_sort(
        &mut self,
        camera: &Camera,
    ) {
        let moved =
            camera.position.distance_squared(
                self.last_camera_position,
            ) > 0.000004;

        let rotated =
            camera.front.dot(
                self.last_camera_front,
            ) < 0.9999;

        if !moved && !rotated {
            return;
        }

        self.sort_counter += 1;

        if self.sort_counter < 2 {
            return;
        }

        self.sort_counter = 0;

        self.last_camera_position =
            camera.position;

        self.last_camera_front =
            camera.front;

        self.cull_and_bucket_sort(camera);
    }

    fn cull_and_bucket_sort(
        &mut self,
        camera: &Camera,
    ) {
        self.visible_indices.clear();
        self.visible_depths.clear();

        let camera_position =
            camera.position;

        let camera_front =
            camera.front;

        let camera_right =
            camera.right;

        let camera_up =
            camera.up;

        let width =
            self.config.width.max(1) as f32;

        let height =
            self.config.height.max(1) as f32;

        let aspect =
            width / height;

        let tan_half_y =
            (camera.zoom.to_radians() * 0.5).tan();

        let tan_half_x =
            tan_half_y * aspect;

        let mut min_depth =
            f32::INFINITY;

        let mut max_depth =
            f32::NEG_INFINITY;

        for (index, position) in
            self.positions
                .iter()
                .copied()
                .enumerate()
        {
            let to_splat =
                position - camera_position;

            let depth =
                to_splat.dot(camera_front);

            if depth <= 0.001 {
                continue;
            }

            let horizontal =
                to_splat.dot(camera_right);

            let vertical =
                to_splat.dot(camera_up);

            let horizontal_limit =
                depth * tan_half_x * 1.15;

            let vertical_limit =
                depth * tan_half_y * 1.15;

            if horizontal.abs()
                > horizontal_limit
            {
                continue;
            }

            if vertical.abs()
                > vertical_limit
            {
                continue;
            }

            self.visible_indices.push(
                index as u32,
            );

            self.visible_depths.push(
                depth,
            );

            min_depth =
                min_depth.min(depth);

            max_depth =
                max_depth.max(depth);
        }

        let visible_count =
            self.visible_indices.len();

        self.visible_count =
            visible_count as u32;

        if visible_count == 0 {
            return;
        }

        self.sorted_indices.resize(
            visible_count,
            0,
        );

        self.bin_counts.fill(0);

        let depth_range =
            (max_depth - min_depth)
                .max(1e-6);

        for &depth in
            &self.visible_depths
        {
            let t =
                (depth - min_depth)
                    / depth_range;

            let bin =
                (
                    t
                        * (DEPTH_BINS - 1) as f32
                ) as usize;

            let bin =
                bin.min(
                    DEPTH_BINS - 1,
                );

            self.bin_counts[bin] += 1;
        }

        let mut total =
            0u32;

        for bin in (0..DEPTH_BINS).rev() {
            self.bin_offsets[bin] =
                total;

            total +=
                self.bin_counts[bin];
        }

        self.bin_write_offsets
            .copy_from_slice(
                &self.bin_offsets,
            );

        for i in 0..visible_count {
            let depth =
                self.visible_depths[i];

            let t =
                (depth - min_depth)
                    / depth_range;

            let bin =
                (
                    t
                        * (DEPTH_BINS - 1) as f32
                ) as usize;

            let bin =
                bin.min(
                    DEPTH_BINS - 1,
                );

            let output_index =
                self.bin_write_offsets[bin]
                    as usize;

            self.sorted_indices[
                output_index
            ] =
                self.visible_indices[i];

            self.bin_write_offsets[bin] += 1;
        }

        self.queue.write_buffer(
            &self.sorted_index_buffer,
            0,
            cast_slice(
                &self.sorted_indices,
            ),
        );
    }

    fn update_uniforms(
        &mut self,
        camera: &Camera,
        model: Mat4,
    ) {
        let width =
            self.config.width.max(1) as f32;

        let height =
            self.config.height.max(1) as f32;

        let aspect =
            width / height;

        let projection =
            Mat4::perspective_rh(
                camera.zoom.to_radians(),
                aspect,
                0.01,
                100.0,
            );

        let view =
            camera.view_matrix();

        self.maybe_sort(
            camera,
        );

        let uniforms =
            Uniforms {
                model:
                    model.to_cols_array_2d(),

                view:
                    view.to_cols_array_2d(),

                proj:
                    projection.to_cols_array_2d(),

                camera_pos: [
                    camera.position.x,
                    camera.position.y,
                    camera.position.z,
                    0.0,
                ],

                viewport: [
                    width,
                    height,
                    0.0,
                    0.0,
                ],
            };

        self.queue.write_buffer(
            &self.uniform_buffer,
            0,
            bytemuck::bytes_of(
                &uniforms,
            ),
        );
    }

    fn render(&self) {
        let frame =
            match self.surface
                .get_current_texture()
            {
                wgpu::CurrentSurfaceTexture::Success(
                    frame,
                ) => frame,

                wgpu::CurrentSurfaceTexture::Suboptimal(
                    frame,
                ) => {
                    self.surface.configure(
                        &self.device,
                        &self.config,
                    );

                    frame
                }

                wgpu::CurrentSurfaceTexture::Outdated => {
                    self.surface.configure(
                        &self.device,
                        &self.config,
                    );

                    return;
                }

                wgpu::CurrentSurfaceTexture::Timeout
                | wgpu::CurrentSurfaceTexture::Occluded
                | wgpu::CurrentSurfaceTexture::Validation => {
                    return;
                }

                wgpu::CurrentSurfaceTexture::Lost => {
                    return;
                }
            };

        let view =
            frame.texture.create_view(
                &wgpu::TextureViewDescriptor::default(),
            );

        let mut encoder =
            self.device.create_command_encoder(
                &wgpu::CommandEncoderDescriptor {
                    label: Some(
                        "render_encoder",
                    ),
                },
            );

        {
            let mut render_pass =
                encoder.begin_render_pass(
                    &wgpu::RenderPassDescriptor {
                        label: Some(
                            "render_pass",
                        ),

                        color_attachments: &[
                            Some(
                                wgpu::RenderPassColorAttachment {
                                    view: &view,
                                    depth_slice: None,
                                    resolve_target: None,

                                    ops: wgpu::Operations {
                                        load:
                                            wgpu::LoadOp::Clear(
                                                wgpu::Color {
                                                    r: 0.02,
                                                    g: 0.02,
                                                    b: 0.03,
                                                    a: 1.0,
                                                },
                                            ),

                                        store:
                                            wgpu::StoreOp::Store,
                                    },
                                },
                            ),
                        ],

                        depth_stencil_attachment:
                            None,

                        timestamp_writes:
                            None,

                        occlusion_query_set:
                            None,

                        multiview_mask:
                            None,
                    },
                );

            render_pass.set_pipeline(
                &self.render_pipeline,
            );

            render_pass.set_bind_group(
                0,
                &self.bind_group,
                &[],
            );

            render_pass.set_vertex_buffer(
                0,
                self.quad_vertex_buffer
                    .slice(..),
            );

            render_pass.draw(
                0..4,
                0..self.visible_count,
            );
        }

        self.queue.submit(
            std::iter::once(
                encoder.finish(),
            ),
        );

        self.queue.present(
            frame,
        );
    }
}

struct App {
    state: Option<WgpuState>,
    camera: Camera,
    held_keys: HashSet<KeyCode>,
}

impl App {
    fn new() -> Self {
        let mut camera =
            Camera::default();

        camera.position =
            Vec3::new(
                0.0,
                0.15,
                0.4,
            );

        let front =
            Vec3::new(
                0.0,
                -0.25,
                -1.0,
            )
                .normalize();

        camera.front =
            front;

        camera.pitch =
            front.y
                .asin()
                .to_degrees();

        camera.yaw =
            front.z
                .atan2(
                    front.x,
                )
                .to_degrees();

        Self {
            state: None,
            camera,
            held_keys:
                HashSet::new(),
        }
    }
}

impl WindowHandler for App {
    fn init(
        &mut self,
        window: Arc<Window>,
    ) {
        self.state =
            Some(
                block_on(
                    WgpuState::new(
                        window,
                    ),
                ),
            );
    }

    fn resized(
        &mut self,
        width: u32,
        height: u32,
    ) {
        if let Some(state) =
            &mut self.state
        {
            state.resize(
                width,
                height,
            );
        }
    }

    fn update(
        &mut self,
        dt: f32,
    ) {
        if self
            .held_keys
            .contains(
                &KeyCode::KeyW,
            )
        {
            self.camera
                .process_keyboard(
                    CameraMovement::Forward,
                    dt,
                );
        }

        if self
            .held_keys
            .contains(
                &KeyCode::KeyS,
            )
        {
            self.camera
                .process_keyboard(
                    CameraMovement::Backward,
                    dt,
                );
        }

        if self
            .held_keys
            .contains(
                &KeyCode::KeyA,
            )
        {
            self.camera
                .process_keyboard(
                    CameraMovement::Left,
                    dt,
                );
        }

        if self
            .held_keys
            .contains(
                &KeyCode::KeyD,
            )
        {
            self.camera
                .process_keyboard(
                    CameraMovement::Right,
                    dt,
                );
        }

        if let Some(state) =
            &mut self.state
        {
            state.update_uniforms(
                &self.camera,
                Mat4::IDENTITY,
            );
        }
    }

    fn redraw(&mut self) {
        if let Some(state) =
            &self.state
        {
            state.render();
        }
    }

    fn keyboard_input(
        &mut self,
        key: KeyCode,
        pressed: bool,
    ) {
        if pressed {
            self.held_keys
                .insert(key);
        } else {
            self.held_keys
                .remove(&key);
        }
    }

    fn mouse_motion(
        &mut self,
        dx: f64,
        dy: f64,
    ) {
        self.camera
            .process_mouse_movement(
                dx as f32,
                -dy as f32,
                true,
            );
    }

    fn mouse_wheel(
        &mut self,
        delta_y: f32,
    ) {
        self.camera
            .process_mouse_scroll(
                delta_y,
            );
    }
}

fn main() {
    AppWindow::new(
        WindowConfig::default(),
        App::new(),
    )
    .run();
}