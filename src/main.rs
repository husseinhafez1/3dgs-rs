use std::collections::HashSet;
use std::sync::Arc;

use bytemuck::{cast_slice, Pod, Zeroable};
use glam::{Mat3, Mat4, Quat, Vec3};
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
const PORCUPINE_PLY: &str = "models/tomatoes/scene.ply";

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Vertex {
    position: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct QuadVertex {
    offset: [f32; 2],
}

const QUAD_VERTICES: [QuadVertex; 4] = [
    QuadVertex { offset: [-1.0, -1.0] },
    QuadVertex { offset: [1.0, -1.0] },
    QuadVertex { offset: [-1.0, 1.0] },
    QuadVertex { offset: [1.0, 1.0] },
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
struct SplatCov {
    row0: [f32; 4],
    row1: [f32; 4],
    row2: [f32; 4],
}

fn build_covariance(scale: [f32; 3], rotation: [f32; 4]) -> Mat3 {
    let q = Quat::from_xyzw(rotation[1], rotation[2], rotation[3], rotation[0]).normalize();
    let r = Mat3::from_quat(q);

    let s = Mat3::from_cols(
        Vec3::new(scale[0].exp(), 0.0, 0.0),
        Vec3::new(0.0, scale[1].exp(), 0.0),
        Vec3::new(0.0, 0.0, scale[2].exp()),
    );

    let rs = r * s;
    rs * rs.transpose()
}

struct WgpuState {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    render_pipeline: wgpu::RenderPipeline,
    quad_vertex_buffer: wgpu::Buffer,
    vertex_buffer: wgpu::Buffer,
    vertex_count: u32,
    uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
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
            .find(|f| f.is_srgb())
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

        let scene = ply::load_ply(PORCUPINE_PLY).expect("failed to load porcupine ply");
        println!("loaded {} splats from {}", scene.splats.len(), PORCUPINE_PLY);

        let mut min = [f32::MAX; 3];
        let mut max = [f32::MIN; 3];
        for splat in &scene.splats {
            for i in 0..3 {
                min[i] = min[i].min(splat.centroid[i]);
                max[i] = max[i].max(splat.centroid[i]);
            }
        }

        let center = [
            (min[0] + max[0]) * 0.5,
            (min[1] + max[1]) * 0.5,
            (min[2] + max[2]) * 0.5,
        ];
        let max_extent = (max[0] - min[0]).max(max[1] - min[1]).max(max[2] - min[2]);
        let scale = if max_extent > 0.0 { 1.8 / max_extent } else { 1.0 };

        let (sh_data, cov_data): (Vec<SplatSh>, Vec<SplatCov>) = scene
            .splats
            .iter()
            .map(|splat| {
                let mut coeffs = [[0.0f32; 4]; 16];
                for i in 0..16 {
                    let base = i * 3;
                    coeffs[i] = [splat.sh[base], splat.sh[base + 1], splat.sh[base + 2], 0.0];
                }

                let sigma = build_covariance(splat.scale, splat.rotation);
                let c = sigma.to_cols_array_2d();
                let cov = SplatCov {
                    row0: [c[0][0], c[1][0], c[2][0], 0.0],
                    row1: [c[0][1], c[1][1], c[2][1], 0.0],
                    row2: [c[0][2], c[1][2], c[2][2], 0.0],
                };

                (SplatSh { coeffs }, cov)
            })
            .unzip();

        let vertices: Vec<Vertex> = scene
            .splats
            .into_iter()
            .map(|splat| Vertex {
                position: [
                    (splat.centroid[0] - center[0]) * scale,
                    -(splat.centroid[1] - center[1]) * scale,
                    (splat.centroid[2] - center[2]) * scale,
                ],
            })
            .collect();

        let vertex_count = vertices.len().min(u32::MAX as usize) as u32;
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vertex_buffer"),
            contents: cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });

        let quad_vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("quad_vertex_buffer"),
            contents: cast_slice(&QUAD_VERTICES),
            usage: wgpu::BufferUsages::VERTEX,
        });

        let sh_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sh_buffer"),
            contents: cast_slice(&sh_data),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let cov_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cov_buffer"),
            contents: cast_slice(&cov_data),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uniform_buffer"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("uniform_bind_group_layout"),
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
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("uniform_bind_group"),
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
                    resource: cov_buffer.as_entire_binding(),
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pipeline_layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shader_module"),
            source: wgpu::util::make_spirv(SHADER_SPV),
        });

        let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("render_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader_module,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[
                    Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<QuadVertex>() as wgpu::BufferAddress,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![0 => Float32x2],
                    }),
                    Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<Vertex>() as wgpu::BufferAddress,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &wgpu::vertex_attr_array![1 => Float32x3],
                    }),
                ],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader_module,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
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
            vertex_buffer,
            vertex_count,
            uniform_buffer,
            bind_group,
        }
    }

    fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
    }

    fn update_uniforms(&self, camera: &Camera, model: Mat4) {
        let width = self.config.width.max(1) as f32;
        let height = self.config.height.max(1) as f32;
        let aspect = width / height;
        let projection = Mat4::perspective_rh(camera.zoom.to_radians(), aspect, 0.1, 100.0);
        let view = camera.view_matrix();
        let uniforms = Uniforms {
            model: model.to_cols_array_2d(),
            view: view.to_cols_array_2d(),
            proj: projection.to_cols_array_2d(),
            camera_pos: [camera.position.x, camera.position.y, camera.position.z, 0.0],
            viewport: [width, height, 0.0, 0.0],
        };
        self.queue
            .write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
    }

    fn render(&self) {
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame) => frame,
            wgpu::CurrentSurfaceTexture::Suboptimal(frame) => {
                self.surface.configure(&self.device, &self.config);
                frame
            }
            wgpu::CurrentSurfaceTexture::Outdated => {
                self.surface.configure(&self.device, &self.config);
                return;
            }
            wgpu::CurrentSurfaceTexture::Timeout
            | wgpu::CurrentSurfaceTexture::Occluded
            | wgpu::CurrentSurfaceTexture::Validation => return,
            wgpu::CurrentSurfaceTexture::Lost => return,
        };

        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("render_encoder"),
            });

        {
            let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("render_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.02,
                            g: 0.02,
                            b: 0.03,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            render_pass.set_pipeline(&self.render_pipeline);
            render_pass.set_bind_group(0, &self.bind_group, &[]);
            render_pass.set_vertex_buffer(0, self.quad_vertex_buffer.slice(..));
            render_pass.set_vertex_buffer(1, self.vertex_buffer.slice(..));
            render_pass.draw(0..4, 0..self.vertex_count);
        }

        self.queue.submit(std::iter::once(encoder.finish()));
        self.queue.present(frame);
    }
}

struct App {
    state: Option<WgpuState>,
    camera: Camera,
    held_keys: HashSet<KeyCode>,
}

impl App {
    fn new() -> Self {
        Self {
            state: None,
            camera: Camera::default(),
            held_keys: HashSet::new(),
        }
    }
}

impl WindowHandler for App {
    fn init(&mut self, window: Arc<Window>) {
        self.state = Some(block_on(WgpuState::new(window)));
    }

    fn resized(&mut self, width: u32, height: u32) {
        if let Some(state) = &mut self.state {
            state.resize(width, height);
        }
    }

    fn update(&mut self, dt: f32) {
        if self.held_keys.contains(&KeyCode::KeyW) {
            self.camera.process_keyboard(CameraMovement::Forward, dt);
        }
        if self.held_keys.contains(&KeyCode::KeyS) {
            self.camera.process_keyboard(CameraMovement::Backward, dt);
        }
        if self.held_keys.contains(&KeyCode::KeyA) {
            self.camera.process_keyboard(CameraMovement::Left, dt);
        }
        if self.held_keys.contains(&KeyCode::KeyD) {
            self.camera.process_keyboard(CameraMovement::Right, dt);
        }

        if let Some(state) = &self.state {
            state.update_uniforms(&self.camera, Mat4::IDENTITY);
        }
    }

    fn redraw(&mut self) {
        if let Some(state) = &self.state {
            state.render();
        }
    }

    fn keyboard_input(&mut self, key: KeyCode, pressed: bool) {
        if pressed {
            self.held_keys.insert(key);
        } else {
            self.held_keys.remove(&key);
        }
    }

    fn mouse_motion(&mut self, dx: f64, dy: f64) {
        self.camera
            .process_mouse_movement(dx as f32, -dy as f32, true);
    }

    fn mouse_wheel(&mut self, delta_y: f32) {
        self.camera.process_mouse_scroll(delta_y);
    }
}

fn main() {
    AppWindow::new(WindowConfig::default(), App::new()).run();
}