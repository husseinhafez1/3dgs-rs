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
use ply::SplatSortEntry;
use window::{AppWindow, WindowConfig, WindowHandler};

const SHADER_SPV: &[u8] = include_bytes!(env!("SHADER_SPV_PATH"));
const PORCUPINE_PLY: &str = "models/tomatoes/scene.ply";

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
    splat_data: Vec<GpuSplat>,
    sort_entries: Vec<SplatSortEntry>,
    sorted_indices: Vec<u32>,
    last_sort_view: Option<Mat4>,
    last_sort_model: Option<Mat4>,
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

        for splat in &scene.splats {
            splat_data.push(GpuSplat {
                centroid_opacity: [
                    splat.centroid[0],
                    -splat.centroid[1],
                    splat.centroid[2],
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
            splat_data,
            sort_entries: Vec::with_capacity(splat_count as usize),
            sorted_indices,
            last_sort_view: None,
            last_sort_model: None,
        }
    }

    fn resize(&mut self, width: u32, height: u32) {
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

    fn sort_splats(
        &mut self,
        view: Mat4,
        model: Mat4,
    ) {
        if self.last_sort_view == Some(view)
            && self.last_sort_model == Some(model)
        {
            return;
        }

        self.last_sort_view = Some(view);
        self.last_sort_model = Some(model);

        self.sort_entries.clear();

        for (index, splat) in self.splat_data.iter().enumerate() {
            let position = Vec3::new(
                splat.centroid_opacity[0],
                splat.centroid_opacity[1],
                splat.centroid_opacity[2],
            );

            let camera_position =
                view * model * position.extend(1.0);

            self.sort_entries.push(SplatSortEntry {
                camera_z: camera_position.z,
                splat_index: index,
            });
        }

        self.sort_entries.sort_unstable_by(|a, b| {
            a.camera_z.total_cmp(&b.camera_z)
        });

        self.sorted_indices.clear();

        self.sorted_indices.extend(
            self.sort_entries
                .iter()
                .map(|entry| entry.splat_index as u32),
        );

        self.queue.write_buffer(
            &self.sorted_index_buffer,
            0,
            cast_slice(&self.sorted_indices),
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

        self.sort_splats(
            view,
            model,
        );

        let uniforms = Uniforms {
            model: model.to_cols_array_2d(),
            view: view.to_cols_array_2d(),
            proj: projection.to_cols_array_2d(),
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
            bytemuck::bytes_of(&uniforms),
        );
    }

    fn render(&self) {
        let frame =
            match self.surface.get_current_texture() {
                wgpu::CurrentSurfaceTexture::Success(frame) => {
                    frame
                }

                wgpu::CurrentSurfaceTexture::Suboptimal(frame) => {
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
                    label: Some("render_encoder"),
                },
            );

        {
            let mut render_pass =
                encoder.begin_render_pass(
                    &wgpu::RenderPassDescriptor {
                        label: Some("render_pass"),

                        color_attachments: &[Some(
                            wgpu::RenderPassColorAttachment {
                                view: &view,
                                depth_slice: None,
                                resolve_target: None,

                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(
                                        wgpu::Color {
                                            r: 0.02,
                                            g: 0.02,
                                            b: 0.03,
                                            a: 1.0,
                                        },
                                    ),

                                    store: wgpu::StoreOp::Store,
                                },
                            },
                        )],

                        depth_stencil_attachment: None,

                        timestamp_writes: None,

                        occlusion_query_set: None,

                        multiview_mask: None,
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
                self.quad_vertex_buffer.slice(..),
            );

            render_pass.draw(
                0..4,
                0..self.splat_count,
            );
        }

        self.queue.submit(
            std::iter::once(
                encoder.finish(),
            ),
        );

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
        let mut camera = Camera::default();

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

        camera.front = front;

        camera.pitch =
            front.y
                .asin()
                .to_degrees();

        camera.yaw =
            front.z
                .atan2(front.x)
                .to_degrees();

        Self {
            state: None,
            camera,
            held_keys: HashSet::new(),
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
                    WgpuState::new(window),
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
            .contains(&KeyCode::KeyW)
        {
            self.camera.process_keyboard(
                CameraMovement::Forward,
                dt,
            );
        }

        if self
            .held_keys
            .contains(&KeyCode::KeyS)
        {
            self.camera.process_keyboard(
                CameraMovement::Backward,
                dt,
            );
        }

        if self
            .held_keys
            .contains(&KeyCode::KeyA)
        {
            self.camera.process_keyboard(
                CameraMovement::Left,
                dt,
            );
        }

        if self
            .held_keys
            .contains(&KeyCode::KeyD)
        {
            self.camera.process_keyboard(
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
            self.held_keys.insert(key);
        } else {
            self.held_keys.remove(&key);
        }
    }

    fn mouse_motion(
        &mut self,
        dx: f64,
        dy: f64,
    ) {
        self.camera.process_mouse_movement(
            dx as f32,
            -dy as f32,
            true,
        );
    }

    fn mouse_wheel(
        &mut self,
        delta_y: f32,
    ) {
        self.camera.process_mouse_scroll(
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