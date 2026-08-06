use std::sync::Arc;

use bytemuck::{cast_slice, Pod, Zeroable};
use pollster::block_on;
use wgpu::util::DeviceExt;
use winit::window::Window;

mod ply;
mod window;
use window::{AppWindow, WindowConfig, WindowHandler};

const SHADER_SPV: &[u8] = include_bytes!(env!("SHADER_SPV_PATH"));
const PORCUPINE_PLY: &str = "models/porcupine/Fisher_and_Porcupine_point_cloud.ply";

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Vertex {
    position: [f32; 3],
}

/// No lifetime parameter on purpose: `AppWindow` requires its handler to work
/// for *any* window lifetime (`WindowHandler` no longer borrows), so `App`
/// must be able to outlive any single event-loop callback. The wgpu surface
/// achieves this by owning an `Arc<Window>` clone (giving `Surface<'static>`)
/// instead of borrowing `&Window`.
struct App {
    surface: Option<wgpu::Surface<'static>>,
    device: Option<wgpu::Device>,
    queue: Option<wgpu::Queue>,
    config: Option<wgpu::SurfaceConfiguration>,
    render_pipeline: Option<wgpu::RenderPipeline>,
    vertex_buffer: Option<wgpu::Buffer>,
    vertex_count: u32,
}

impl App {
    fn new() -> Self {
        Self {
            surface: None,
            device: None,
            queue: None,
            config: None,
            render_pipeline: None,
            vertex_buffer: None,
            vertex_count: 0,
        }
    }

    async fn init_wgpu(
        window: Arc<Window>,
    ) -> (
        wgpu::Surface<'static>,
        wgpu::Device,
        wgpu::Queue,
        wgpu::SurfaceConfiguration,
        wgpu::RenderPipeline,
        wgpu::Buffer,
        u32,
    ) {
        let size = window.inner_size();

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            flags: Default::default(),
            memory_budget_thresholds: Default::default(),
            backend_options: Default::default(),
            display: None,
        });

        // Cloning the Arc (rather than borrowing `&window`) is what lets
        // `create_surface` hand back a `Surface<'static>` that App can store.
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

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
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

        let vertices: Vec<Vertex> = scene
            .splats
            .into_iter()
            .map(|splat| Vertex {
                position: [
                    (splat.centroid[0] - center[0]) * scale,
                    (splat.centroid[1] - center[1]) * scale,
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

        // `make_spirv` handles the raw-bytes -> Cow<[u32]> conversion (and the
        // alignment/magic-number checks) for us; requires wgpu's "spirv" feature.
        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shader_module"),
            source: wgpu::util::make_spirv(SHADER_SPV),
        });

        let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("render_pipeline"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader_module,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<Vertex>() as wgpu::BufferAddress,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x3],
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader_module,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::PointList,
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

        (
            surface,
            device,
            queue,
            config,
            render_pipeline,
            vertex_buffer,
            vertex_count,
        )
    }
}

impl WindowHandler for App {
    fn init(&mut self, window: Arc<Window>) {
        let (surface, device, queue, config, render_pipeline, vertex_buffer, vertex_count) =
            block_on(Self::init_wgpu(window));

        self.surface = Some(surface);
        self.device = Some(device);
        self.queue = Some(queue);
        self.config = Some(config);
        self.render_pipeline = Some(render_pipeline);
        self.vertex_buffer = Some(vertex_buffer);
        self.vertex_count = vertex_count;
    }

    fn resized(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        if let (Some(surface), Some(device), Some(config)) =
            (&self.surface, &self.device, &mut self.config)
        {
            config.width = width;
            config.height = height;
            surface.configure(device, config);
        }
    }

    fn redraw(&mut self) {
        let (
            Some(surface),
            Some(device),
            Some(queue),
            Some(render_pipeline),
            Some(vertex_buffer),
        ) = (
            &self.surface,
            &self.device,
            &self.queue,
            &self.render_pipeline,
            &self.vertex_buffer,
        )
        else {
            return;
        };

        let frame = match surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame) => frame,
            wgpu::CurrentSurfaceTexture::Suboptimal(frame) => {
                // Still presentable this frame, but reconfigure before the next one.
                if let Some(config) = &self.config {
                    surface.configure(device, config);
                }
                frame
            }
            wgpu::CurrentSurfaceTexture::Outdated => {
                if let Some(config) = &self.config {
                    surface.configure(device, config);
                }
                return;
            }
            wgpu::CurrentSurfaceTexture::Timeout
            | wgpu::CurrentSurfaceTexture::Occluded
            | wgpu::CurrentSurfaceTexture::Validation => {
                // Skip this frame and try again next time.
                return;
            }
            wgpu::CurrentSurfaceTexture::Lost => {
                // The surface needs to be recreated entirely; nothing more we
                // can do with the existing one here.
                return;
            }
        };

        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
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
                        // Must be Store, not Discard, or the cleared/rendered
                        // frame never actually makes it to the screen.
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            render_pass.set_pipeline(render_pipeline);
            render_pass.set_vertex_buffer(0, vertex_buffer.slice(..));
            render_pass.draw(0..self.vertex_count, 0..1);
        }

        queue.submit(std::iter::once(encoder.finish()));
        queue.present(frame);
    }
}

fn main() {
    AppWindow::new(WindowConfig::default(), App::new()).run();
}