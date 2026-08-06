use wgpu::{util::DeviceExt};
use std::borrow::Cow;
use bytemuck::cast_slice;
use winit::window::Window;

mod ply;
mod window;
use window::{AppWindow, WindowConfig, WindowHandler};

const SHADER_SPV: &[u8] = include_bytes!(env!("SHADER_SPV_PATH"));
const PORCUPINE_PLY: &str = "models/porcupine/Fisher_and_Porcupine_point_cloud.ply";

async fn run() {
    let input: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
    let byte_size = (input.len() * std::mem::size_of::<f32>()) as u64;

    let instance_descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    let instance = wgpu::Instance::new(instance_descriptor);
    let adapter = instance
    .request_adapter(&wgpu::RequestAdapterOptions::default())
    .await
    .expect("NO GPU ADAPTER FOUND");

    let device_descriptor = wgpu::DeviceDescriptor {
        label: Some("device"),
        required_features: wgpu::Features::PASSTHROUGH_SHADERS,
        ..Default::default()
    };
    let (device, queue) = adapter
    .request_device(&device_descriptor)
    .await
    .expect("FALED TO GET DEVICE");

    let storage = device.create_buffer_init(&wgpu::util::BufferInitDescriptor{
        label: Some("data"),
        contents: bytemuck::cast_slice(&input),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });

    let readback = device.create_buffer(&wgpu::BufferDescriptor{
        label: Some("readback"),
        size: byte_size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let spirv: &[u32] = cast_slice(SHADER_SPV);
    let module = unsafe {
        device.create_shader_module_passthrough(
            wgpu::ShaderModuleDescriptorPassthrough {
                label: Some("double_cs"),
                entry_points: Cow::Borrowed(&[wgpu::PassthroughShaderEntryPoint {
                    name: Cow::Borrowed("double_cs"),
                    workgroup_size: (64, 1, 1),
                }]),
                spirv: Some(Cow::Borrowed(spirv)),
                dxil: None,
                hlsl: None,
                metallib: None,
                msl: None,
                glsl: None,
                wgsl: None,
            },
        )
    };

    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });

    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: Some(&pipeline_layout),
        module: &module,
        entry_point: Some("double_cs"),
        compilation_options: Default::default(),
        cache: None,
    });

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: storage.as_entire_binding(),
        }],
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        let workgroups = (input.len() as u32).div_ceil(64);
        pass.dispatch_workgroups(workgroups, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&storage, 0, &readback, 0, byte_size);
    let submission = queue.submit(Some(encoder.finish()));
    let slice = readback.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    let _result = device.poll(wgpu::PollType::Wait {
        submission_index: Some(submission),
        timeout: None,
    });
    let data = slice.get_mapped_range().unwrap();
    let result: &[f32] = bytemuck::cast_slice(&data);
    println!("input:  {:?}", input);
    println!("output: {:?}", result);
}

struct App {
    width: u32,
    height: u32,
}

impl App {
    fn new() -> Self {
        Self { width: 0, height: 0 }
    }
}

impl WindowHandler for App {
    fn init(&mut self, window: &Window) {
        let size = window.inner_size();
        self.width = size.width;
        self.height = size.height;

        let scene = ply::load_ply(PORCUPINE_PLY).expect("failed to load porcupine ply");
        println!("loaded {} splats from {}", scene.splats.len(), PORCUPINE_PLY);

        pollster::block_on(run());
    }

    fn resized(&mut self, width: u32, height: u32) {
        self.width = width;
        self.height = height;
    }

    fn redraw(&mut self, _window: &Window) {}
}

fn main() {
    AppWindow::new(WindowConfig::default(), App::new()).run();
}