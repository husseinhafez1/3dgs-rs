use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

/// Number of bits processed per radix-sort pass.
pub const RADIX_BITS: u32 = 8;
/// Number of buckets per pass.
pub const RADIX: usize = 1 << RADIX_BITS;
/// Number of passes needed to sort a full 32-bit key.
pub const PASSES: u32 = 32 / RADIX_BITS;
/// Threads per workgroup, matching `@workgroup_size` in the shader.
pub const WORKGROUP_SIZE: u32 = 256;

/// Map an `f32` to a `u32` whose unsigned ordering matches the float ordering.
pub fn sortable_key(value: f32) -> u32 {
    let bits = value.to_bits();
    if bits & 0x8000_0000 != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000
    }
}

/// Create the radix-sort compute pipeline.
pub fn create_pipeline(device: &wgpu::Device) -> wgpu::ComputePipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("radix_sort.wgsl"),
        source: wgpu::ShaderSource::Wgsl(include_str!("radix_sort.wgsl").into()),
    });

    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("compute_pipeline"),
        layout: None,
        module: &shader,
        entry_point: None,
        compilation_options: Default::default(),
        cache: Default::default(),
    })
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SortParams {
    num_elements: u32,
    num_blocks: u32,
    shift: u32,
    mode: u32,
}

/// GPU resources and bind groups for a multi-pass LSD radix sort.
pub struct RadixSort {
    num_elements: u32,
    num_blocks: u32,
    keys_a: wgpu::Buffer,
    // Only accessed through the ping-pong bind groups.
    #[allow(dead_code)]
    keys_b: wgpu::Buffer,
    indices_a: wgpu::Buffer,
    #[allow(dead_code)]
    indices_b: wgpu::Buffer,
    indices_identity: wgpu::Buffer,
    sorted_indices: wgpu::Buffer,
    histogram: wgpu::Buffer,
    #[allow(dead_code)]
    prefix: wgpu::Buffer,
    #[allow(dead_code)]
    bin_offsets: wgpu::Buffer,
    // Keep the parameter buffers alive for the bind groups.
    #[allow(dead_code)]
    params: Vec<wgpu::Buffer>,
    bind_groups: Vec<wgpu::BindGroup>,
}

impl RadixSort {
    pub fn new(device: &wgpu::Device, pipeline: &wgpu::ComputePipeline, num_elements: u32) -> Self {
        let num_blocks = num_elements.div_ceil(WORKGROUP_SIZE);
        let element_bytes = u64::from(num_elements) * 4;
        let histogram_bytes =
            u64::from(num_blocks) * RADIX as u64 * std::mem::size_of::<u32>() as u64;

        let storage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;

        let keys_a = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("radix_sort_keys_a"),
            size: element_bytes,
            usage: storage,
            mapped_at_creation: false,
        });
        let keys_b = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("radix_sort_keys_b"),
            size: element_bytes,
            usage: storage,
            mapped_at_creation: false,
        });
        let indices_a = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("radix_sort_indices_a"),
            size: element_bytes,
            usage: storage,
            mapped_at_creation: false,
        });
        let indices_b = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("radix_sort_indices_b"),
            size: element_bytes,
            usage: storage,
            mapped_at_creation: false,
        });

        let identity: Vec<u32> = (0..num_elements).collect();
        let indices_identity = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("radix_sort_indices_identity"),
            contents: bytemuck::cast_slice(&identity),
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        });

        let sorted_indices = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("radix_sort_sorted_indices"),
            size: element_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let histogram = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("radix_sort_histogram"),
            size: histogram_bytes,
            usage: storage,
            mapped_at_creation: false,
        });
        let prefix = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("radix_sort_prefix"),
            size: histogram_bytes,
            usage: storage,
            mapped_at_creation: false,
        });
        let bin_offsets = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("radix_sort_bin_offsets"),
            size: RADIX as u64 * 4,
            usage: storage,
            mapped_at_creation: false,
        });

        let bind_group_layout = pipeline.get_bind_group_layout(0);

        let mut params = Vec::with_capacity((PASSES * 3) as usize);
        let mut bind_groups = Vec::with_capacity((PASSES * 3) as usize);

        for pass in 0..PASSES {
            // After each pass the source and destination roles swap.
            let (keys_src, keys_dst, indices_src, indices_dst) = if pass % 2 == 0 {
                (&keys_a, &keys_b, &indices_a, &indices_b)
            } else {
                (&keys_b, &keys_a, &indices_b, &indices_a)
            };

            for mode in 0..3u32 {
                let sort_params = SortParams {
                    num_elements,
                    num_blocks,
                    shift: pass * RADIX_BITS,
                    mode,
                };
                let param_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("radix_sort_params"),
                    contents: bytemuck::bytes_of(&sort_params),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                });

                bind_groups.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("radix_sort_bind_group"),
                    layout: &bind_group_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: param_buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: keys_src.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: keys_dst.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: indices_src.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: indices_dst.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: histogram.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: prefix.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: bin_offsets.as_entire_binding(),
                        },
                    ],
                }));

                params.push(param_buffer);
            }
        }

        Self {
            num_elements,
            num_blocks,
            keys_a,
            keys_b,
            indices_a,
            indices_b,
            indices_identity,
            sorted_indices,
            histogram,
            prefix,
            bin_offsets,
            params,
            bind_groups,
        }
    }

    /// Sort `keys` on the GPU. The permutation is written to
    /// [`RadixSort::sorted_indices_buffer`] and is available after the returned
    /// command buffer has completed on the queue.
    pub fn sort(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pipeline: &wgpu::ComputePipeline,
        keys: &[u32],
    ) {
        assert_eq!(keys.len(), self.num_elements as usize);

        queue.write_buffer(&self.keys_a, 0, bytemuck::cast_slice(keys));

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("radix_sort_encoder"),
        });

        let element_bytes = u64::from(self.num_elements) * 4;
        encoder.copy_buffer_to_buffer(&self.indices_identity, 0, &self.indices_a, 0, element_bytes);

        for pass in 0..PASSES {
            let base = (pass * 3) as usize;

            encoder.clear_buffer(&self.histogram, 0, None);
            dispatch(
                &mut encoder,
                pipeline,
                &self.bind_groups[base],
                self.num_blocks,
            );

            dispatch(&mut encoder, pipeline, &self.bind_groups[base + 1], 1);

            dispatch(
                &mut encoder,
                pipeline,
                &self.bind_groups[base + 2],
                self.num_blocks,
            );
        }

        // PASSES is even, so the final result lands back in `indices_a`.
        encoder.copy_buffer_to_buffer(&self.indices_a, 0, &self.sorted_indices, 0, element_bytes);

        queue.submit(Some(encoder.finish()));
    }

    /// Buffer containing the sorted permutation from the last [`RadixSort::sort`].
    pub fn sorted_indices_buffer(&self) -> &wgpu::Buffer {
        &self.sorted_indices
    }

    /// Copy the sorted permutation back to the CPU. Intended for tests and
    /// debugging; the render path consumes the buffer directly.
    #[allow(dead_code)]
    pub fn read_sorted_indices(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> anyhow::Result<Vec<u32>> {
        let element_bytes = u64::from(self.num_elements) * 4;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("radix_sort_readback"),
            size: element_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("radix_sort_readback_encoder"),
        });
        encoder.copy_buffer_to_buffer(&self.sorted_indices, 0, &staging, 0, element_bytes);
        queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        device.poll(wgpu::PollType::wait_indefinitely())?;
        receiver.recv()??;

        let mapped = slice.get_mapped_range()?;
        let indices = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped);
        staging.unmap();

        Ok(indices)
    }
}

fn dispatch(
    encoder: &mut wgpu::CommandEncoder,
    pipeline: &wgpu::ComputePipeline,
    bind_group: &wgpu::BindGroup,
    workgroups: u32,
) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("radix_sort_pass"),
        timestamp_writes: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_group, &[]);
    pass.dispatch_workgroups(workgroups, 1, 1);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cpu_radix_sort_indices(keys: &[u32]) -> Vec<u32> {
        let mut order: Vec<u32> = (0..keys.len() as u32).collect();
        let mut scratch = vec![0u32; keys.len()];

        for shift in (0..32).step_by(RADIX_BITS as usize) {
            let mut counts = [0usize; RADIX];
            for &index in &order {
                let digit = ((keys[index as usize] >> shift) & (RADIX as u32 - 1)) as usize;
                counts[digit] += 1;
            }

            let mut offsets = [0usize; RADIX];
            let mut total = 0;
            for bucket in 0..RADIX {
                offsets[bucket] = total;
                total += counts[bucket];
            }

            for &index in &order {
                let digit = ((keys[index as usize] >> shift) & (RADIX as u32 - 1)) as usize;
                scratch[offsets[digit]] = index;
                offsets[digit] += 1;
            }

            std::mem::swap(&mut order, &mut scratch);
        }

        order
    }

    fn test_device() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            flags: Default::default(),
            memory_budget_thresholds: Default::default(),
            backend_options: Default::default(),
            display: None,
        });

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: true,
        }))
        .ok()?;

        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("radix_sort_test_device"),
            required_features: wgpu::Features::empty(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            required_limits: wgpu::Limits::default(),
            memory_hints: Default::default(),
            trace: wgpu::Trace::Off,
            default_queue: wgpu::QueueDescriptor::default(),
        }))
        .ok()
    }

    #[test]
    fn gpu_radix_sort_matches_cpu() {
        let _ = env_logger::builder().is_test(true).try_init();

        let Some((device, queue)) = test_device() else {
            eprintln!("skipping GPU radix sort test: no compatible adapter found");
            return;
        };

        // Deliberately not a multiple of the workgroup size, and with groups of
        // equal depths so the test also checks that scatter is stable.
        let num_elements = 10_000u32;
        let keys: Vec<u32> = (0..num_elements)
            .map(|index| {
                let depth = ((index / 3) as f32 - num_elements as f32 / 6.0) * 0.01;
                sortable_key(depth)
            })
            .collect();

        let expected = cpu_radix_sort_indices(&keys);

        let pipeline = create_pipeline(&device);
        let sorter = RadixSort::new(&device, &pipeline, num_elements);
        sorter.sort(&device, &queue, &pipeline, &keys);
        let actual = sorter.read_sorted_indices(&device, &queue).unwrap();

        assert_eq!(actual.len(), expected.len());
        if let Some(index) = actual.iter().zip(&expected).position(|(a, b)| a != b) {
            let start = index.saturating_sub(4);
            let end = (index + 5).min(actual.len());
            panic!(
                "GPU radix sort mismatch at index {index}: gpu={:?} cpu={:?}",
                &actual[start..end],
                &expected[start..end],
            );
        }
    }
}
