use std::borrow::Cow;
use std::thread;
use std::time::Instant;

// --- CPU (multi-threaded) example ---
// Splits a large sum computation across several threads to show CPU parallelism.
fn cpu_example() {
    println!("--- CPU (threads) example ---");

    let num_threads = 4;
    let total: u64 = 100_000_000;
    let chunk = total / num_threads as u64;

    let start = Instant::now();

    let mut handles = Vec::new();
    for i in 0..num_threads {
        let from = i as u64 * chunk;
        let to = if i == num_threads - 1 {
            total
        } else {
            from + chunk
        };

        // Each thread sums its own range of numbers.
        let handle = thread::spawn(move || -> u64 {
            let mut sum: u64 = 0;
            for n in from..to {
                sum = sum.wrapping_add(n);
            }
            println!("  Thread {} summed range [{}, {}) -> {}", i, from, to, sum);
            sum
        });
        handles.push(handle);
    }

    let mut total_sum: u64 = 0;
    for handle in handles {
        total_sum = total_sum.wrapping_add(handle.join().unwrap());
    }

    let elapsed = start.elapsed();
    println!(
        "CPU total sum = {} (computed with {} threads in {:?})",
        total_sum, num_threads, elapsed
    );
}

// --- GPU example ---
// Real GPU computation using wgpu.
fn gpu_example() {
    println!("--- GPU example (wgpu) ---");

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        .expect("No suitable GPU adapter found");

    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: None,
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_defaults(),
        },
        None,
    ))
    .expect("Failed to create GPU device");

    let input: [u32; 4] = [1, 2, 3, 4];
    let input_size = std::mem::size_of_val(&input) as wgpu::BufferAddress;

    let input_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Input Buffer"),
        size: input_size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&input_buffer, 0, bytemuck::cast_slice(&input));

    let output_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Output Buffer"),
        size: input_size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let staging_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Staging Buffer"),
        size: input_size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Bind Group Layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("Pipeline Layout"),
        bind_group_layouts: &[&bind_group_layout],
        push_constant_ranges: &[],
    });

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("Compute Shader"),
        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(r#"
            @group(0) @binding(0)
            var<storage, read> input: array<u32>;

            @group(0) @binding(1)
            var<storage, read_write> output: array<u32>;

            @compute @workgroup_size(4)
            fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
                let index = gid.x;
                if (index < arrayLength(&input)) {
                    output[index] = input[index] + 10u;
                }
            }
        "#)),
    });

    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("Compute Pipeline"),
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: "main",
    });

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Bind Group"),
        layout: &bind_group_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: input_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: output_buffer.as_entire_binding(),
            },
        ],
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("Command Encoder"),
    });

    {
        let mut compute_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Compute Pass"),
            timestamp_writes: None,
        });
        compute_pass.set_pipeline(&pipeline);
        compute_pass.set_bind_group(0, &bind_group, &[]);
        compute_pass.dispatch_workgroups(1, 1, 1);
    }

    encoder.copy_buffer_to_buffer(&output_buffer, 0, &staging_buffer, 0, input_size);
    queue.submit(Some(encoder.finish()));

    let result_slice = staging_buffer.slice(..);
    result_slice.map_async(wgpu::MapMode::Read, |_| {});
    device.poll(wgpu::Maintain::Wait);

    let mapped = result_slice.get_mapped_range();
    let result: Vec<u32> = bytemuck::cast_slice(&mapped).to_vec();
    drop(mapped);
    staging_buffer.unmap();

    println!("GPU input: {:?}", input);
    println!("GPU output: {:?}", result);
}

fn main() {
    println!("Hello, world!");

    cpu_example();
    gpu_example();
}
