// LSD radix sort over 32-bit keys, eight bits per pass.
//
// The same entry point implements three kernels, selected by `params.mode`:
//   0: histogram, 1: block prefix scan, 2: scatter.
// A single pipeline is reused for every pass by rebinding the ping-pong buffers.

const RADIX: u32 = 256u;
const WORKGROUP_SIZE: u32 = 256u;

struct Params {
    num_elements: u32,
    num_blocks: u32,
    shift: u32,
    mode: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> keys_src: array<u32>;
@group(0) @binding(2) var<storage, read_write> keys_dst: array<u32>;
@group(0) @binding(3) var<storage, read> indices_src: array<u32>;
@group(0) @binding(4) var<storage, read_write> indices_dst: array<u32>;
@group(0) @binding(5) var<storage, read_write> histogram: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> prefix: array<u32>;
@group(0) @binding(7) var<storage, read_write> bin_offsets: array<u32>;

var<workgroup> bin_totals: array<u32, 256>;
var<workgroup> local_digits: array<u32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    switch params.mode {
        case 0: {
            histogram_main(global_id.x);
        }
        case 1: {
            scan_main(local_id.x);
        }
        case 2: {
            scatter_main(global_id.x);
        }
        default: {}
    }
}

fn histogram_main(index: u32) {
    if index >= params.num_elements {
        return;
    }

    let key = keys_src[index];
    let digit = (key >> params.shift) & (RADIX - 1u);
    let block = index / WORKGROUP_SIZE;
    atomicAdd(&histogram[digit * params.num_blocks + block], 1u);
}

fn scan_main(bin: u32) {
    var running: u32 = 0u;
    for (var block: u32 = 0u; block < params.num_blocks; block = block + 1u) {
        let index = bin * params.num_blocks + block;
        let count = atomicLoad(&histogram[index]);
        prefix[index] = running;
        running = running + count;
    }

    bin_totals[bin] = running;
    workgroupBarrier();

    var offset: u32 = 0u;
    for (var previous: u32 = 0u; previous < bin; previous = previous + 1u) {
        offset = offset + bin_totals[previous];
    }
    bin_offsets[bin] = offset;
}

fn scatter_main(index: u32) {
    let local = index % WORKGROUP_SIZE;
    let is_active = index < params.num_elements;

    var key: u32 = 0u;
    var owner: u32 = 0u;
    var digit: u32 = 0u;
    if is_active {
        key = keys_src[index];
        owner = indices_src[index];
        digit = (key >> params.shift) & (RADIX - 1u);
    }

    local_digits[local] = digit;
    workgroupBarrier();

    if !is_active {
        return;
    }

    // Stable rank within the block: count preceding threads with the same
    // digit. Combined with the block prefix this preserves the input order for
    // equal digits, which LSD radix sort requires.
    var rank: u32 = 0u;
    for (var previous: u32 = 0u; previous < local; previous = previous + 1u) {
        if local_digits[previous] == digit {
            rank = rank + 1u;
        }
    }

    let block = index / WORKGROUP_SIZE;
    let position = bin_offsets[digit] + prefix[digit * params.num_blocks + block] + rank;

    keys_dst[position] = key;
    indices_dst[position] = owner;
}
