const std = @import("std");
const abi = @import("abi");
const util_mod = @import("util");
const hal = @import("hal/hal.zig");
const kfd_aql = @import("hal/kfd_aql.zig");
const hip_thin = @import("hal/hip_thin.zig");
const elf_hsaco = @import("hal/elf_hsaco.zig");
const safetensors = @import("loader/safetensors.zig");
const hi2 = @import("loader/hi2_repack.zig");
const hix2pack = @import("loader/hix2pack.zig");
const model_pack = @import("model/pack.zig");
const pack_inkling2 = @import("model/inkling2/pack.zig");
const pack_inkling2_test = @import("model/inkling2/pack_test.zig");
const hf_hub = @import("loader/hf_hub.zig");
const model_config = @import("loader/model_config.zig");
const model_resolver = @import("cli/model_resolver.zig");
const tokenizer = @import("loader/tokenizer.zig");
const arena = @import("mem/arena.zig");
const hazards = @import("mem/hazards.zig");
const vpage = @import("mem/vpage.zig");
const vpage_test = @import("mem/vpage_test.zig");
const kv_offload = @import("mem/kv_offload.zig");
const kv_offload_test = @import("mem/kv_offload_test.zig");
const expert_pager = @import("mem/expert_pager.zig");
const inkling2_expert_pager = @import("mem/inkling2_expert_pager.zig");
const moe_offload_test = @import("mem/moe_offload_test.zig");
const kv_conv_pager = @import("model/inkling2/kv_conv_pager.zig");
const radix_tree = @import("mem/radix_tree.zig");
const layer0 = @import("model/inkling2/layer0.zig");
const hi2_v5_test = @import("model/hi2_v5_test.zig");
const qwen4_test = @import("model/qwen4/test_ops.zig");
const qwen4_runner = @import("model/qwen4/runner.zig");
const qwen4_e2e_test = @import("model/qwen4/e2e_test.zig");
const qwen4_tp_test = @import("model/qwen4/tp_test.zig");
const cfg = @import("model/inkling2/config.zig").Inkling2Config;
const decode = @import("model/inkling2/decode.zig");
const decode_test = @import("model/inkling2/decode_test.zig");
const prefill = @import("model/inkling2/prefill.zig");
const prefill_test = @import("model/inkling2/prefill_test.zig");
const batched_decode = @import("model/inkling2/batched_decode.zig");
const batched_decode_test = @import("model/inkling2/batched_decode_test.zig");
const dspark = @import("model/inkling2/dspark.zig");
const dspark_test = @import("model/inkling2/dspark_test.zig");
const multimodal_decode = @import("server/multimodal_decode.zig");
const openai_anthropic = @import("server/openai_anthropic.zig");
const io_uring_http = @import("server/io_uring_http.zig");
const continuous_batch = @import("model/inkling2/engine.zig");
const continuous_batch_bench = @import("model/inkling2/engine_bench.zig");
const p2p_tp = @import("sched/p2p_tp.zig");
const ebpf_monitor = @import("sched/ebpf_monitor.zig");
const vcn = @import("hal/vcn.zig");
const vision = @import("model/inkling2/vision.zig");
const vision_test = @import("model/inkling2/vision_test.zig");
const cli_suites = @import("cli/suites.zig");
const cli_serve = @import("cli/serve.zig");
const cli_graphs_bench = @import("cli/graphs_bench.zig");

const nowNs = util_mod.common.nowNs;

comptime {
    if (@sizeOf(abi.Hix2PingArgs) != 16) @compileError("Hix2PingArgs size mismatch");
    if (@sizeOf(abi.Hix2Fwht128Args) != 32) @compileError("Hix2Fwht128Args size mismatch");
    if (@sizeOf(abi.Hix2FwhtScaleArgs) != 48) @compileError("Hix2FwhtScaleArgs size mismatch");
    if (@sizeOf(abi.Hix2GemvArgs) != 112) @compileError("Hix2GemvArgs size mismatch");
}

fn parseBoolToggle(s: []const u8) !bool {
    if (std.ascii.eqlIgnoreCase(s, "on") or std.ascii.eqlIgnoreCase(s, "true") or std.mem.eql(u8, s, "1")) return true;
    if (std.ascii.eqlIgnoreCase(s, "off") or std.ascii.eqlIgnoreCase(s, "false") or std.mem.eql(u8, s, "0")) return false;
    return error.InvalidArgs;
}

fn printUsage(out: anytype) !void {
    try out.print(
        \\hix2 — Zero-ROCm Bare-Metal RDNA2 (gfx1030) Inference Engine
        \\
        \\Serve / Pack (CLI flags override HIX2_* environment variables):
        \\  --serve [<model>]               Start OpenAI + Anthropic io_uring HTTP/SSE server
        \\  --model <org/repo|dir|pack>     HF repo, local HF dir, or .hix2pack (env: HIX2_MODEL)
        \\  --revision <rev>                HF branch/tag/commit (env: HIX2_REVISION, default: main)
        \\  --cache-dir <dir>               HF cache root (env: HIX2_CACHE_DIR / HF_HOME, default: ~/.cache/huggingface)
        \\  --hf-token <token>              HF auth token (env: HF_TOKEN / HUGGING_FACE_HUB_TOKEN)
        \\  --offline                       Use only locally cached HF snapshot (env: HF_HUB_OFFLINE=1)
        \\  --prune-safetensors             Delete *.safetensors after verified pack (env: HIX2_PRUNE_SAFETENSORS=1)
        \\  --served-model-name <name>      Override model id in /v1/models (env: HIX2_SERVED_MODEL_NAME)
        \\  --test-hf <org/repo>            Verify HF Hub HTTPS + config.json without downloading weights
        \\  --host <ip>                     Listen IP (env: HIX2_HOST, default: 0.0.0.0)
        \\  --port <port>                   Listen port (env: HIX2_PORT, default: 8000)
        \\  --pack-file <path>              Load 128 B-aligned .hix2pack model file (env: HIX2_PACK_FILE)
        \\  --tokenizer <path>              Load HuggingFace tokenizer.json (env: HIX2_TOKENIZER)
        \\  --draft-vocab <path|full|none>  Override embedded DSpark 32K hot vocab (env: HIX2_DRAFT_VOCAB)
        \\  --tp <1|2|4>                    Tensor-parallel world size (env: HIX2_TP, default: 1)
        \\  --gpus <csv>                    Comma-separated KFD GPU indices (env: HIX2_GPUS)
        \\  --gpu <n>                       Single GPU index (env: HIX2_GPU, default: 0)
        \\  --max-seq-len <n>               Max KV context (env: HIX2_MAX_SEQ_LEN; default: model max {d} auto-fit to VRAM)
        \\  --kv-cache <fp16|int8>          KV cache precision (env: HIX2_KV_CACHE, default: int8 for inkling2, fp16 for qwen4)
        \\  --kv-blocks <n>                 Physical KV blocks per visit (env: HIX2_KV_BLOCKS, default: auto)
        \\  --kv-offload-ram-mb <n>         Pinned Host RAM KV offload pool MiB (env: HIX2_KV_OFFLOAD_RAM_MB, default: 0)
        \\  --kv-offload-disk <path>        Optional KV disk spill file path (env: HIX2_KV_OFFLOAD_DISK)
        \\  --qsa-ws-vram-slots <n>         Qwen4 sparse QSA working-set VRAM slots (env: HIX2_QSA_WS_VRAM_SLOTS, default: 0=off)
        \\  --moe-offload-vram-mb <n>       MoE expert VRAM pool budget MiB (env: HIX2_MOE_OFFLOAD_VRAM_MB, default: 0)
        \\  --moe-offload-ram-mb <n>        MoE expert Pinned Host RAM MiB (env: HIX2_MOE_OFFLOAD_RAM_MB, default: 0=all)
        \\  --moe-offload-disk <path>       Optional MoE expert disk spill file (env: HIX2_MOE_OFFLOAD_DISK)
        \\  --moe-lookahead <on|off>        Zero-weight k_dma=1 MoE lookahead prefetch (env: HIX2_MOE_LOOKAHEAD, default: on)
        \\  --gpu-memory-utilization <f>    Fraction of GPU VRAM budget for auto-sizing (env: HIX2_GPU_MEMORY_UTILIZATION, default: 0.90)
        \\  --dense-mode <auto|fp16|w8a16>  Decode dense projection precision (env: HIX2_DENSE_MODE, default: auto)
        \\  --moe-prefill-act <int8|fp16>   MoE prefill activation mode on single-copy HI2 weights (env: HIX2_MOE_PREFILL_ACT, default: int8)
        \\  --ple-storage <auto|ram|disk>   Qwen4 PLE n-gram table backing (env: HIX2_PLE_STORAGE, default: auto)
        \\  --speculator <auto|none|dspark> Speculative decoder mode (env: HIX2_SPECULATOR, default: auto)
        \\  --spec-steps <1..7>             Initial DSpark speculative draft tokens (env: HIX2_SPEC_STEPS, default: 3)
        \\  --vcn <auto|off>                VCN 3.0/4.0 hardware JPEG/MJPEG decode (env: HIX2_VCN, default: auto)
        \\  --megakernel <on|off>           Persistent 48-visit decode megakernel (env: HIX2_MEGAKERNEL, default: on)
        \\  --graphs <on|off>               Reusable AQL command graph capture/replay (env: HIX2_GRAPHS, default: on)
        \\  --max-active-seqs <1..64>       Max concurrent scheduler slots (env: HIX2_MAX_ACTIVE_SEQS, default: 8)
        \\  --max-snapshots <0..128>        Radix prefix snapshot cache slots (env: HIX2_MAX_SNAPSHOTS, default: 16)
        \\  --prefill-chunk <32..2048>      Chunked prefill token budget (env: HIX2_PREFILL_CHUNK, default: 256 serve / 512 bench)
        \\  --vision-max-cells <16..16384>  ViT cell capacity per request (env: HIX2_VISION_MAX_CELLS)
        \\  --vision-max-images <1..256>    ViT image/frame capacity per request (env: HIX2_VISION_MAX_IMAGES)
        \\  --max-conns <1..1024>           Max HTTP concurrent sockets (env: HIX2_MAX_CONNS, default: 32)
        \\  --max-body-mb <1..512>          Max HTTP request body size in MiB (env: HIX2_MAX_BODY_MB, default: 64)
        \\  --max-header-kb <4..1024>       Max HTTP header size in KiB (env: HIX2_MAX_HEADER_KB, default: 64)
        \\  --hsaco-dir <dir>               Override offline .hsaco kernel directory (env: HIX2_HSACO_DIR)
        \\  --backend <kfd|hip>             HAL backend (env: HIX2_BACKEND, default: kfd; hip native-only for rocprof/rocgdb)
        \\  --pack-model <dir>              Repack safetensors directory into .hix2pack
        \\  --pack-out <path>               Output .hix2pack path (default: /tmp/inkling2-mini-hi2v41.hix2pack)
        \\
        \\Diagnostics / Validation:
        \\  --smoke                         Run KFD doorbell + FWHT-128 + HI2 GEMV smoke checks
        \\  --test-layer0                   Run single-layer Inkling-2-Mini FP64/PyTorch parity suite
        \\  --test-decode | --contract      Run 48-visit decode megakernel & determinism contract suite
        \\  --test-prefill                  Run sdot4 chunked prefill parity & latency suite
        \\  --concurrency | --bench-attn | --bench-decode-l3 | --vision | --bench-sched
        \\  --test-graphs | --bench-16k1k
        \\  --test-spec [dspark] | --test-loader --model-dir <dir> | --test-real-inkling2 | --test-real-qwen4
        \\  --test-server | --test-p2p | --test-tp | --test-ebpf | --test-vpage | --test-kv-offload | --test-moe-offload | --test-hi2v5 | --test-qwen4 | --test-qwen4-e2e | --test-qwen4-megakernel | --test-qwen4-tp
        \\  --prefill-len <n> | --iters <n> | --ref <path>
        \\  -h, --help                      Show this help message
        \\
    , .{cfg.max_position_embeddings});
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;

    var stdout_buf: [4096]u8 = undefined;
    var stdout_w = std.Io.File.stdout().writerStreaming(io, &stdout_buf);
    const out = &stdout_w.interface;
    defer out.flush() catch {};

    var backend_kind: hal.BackendKind = .kfd_aql;
    var gpu_idx: u32 = 0;
    var hsaco_dir_opt: ?[]const u8 = null;
    var iters: u32 = 200;
    var explicit_smoke = false;
    var ref_path: ?[]const u8 = null;
    var run_test_layer0 = false;
    var run_test_decode = false;
    var run_contract = false;
    var run_concurrency = false;
    var run_bench_attn = false;
    var run_bench_decode_l3 = false;
    var run_test_prefill = false;
    var test_spec: ?continuous_batch.SpeculatorKind = null;
    var run_vision = false;
    var draft_vocab_path: ?[]const u8 = null;
    var prefill_len: usize = 16384;
    var prefill_chunk_opt: ?usize = null;
    var run_test_loader = false;
    var model_dir_path: ?[]const u8 = null;
    var tokenizer_path: ?[]const u8 = null;
    var run_bench_sched = false;
    var run_test_server = false;
    var run_serve = false;
    var run_test_real_inkling2 = false;
    var run_test_real_qwen4 = false;
    var pack_model_dir: ?[]const u8 = null;
    var pack_out_path: ?[]const u8 = null;
    var pack_file_path: ?[]const u8 = null;
    var model_spec: ?[]const u8 = null;
    var revision_opt: ?[]const u8 = null;
    var cache_dir_opt: ?[]const u8 = null;
    var hf_token_opt: ?[]const u8 = null;
    var offline_mode: bool = false;
    var prune_safetensors: bool = false;
    var served_model_name_opt: ?[]const u8 = null;
    var test_hf_repo: ?[]const u8 = null;
    var serve_host: []const u8 = "0.0.0.0";
    var serve_port: u16 = 8000;
    var max_seq_len_opt: ?usize = null;
    var kv_blocks_opt: ?usize = null;
    var kv_offload_ram_mb: usize = 0;
    var kv_offload_disk_path: ?[]const u8 = null;
    var qsa_ws_vram_slots: u32 = 0;
    var moe_offload_vram_mb: usize = 0;
    var moe_offload_ram_mb: usize = 0;
    var moe_offload_disk_path: ?[]const u8 = null;
    var moe_lookahead: bool = true;
    var gpu_mem_util: f64 = 0.90;
    var kv_cache_mode_opt: ?kv_conv_pager.KvCacheMode = null;
    var dense_mode: continuous_batch.DenseMode = .auto;
    var moe_prefill_act: continuous_batch.MoePrefillAct = .int8;
    var ple_storage: qwen4_runner.PleStorageMode = .auto;
    var speculator_mode: continuous_batch.SpeculatorMode = .auto;
    var spec_steps: u32 = 3;
    var vcn_mode: continuous_batch.VcnMode = .auto;
    var enable_megakernel: bool = true;
    var enable_graphs: bool = true;
    var max_active_seqs: usize = continuous_batch.DEFAULT_MAX_ACTIVE_SEQS;
    var max_snapshots: usize = continuous_batch.DEFAULT_MAX_SNAPSHOTS;
    var vision_max_cells_opt: ?usize = null;
    var vision_max_images_opt: ?usize = null;
    var max_conns: usize = io_uring_http.MAX_CONNS;
    var max_body_mb: usize = io_uring_http.MAX_BODY_BYTES / (1024 * 1024);
    var max_header_kb: usize = io_uring_http.MAX_HEADER_BYTES / 1024;
    var tp_world: u32 = 1;
    var gpus_csv: ?[]const u8 = null;
    var run_test_p2p = false;
    var run_test_tp = false;
    var run_test_ebpf = false;
    var run_test_vpage = false;
    var run_test_kv_offload = false;
    var run_test_moe_offload = false;
    var run_test_hi2v5 = false;
    var run_test_qwen4 = false;
    var run_test_qwen4_e2e = false;
    var run_test_graphs = false;
    var run_bench_16k1k = false;
    var run_test_qwen4_megakernel = false;
    var run_test_qwen4_tp = false;

    // Populate defaults from HIX2_* environment variables (CLI flags override these).
    const em = init.environ_map;
    if (em.get("HIX2_HOST")) |v| if (v.len > 0) {
        serve_host = v;
    };
    if (em.get("HIX2_PORT")) |v| if (v.len > 0) {
        serve_port = std.fmt.parseInt(u16, v, 10) catch return error.InvalidArgs;
    };
    if (em.get("HIX2_PACK_FILE")) |v| if (v.len > 0) {
        pack_file_path = v;
    };
    if (em.get("HIX2_MODEL")) |v| if (v.len > 0) {
        model_spec = v;
    };
    if (em.get("HIX2_REVISION")) |v| if (v.len > 0) {
        revision_opt = v;
    };
    if (em.get("HIX2_SERVED_MODEL_NAME")) |v| if (v.len > 0) {
        served_model_name_opt = v;
    };
    if (em.get("HF_HUB_OFFLINE")) |v| if (std.mem.eql(u8, v, "1") or std.ascii.eqlIgnoreCase(v, "true")) {
        offline_mode = true;
    };
    if (em.get("HIX2_OFFLINE")) |v| if (std.mem.eql(u8, v, "1") or std.ascii.eqlIgnoreCase(v, "true")) {
        offline_mode = true;
    };
    if (em.get("HIX2_PRUNE_SAFETENSORS")) |v| if (std.mem.eql(u8, v, "1") or std.ascii.eqlIgnoreCase(v, "true")) {
        prune_safetensors = true;
    };
    if (em.get("HIX2_TOKENIZER")) |v| if (v.len > 0) {
        tokenizer_path = v;
    };
    if (em.get("HIX2_DRAFT_VOCAB")) |v| if (v.len > 0) {
        draft_vocab_path = v;
    };
    if (em.get("HIX2_HSACO_DIR")) |v| if (v.len > 0) {
        hsaco_dir_opt = v;
    };
    if (em.get("HIX2_BACKEND")) |v| if (v.len > 0) {
        if (std.mem.eql(u8, v, "kfd")) {
            backend_kind = .kfd_aql;
        } else if (std.mem.eql(u8, v, "hip")) {
            backend_kind = .hip_thin;
        } else return error.InvalidArgs;
    };
    if (em.get("HIX2_TP")) |v| if (v.len > 0) {
        tp_world = std.fmt.parseInt(u32, v, 10) catch return error.InvalidArgs;
    };
    if (em.get("HIX2_GPU")) |v| if (v.len > 0) {
        gpu_idx = std.fmt.parseInt(u32, v, 10) catch return error.InvalidArgs;
    };
    if (em.get("HIX2_GPUS")) |v| if (v.len > 0) {
        gpus_csv = v;
    };
    if (em.get("HIX2_MAX_SEQ_LEN")) |v| if (v.len > 0) {
        const parsed = std.fmt.parseInt(usize, v, 10) catch return error.InvalidArgs;
        if (parsed < 128) return error.InvalidArgs;
        max_seq_len_opt = parsed;
    };
    if (em.get("HIX2_KV_CACHE")) |v| if (v.len > 0) {
        if (std.mem.eql(u8, v, "fp16")) {
            kv_cache_mode_opt = .fp16;
        } else if (std.mem.eql(u8, v, "int8")) {
            kv_cache_mode_opt = .int8_per32;
        } else return error.InvalidArgs;
    };
    if (em.get("HIX2_KV_BLOCKS")) |v| if (v.len > 0) {
        const parsed = std.fmt.parseInt(usize, v, 10) catch return error.InvalidArgs;
        if (parsed < 16) return error.InvalidArgs;
        kv_blocks_opt = parsed;
    };
    if (em.get("HIX2_KV_OFFLOAD_RAM_MB")) |v| if (v.len > 0) {
        kv_offload_ram_mb = std.fmt.parseInt(usize, v, 10) catch return error.InvalidArgs;
    };
    if (em.get("HIX2_KV_OFFLOAD_DISK")) |v| if (v.len > 0) {
        kv_offload_disk_path = v;
    };
    if (em.get("HIX2_QSA_WS_VRAM_SLOTS")) |v| if (v.len > 0) {
        qsa_ws_vram_slots = std.fmt.parseInt(u32, v, 10) catch return error.InvalidArgs;
    };
    if (em.get("HIX2_MOE_OFFLOAD_VRAM_MB")) |v| if (v.len > 0) {
        moe_offload_vram_mb = std.fmt.parseInt(usize, v, 10) catch return error.InvalidArgs;
    };
    if (em.get("HIX2_MOE_OFFLOAD_RAM_MB")) |v| if (v.len > 0) {
        moe_offload_ram_mb = std.fmt.parseInt(usize, v, 10) catch return error.InvalidArgs;
    };
    if (em.get("HIX2_MOE_OFFLOAD_DISK")) |v| if (v.len > 0) {
        moe_offload_disk_path = v;
    };
    if (em.get("HIX2_MOE_LOOKAHEAD")) |v| if (v.len > 0) {
        moe_lookahead = try parseBoolToggle(v);
    };
    if (em.get("HIX2_GPU_MEMORY_UTILIZATION")) |v| if (v.len > 0) {
        const parsed = std.fmt.parseFloat(f64, v) catch return error.InvalidArgs;
        if (parsed < 0.10 or parsed > 0.98) return error.InvalidArgs;
        gpu_mem_util = parsed;
    };
    if (em.get("HIX2_DENSE_MODE")) |v| if (v.len > 0) {
        dense_mode = try continuous_batch.parseDenseMode(v);
    };
    if (em.get("HIX2_MOE_PREFILL_ACT")) |v| if (v.len > 0) {
        moe_prefill_act = try continuous_batch.parseMoePrefillAct(v);
    };
    if (em.get("HIX2_PLE_STORAGE")) |v| if (v.len > 0) {
        ple_storage = try qwen4_runner.parsePleStorageMode(v);
    };
    if (em.get("HIX2_SPECULATOR")) |v| if (v.len > 0) {
        speculator_mode = try continuous_batch.parseSpeculatorMode(v);
    };
    if (em.get("HIX2_SPEC_STEPS")) |v| if (v.len > 0) {
        const parsed = std.fmt.parseInt(u32, v, 10) catch return error.InvalidArgs;
        if (parsed == 0 or parsed > 7) return error.InvalidArgs;
        spec_steps = parsed;
    };
    if (em.get("HIX2_VCN")) |v| if (v.len > 0) {
        vcn_mode = try continuous_batch.parseVcnMode(v);
    };
    if (em.get("HIX2_MEGAKERNEL")) |v| if (v.len > 0) {
        enable_megakernel = try parseBoolToggle(v);
    };
    if (em.get("HIX2_GRAPHS")) |v| if (v.len > 0) {
        enable_graphs = try parseBoolToggle(v);
    };
    if (em.get("HIX2_MAX_ACTIVE_SEQS")) |v| if (v.len > 0) {
        const parsed = std.fmt.parseInt(usize, v, 10) catch return error.InvalidArgs;
        if (parsed == 0 or parsed > continuous_batch.MAX_ACTIVE_SEQS_LIMIT) return error.InvalidArgs;
        max_active_seqs = parsed;
    };
    if (em.get("HIX2_MAX_SNAPSHOTS")) |v| if (v.len > 0) {
        const parsed = std.fmt.parseInt(usize, v, 10) catch return error.InvalidArgs;
        if (parsed > continuous_batch.MAX_SNAPSHOTS_LIMIT) return error.InvalidArgs;
        max_snapshots = parsed;
    };
    if (em.get("HIX2_PREFILL_CHUNK")) |v| if (v.len > 0) {
        const parsed = std.fmt.parseInt(usize, v, 10) catch return error.InvalidArgs;
        if (parsed < 32 or parsed > 2048) return error.InvalidArgs;
        prefill_chunk_opt = parsed;
    };
    if (em.get("HIX2_VISION_MAX_CELLS")) |v| if (v.len > 0) {
        const parsed = std.fmt.parseInt(usize, v, 10) catch return error.InvalidArgs;
        if (parsed < 16 or parsed > 16384) return error.InvalidArgs;
        vision_max_cells_opt = parsed;
    };
    if (em.get("HIX2_VISION_MAX_IMAGES")) |v| if (v.len > 0) {
        const parsed = std.fmt.parseInt(usize, v, 10) catch return error.InvalidArgs;
        if (parsed == 0 or parsed > 256) return error.InvalidArgs;
        vision_max_images_opt = parsed;
    };
    if (em.get("HIX2_MAX_CONNS")) |v| if (v.len > 0) {
        const parsed = std.fmt.parseInt(usize, v, 10) catch return error.InvalidArgs;
        if (parsed == 0 or parsed > 1024) return error.InvalidArgs;
        max_conns = parsed;
    };
    if (em.get("HIX2_MAX_BODY_MB")) |v| if (v.len > 0) {
        const parsed = std.fmt.parseInt(usize, v, 10) catch return error.InvalidArgs;
        if (parsed == 0 or parsed > 512) return error.InvalidArgs;
        max_body_mb = parsed;
    };
    if (em.get("HIX2_MAX_HEADER_KB")) |v| if (v.len > 0) {
        const parsed = std.fmt.parseInt(usize, v, 10) catch return error.InvalidArgs;
        if (parsed < 4 or parsed > 1024) return error.InvalidArgs;
        max_header_kb = parsed;
    };

    var arg_it = std.process.Args.iterate(init.minimal.args);
    _ = arg_it.next(); // argv[0]
    while (arg_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            try printUsage(out);
            return;
        } else if (std.mem.eql(u8, arg, "--backend")) {
            const v = arg_it.next() orelse return error.InvalidArgs;
            if (std.mem.eql(u8, v, "kfd")) {
                backend_kind = .kfd_aql;
            } else if (std.mem.eql(u8, v, "hip")) {
                backend_kind = .hip_thin;
            } else {
                return error.InvalidArgs;
            }
        } else if (std.mem.eql(u8, arg, "--gpu")) {
            const v = arg_it.next() orelse return error.InvalidArgs;
            gpu_idx = try std.fmt.parseInt(u32, v, 10);
        } else if (std.mem.eql(u8, arg, "--hsaco-dir")) {
            hsaco_dir_opt = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--iters")) {
            const v = arg_it.next() orelse return error.InvalidArgs;
            iters = try std.fmt.parseInt(u32, v, 10);
        } else if (std.mem.eql(u8, arg, "--smoke")) {
            explicit_smoke = true;
        } else if (std.mem.eql(u8, arg, "--ref")) {
            ref_path = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--test-layer0")) {
            run_test_layer0 = true;
        } else if (std.mem.eql(u8, arg, "--test-decode")) {
            run_test_decode = true;
        } else if (std.mem.eql(u8, arg, "--contract")) {
            run_contract = true;
        } else if (std.mem.eql(u8, arg, "--concurrency")) {
            run_concurrency = true;
        } else if (std.mem.eql(u8, arg, "--bench-attn")) {
            run_bench_attn = true;
        } else if (std.mem.eql(u8, arg, "--bench-decode-l3")) {
            run_bench_decode_l3 = true;
        } else if (std.mem.eql(u8, arg, "--test-prefill")) {
            run_test_prefill = true;
        } else if (std.mem.eql(u8, arg, "--test-spec")) {
            var look = arg_it;
            if (look.next()) |peek| {
                if (!std.mem.startsWith(u8, peek, "-")) {
                    _ = arg_it.next();
                    test_spec = continuous_batch.parseSpeculatorKind(peek) catch {
                        try out.print("Error: unknown --test-spec '{s}' (supported: dspark)\n", .{peek});
                        return error.InvalidArgs;
                    };
                    continue;
                }
            }
            test_spec = .dspark;
        } else if (std.mem.eql(u8, arg, "--vision")) {
            run_vision = true;
        } else if (std.mem.eql(u8, arg, "--draft-vocab")) {
            draft_vocab_path = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--prefill-len")) {
            const v = arg_it.next() orelse return error.InvalidArgs;
            prefill_len = try std.fmt.parseInt(usize, v, 10);
        } else if (std.mem.eql(u8, arg, "--prefill-chunk")) {
            const v = arg_it.next() orelse return error.InvalidArgs;
            const parsed = try std.fmt.parseInt(usize, v, 10);
            if (parsed < 32 or parsed > 2048) return error.InvalidArgs;
            prefill_chunk_opt = parsed;
        } else if (std.mem.eql(u8, arg, "--test-loader")) {
            run_test_loader = true;
        } else if (std.mem.eql(u8, arg, "--model-dir")) {
            model_dir_path = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--tokenizer")) {
            tokenizer_path = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--pack-model")) {
            pack_model_dir = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--pack-out")) {
            pack_out_path = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--pack-file")) {
            pack_file_path = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--model")) {
            model_spec = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--revision")) {
            revision_opt = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--cache-dir")) {
            cache_dir_opt = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--hf-token")) {
            hf_token_opt = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--offline")) {
            offline_mode = true;
        } else if (std.mem.eql(u8, arg, "--prune-safetensors")) {
            prune_safetensors = true;
        } else if (std.mem.eql(u8, arg, "--served-model-name")) {
            served_model_name_opt = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--test-hf")) {
            test_hf_repo = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--test-real-inkling2")) {
            run_test_real_inkling2 = true;
        } else if (std.mem.eql(u8, arg, "--test-real-qwen4")) {
            run_test_real_qwen4 = true;
        } else if (std.mem.eql(u8, arg, "--bench-sched")) {
            run_bench_sched = true;
        } else if (std.mem.eql(u8, arg, "--test-server")) {
            run_test_server = true;
        } else if (std.mem.eql(u8, arg, "--serve")) {
            run_serve = true;
            var look = arg_it;
            if (look.next()) |peek| {
                if (!std.mem.startsWith(u8, peek, "-")) {
                    _ = arg_it.next();
                    model_spec = peek;
                }
            }
        } else if (std.mem.eql(u8, arg, "--host")) {
            serve_host = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--port")) {
            const pv = arg_it.next() orelse return error.InvalidArgs;
            serve_port = try std.fmt.parseInt(u16, pv, 10);
        } else if (std.mem.eql(u8, arg, "--max-seq-len")) {
            const msv = arg_it.next() orelse return error.InvalidArgs;
            const parsed = try std.fmt.parseInt(usize, msv, 10);
            if (parsed < 128) return error.InvalidArgs;
            max_seq_len_opt = parsed;
        } else if (std.mem.eql(u8, arg, "--kv-blocks")) {
            const kvbv = arg_it.next() orelse return error.InvalidArgs;
            const parsed = try std.fmt.parseInt(usize, kvbv, 10);
            if (parsed < 16) return error.InvalidArgs;
            kv_blocks_opt = parsed;
        } else if (std.mem.eql(u8, arg, "--kv-offload-ram-mb")) {
            const rmb = arg_it.next() orelse return error.InvalidArgs;
            kv_offload_ram_mb = try std.fmt.parseInt(usize, rmb, 10);
        } else if (std.mem.eql(u8, arg, "--kv-offload-disk")) {
            kv_offload_disk_path = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--moe-offload-vram-mb")) {
            const vmb = arg_it.next() orelse return error.InvalidArgs;
            moe_offload_vram_mb = try std.fmt.parseInt(usize, vmb, 10);
        } else if (std.mem.eql(u8, arg, "--moe-offload-ram-mb")) {
            const rmb = arg_it.next() orelse return error.InvalidArgs;
            moe_offload_ram_mb = try std.fmt.parseInt(usize, rmb, 10);
        } else if (std.mem.eql(u8, arg, "--moe-offload-disk")) {
            moe_offload_disk_path = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--moe-lookahead")) {
            const mv = arg_it.next() orelse return error.InvalidArgs;
            moe_lookahead = try parseBoolToggle(mv);
        } else if (std.mem.eql(u8, arg, "--gpu-memory-utilization")) {
            const gmuv = arg_it.next() orelse return error.InvalidArgs;
            const parsed = try std.fmt.parseFloat(f64, gmuv);
            if (parsed < 0.10 or parsed > 0.98) return error.InvalidArgs;
            gpu_mem_util = parsed;
        } else if (std.mem.eql(u8, arg, "--kv-cache")) {
            const kvv = arg_it.next() orelse return error.InvalidArgs;
            if (std.mem.eql(u8, kvv, "fp16")) {
                kv_cache_mode_opt = .fp16;
            } else if (std.mem.eql(u8, kvv, "int8")) {
                kv_cache_mode_opt = .int8_per32;
            } else {
                return error.InvalidArgs;
            }
        } else if (std.mem.eql(u8, arg, "--qsa-ws-vram-slots")) {
            const wsv = arg_it.next() orelse return error.InvalidArgs;
            qsa_ws_vram_slots = std.fmt.parseInt(u32, wsv, 10) catch return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--dense-mode")) {
            const dv = arg_it.next() orelse return error.InvalidArgs;
            dense_mode = continuous_batch.parseDenseMode(dv) catch {
                try out.print("Error: unknown --dense-mode '{s}' (expected auto, fp16, or w8a16)\n", .{dv});
                return error.InvalidArgs;
            };
        } else if (std.mem.eql(u8, arg, "--moe-prefill-act")) {
            const mv = arg_it.next() orelse return error.InvalidArgs;
            moe_prefill_act = continuous_batch.parseMoePrefillAct(mv) catch {
                try out.print("Error: unknown --moe-prefill-act '{s}' (expected int8 or fp16)\n", .{mv});
                return error.InvalidArgs;
            };
        } else if (std.mem.eql(u8, arg, "--ple-storage")) {
            const pv = arg_it.next() orelse return error.InvalidArgs;
            ple_storage = qwen4_runner.parsePleStorageMode(pv) catch {
                try out.print("Error: unknown --ple-storage '{s}' (expected auto, ram, or disk)\n", .{pv});
                return error.InvalidArgs;
            };
        } else if (std.mem.eql(u8, arg, "--speculator")) {
            const sv = arg_it.next() orelse return error.InvalidArgs;
            speculator_mode = continuous_batch.parseSpeculatorMode(sv) catch {
                try out.print("Error: unknown --speculator '{s}' (expected auto, none, or dspark)\n", .{sv});
                return error.InvalidArgs;
            };
        } else if (std.mem.eql(u8, arg, "--spec-steps")) {
            const ssv = arg_it.next() orelse return error.InvalidArgs;
            const parsed = try std.fmt.parseInt(u32, ssv, 10);
            if (parsed == 0 or parsed > 7) return error.InvalidArgs;
            spec_steps = parsed;
        } else if (std.mem.eql(u8, arg, "--vcn")) {
            const vv = arg_it.next() orelse return error.InvalidArgs;
            vcn_mode = continuous_batch.parseVcnMode(vv) catch {
                try out.print("Error: unknown --vcn '{s}' (expected auto or off)\n", .{vv});
                return error.InvalidArgs;
            };
        } else if (std.mem.eql(u8, arg, "--megakernel")) {
            const mv = arg_it.next() orelse return error.InvalidArgs;
            enable_megakernel = try parseBoolToggle(mv);
        } else if (std.mem.eql(u8, arg, "--graphs")) {
            const gv = arg_it.next() orelse return error.InvalidArgs;
            enable_graphs = try parseBoolToggle(gv);
        } else if (std.mem.eql(u8, arg, "--max-active-seqs")) {
            const masv = arg_it.next() orelse return error.InvalidArgs;
            const parsed = try std.fmt.parseInt(usize, masv, 10);
            if (parsed == 0 or parsed > continuous_batch.MAX_ACTIVE_SEQS_LIMIT) return error.InvalidArgs;
            max_active_seqs = parsed;
        } else if (std.mem.eql(u8, arg, "--max-snapshots")) {
            const msnv = arg_it.next() orelse return error.InvalidArgs;
            const parsed = try std.fmt.parseInt(usize, msnv, 10);
            if (parsed > continuous_batch.MAX_SNAPSHOTS_LIMIT) return error.InvalidArgs;
            max_snapshots = parsed;
        } else if (std.mem.eql(u8, arg, "--vision-max-cells")) {
            const vmcv = arg_it.next() orelse return error.InvalidArgs;
            const parsed = try std.fmt.parseInt(usize, vmcv, 10);
            if (parsed < 16 or parsed > 16384) return error.InvalidArgs;
            vision_max_cells_opt = parsed;
        } else if (std.mem.eql(u8, arg, "--vision-max-images")) {
            const vmiv = arg_it.next() orelse return error.InvalidArgs;
            const parsed = try std.fmt.parseInt(usize, vmiv, 10);
            if (parsed == 0 or parsed > 256) return error.InvalidArgs;
            vision_max_images_opt = parsed;
        } else if (std.mem.eql(u8, arg, "--max-conns")) {
            const mcv = arg_it.next() orelse return error.InvalidArgs;
            const parsed = try std.fmt.parseInt(usize, mcv, 10);
            if (parsed == 0 or parsed > 1024) return error.InvalidArgs;
            max_conns = parsed;
        } else if (std.mem.eql(u8, arg, "--max-body-mb")) {
            const mbv = arg_it.next() orelse return error.InvalidArgs;
            const parsed = try std.fmt.parseInt(usize, mbv, 10);
            if (parsed == 0 or parsed > 512) return error.InvalidArgs;
            max_body_mb = parsed;
        } else if (std.mem.eql(u8, arg, "--max-header-kb")) {
            const mhv = arg_it.next() orelse return error.InvalidArgs;
            const parsed = try std.fmt.parseInt(usize, mhv, 10);
            if (parsed < 4 or parsed > 1024) return error.InvalidArgs;
            max_header_kb = parsed;
        } else if (std.mem.eql(u8, arg, "--tp")) {
            const tv = arg_it.next() orelse return error.InvalidArgs;
            tp_world = try std.fmt.parseInt(u32, tv, 10);
        } else if (std.mem.eql(u8, arg, "--gpus")) {
            gpus_csv = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--test-p2p")) {
            run_test_p2p = true;
        } else if (std.mem.eql(u8, arg, "--test-tp")) {
            run_test_tp = true;
        } else if (std.mem.eql(u8, arg, "--test-ebpf")) {
            run_test_ebpf = true;
        } else if (std.mem.eql(u8, arg, "--test-vpage")) {
            run_test_vpage = true;
        } else if (std.mem.eql(u8, arg, "--test-kv-offload")) {
            run_test_kv_offload = true;
        } else if (std.mem.eql(u8, arg, "--test-moe-offload")) {
            run_test_moe_offload = true;
        } else if (std.mem.eql(u8, arg, "--test-hi2v5")) {
            run_test_hi2v5 = true;
        } else if (std.mem.eql(u8, arg, "--test-qwen4")) {
            run_test_qwen4 = true;
        } else if (std.mem.eql(u8, arg, "--test-qwen4-e2e")) {
            run_test_qwen4_e2e = true;
        } else if (std.mem.eql(u8, arg, "--test-graphs")) {
            run_test_graphs = true;
        } else if (std.mem.eql(u8, arg, "--bench-16k1k")) {
            run_bench_16k1k = true;
        } else if (std.mem.eql(u8, arg, "--test-qwen4-megakernel")) {
            run_test_qwen4_megakernel = true;
        } else if (std.mem.eql(u8, arg, "--test-qwen4-tp")) {
            run_test_qwen4_tp = true;
        } else {
            try out.print("Unknown argument: {s} (use --help)\n", .{arg});
            return error.InvalidArgs;
        }
    }

    const run_smoke = explicit_smoke or (!run_test_layer0 and !run_test_decode and !run_contract and !run_concurrency and !run_bench_attn and !run_bench_decode_l3 and !run_test_prefill and test_spec == null and !run_vision and !run_bench_sched and !run_test_graphs and !run_bench_16k1k and !run_test_server and !run_serve and !run_test_real_inkling2 and !run_test_real_qwen4 and !run_test_p2p and !run_test_tp and !run_test_ebpf and !run_test_vpage and !run_test_kv_offload and !run_test_moe_offload and !run_test_hi2v5 and !run_test_qwen4 and !run_test_qwen4_e2e and !run_test_qwen4_megakernel and !run_test_qwen4_tp and !run_test_loader and pack_model_dir == null and test_hf_repo == null);

    if (test_hf_repo) |hf_repo| {
        try model_resolver.runHfSelfTest(allocator, io, em, hf_repo, revision_opt, hf_token_opt, cache_dir_opt, out);
        if (!run_smoke and !run_test_loader and !run_test_layer0 and !run_test_decode and !run_contract and !run_concurrency and !run_bench_attn and !run_bench_decode_l3 and !run_test_prefill and test_spec == null and !run_vision and !run_bench_sched and !run_test_graphs and !run_bench_16k1k and !run_test_server and !run_serve and !run_test_real_inkling2 and !run_test_real_qwen4 and !run_test_p2p and !run_test_tp and !run_test_ebpf and !run_test_vpage and !run_test_kv_offload and !run_test_moe_offload and !run_test_hi2v5 and !run_test_qwen4 and !run_test_qwen4_e2e and !run_test_qwen4_megakernel and !run_test_qwen4_tp and pack_model_dir == null) {
            return;
        }
    }

    if (pack_model_dir) |pmd| {
        const pout = pack_out_path orelse "/tmp/inkling2-mini-hi2v41.hix2pack";
        const hdr = try model_pack.packCheckpointAtomic(allocator, pmd, pout, out);
        try out.print("[PASS] pack_model ({s} -> {s}): entries={d} payload_bytes={d} flags=0x{x} layout=single-copy\n", .{
            pmd, pout, hdr.num_entries, hdr.payload_bytes, hdr.meta.flags,
        });
        if (prune_safetensors) {
            const st = try model_resolver.pruneSafetensorsInDir(allocator, io, pmd, pout);
            try out.print("[prune] removed {d} safetensors file(s), freed {d} MiB\n", .{ st.files_removed, st.bytes_freed / (1024 * 1024) });
        }
        try out.flush();
        if (!run_smoke and !run_test_loader and !run_test_layer0 and !run_test_decode and !run_contract and !run_concurrency and !run_bench_attn and !run_bench_decode_l3 and !run_test_prefill and test_spec == null and !run_vision and !run_bench_sched and !run_test_graphs and !run_bench_16k1k and !run_test_server and !run_serve and !run_test_real_inkling2 and !run_test_real_qwen4 and !run_test_p2p and !run_test_tp and !run_test_ebpf and !run_test_vpage and !run_test_kv_offload and !run_test_moe_offload and !run_test_hi2v5 and !run_test_qwen4 and !run_test_qwen4_e2e and !run_test_qwen4_megakernel and !run_test_qwen4_tp) {
            return;
        }
        if (pack_file_path == null) pack_file_path = pout;
    }

    if (run_test_loader) {
        try pack_inkling2_test.runLoaderSelfTest(allocator, model_dir_path, out);
        if (tokenizer_path) |tp| {
            try tokenizer.runTokenizerSelfTest(allocator, tp, out);
        }
        if (!run_smoke and !run_test_loader and !run_test_layer0 and !run_test_decode and !run_contract and !run_concurrency and !run_bench_attn and !run_bench_decode_l3 and !run_test_prefill and test_spec == null and !run_vision and !run_bench_sched and !run_test_graphs and !run_bench_16k1k and !run_test_server and !run_serve and !run_test_real_inkling2 and !run_test_real_qwen4 and !run_test_p2p and !run_test_tp and !run_test_ebpf and !run_test_vpage and !run_test_kv_offload and !run_test_moe_offload and !run_test_hi2v5 and !run_test_qwen4 and !run_test_qwen4_e2e and !run_test_qwen4_megakernel and !run_test_qwen4_tp) {
            return;
        }
    }

    const hsaco_dir: []const u8 = hsaco_dir_opt orelse blk: {
        if (std.Io.Dir.cwd().statFile(io, "zig-out/hsaco/doorbell_ping.hsaco", .{})) |_| {
            break :blk "zig-out/hsaco";
        } else |_| {}
        if (std.Io.Dir.cwd().statFile(io, "/opt/hix2/hsaco/doorbell_ping.hsaco", .{})) |_| {
            break :blk "/opt/hix2/hsaco";
        } else |_| {}
        break :blk "zig-out/hsaco";
    };

    var gpu_list = std.ArrayList(u32).empty;
    defer gpu_list.deinit(allocator);
    if (gpus_csv) |csv| {
        var it_g = std.mem.splitScalar(u8, csv, ',');
        while (it_g.next()) |tok| {
            const trimmed = std.mem.trim(u8, tok, " \t");
            if (trimmed.len == 0) continue;
            try gpu_list.append(allocator, try std.fmt.parseInt(u32, trimmed, 10));
        }
        if (gpu_list.items.len == 0) return error.InvalidArgs;
        if (tp_world == 1 and gpu_list.items.len > 1) {
            tp_world = @intCast(gpu_list.items.len);
        } else if (tp_world > 1 and gpu_list.items.len != tp_world) {
            try out.print("Error: --tp {d} does not match --gpus count {d}\n", .{ tp_world, gpu_list.items.len });
            return error.InvalidArgs;
        }
        gpu_idx = gpu_list.items[0];
    } else {
        if (run_test_qwen4_tp and tp_world == 1) tp_world = 2;
        if (tp_world == 0 or tp_world > 8) return error.InvalidArgs;
        for (0..tp_world) |r| {
            try gpu_list.append(allocator, gpu_idx + @as(u32, @intCast(r)));
        }
    }

    const device = switch (backend_kind) {
        .kfd_aql => (try kfd_aql.KfdAql.create(allocator)).halHandle(),
        .hip_thin => (try hip_thin.HipThin.create(allocator)).halHandle(),
    };
    defer device.deinit();

    const topo = try device.initDevices(gpu_list.items);
    if (topo.num_gpus == 1) {
        try out.print("[hix2-smoke] backend={s} gpu={d} gpu_id={d} drm=renderD{d} simd={d}\n", .{
            @tagName(backend_kind),
            gpu_idx,
            topo.gpus[0].gpu_id,
            topo.gpus[0].drm_render_minor,
            topo.gpus[0].simd_count,
        });
    } else {
        try out.print("[hix2-smoke] backend={s} tp={d} gpus=", .{ @tagName(backend_kind), topo.num_gpus });
        for (0..topo.num_gpus) |r| {
            try out.print("{d}(id={d},bus=0x{x}){s}", .{
                gpu_list.items[r],
                topo.gpus[r].gpu_id,
                (topo.gpus[r].location_id >> 8) & 0xFF,
                if (r + 1 < topo.num_gpus) "," else "\n",
            });
        }
    }

    if (backend_kind == .kfd_aql) {
        const zero_rocm = try cli_suites.checkNoRocmLoaded(io, allocator);
        try out.print("[hix2-smoke] zero_rocm_maps={}\n", .{zero_rocm});
        if (!zero_rocm) return error.RocmLeak;
    }

    const ev_before = cli_suites.readEvictedMs(io, allocator);

    const q = try device.createQueue(0, .high);
    defer device.destroyQueue(q);

    const mem_kind: hal.MemKind = if (backend_kind == .kfd_aql) .host_vram_bar else .device_cached;
    var sig = try device.allocSignal(0);
    defer device.freeSignal(0, sig);

    try device.submitBarrier(q, &.{}, &sig);
    try device.waitSignal(q, &sig, 5_000_000_000);

    var fwht_scale_k_opt: ?hal.KernelDesc = null;
    var gemv_k_opt: ?hal.KernelDesc = null;

    const need_p1b_or_later = run_test_layer0 or run_test_decode or run_test_prefill or run_contract or run_concurrency or run_bench_decode_l3 or (test_spec != null) or run_bench_sched or run_test_graphs or run_bench_16k1k or run_test_kv_offload or run_test_server or run_serve or run_test_real_inkling2 or run_test_real_qwen4;
    if (run_smoke or need_p1b_or_later) {
        const fwht_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "fwht128_dpp.hsaco");
        const fwht_k = try device.getKernel(fwht_mod, "hix2_fwht128_f16");
        const fwht_scale_k = try device.getKernel(fwht_mod, "hix2_fwht128_scale_f16");

        const gemv_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "hi2_gemv.hsaco");
        const gemv_k = try device.getKernel(gemv_mod, "hix2_hi2_gemv_f16");

        fwht_scale_k_opt = fwht_scale_k;
        gemv_k_opt = gemv_k;

        if (run_smoke) {
            const ping_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "doorbell_ping.hsaco");
            const ping_k = try device.getKernel(ping_mod, "hix2_doorbell_ping");

            // Test 1: Bare-metal AQL doorbell_ping + N-iter latency benchmark
            const ping_buf = try device.allocMem(0, 4096, mem_kind);
            defer device.freeMem(ping_buf);

            for (0..10) |w| {
                const val: u64 = 0xCAFE_0000 + w;
                const args = abi.Hix2PingArgs{ .out_va = ping_buf.va, .val = val };
                try device.submitKernel(q, ping_k, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&args), &sig);
                try device.waitSignal(q, &sig, 5_000_000_000);
                var got: u64 = 0;
                try device.copyD2H(std.mem.asBytes(&got), ping_buf, 0);
                if (got != val + 1) {
                    try out.print("FAIL doorbell_ping: expected {x}, got {x}\n", .{ val + 1, got });
                    return error.VerificationFailed;
                }
            }

            const lat_ns = try allocator.alloc(i64, iters);
            defer allocator.free(lat_ns);
            for (0..iters) |it| {
                const args = abi.Hix2PingArgs{ .out_va = ping_buf.va, .val = it };
                const t0 = nowNs();
                try device.submitKernel(q, ping_k, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&args), &sig);
                try device.waitSignal(q, &sig, 5_000_000_000);
                const t1 = nowNs();
                lat_ns[it] = @intCast(t1 - t0);
            }
            var got_last: u64 = 0;
            try device.copyD2H(std.mem.asBytes(&got_last), ping_buf, 0);
            if (got_last != iters) return error.VerificationFailed;

            std.mem.sort(i64, lat_ns, {}, std.sort.asc(i64));
            const p50_us = @as(f64, @floatFromInt(lat_ns[iters / 2])) / 1000.0;
            const p99_us = @as(f64, @floatFromInt(lat_ns[(iters * 99) / 100])) / 1000.0;
            const min_us = @as(f64, @floatFromInt(lat_ns[0])) / 1000.0;
            try out.print("[PASS] doorbell_ping ({d} iters): min={d:.2} us  p50={d:.2} us  p99={d:.2} us\n", .{
                iters, min_us, p50_us, p99_us,
            });

            // Test 2: HI2 v4.1 1D FWHT-128 parity (num_tiles=64, col_off=384)
            const num_tiles: u32 = 64;
            const n_elems: usize = @as(usize, num_tiles) * 128;
            const col_off: u32 = 384;
            const buf_bytes = n_elems * @sizeOf(u16);

            const x_host = try allocator.alloc(u16, n_elems);
            defer allocator.free(x_host);
            const y_gpu = try allocator.alloc(u16, n_elems);
            defer allocator.free(y_gpu);
            const y_ref = try allocator.alloc(u16, n_elems);
            defer allocator.free(y_ref);

            for (0..n_elems) |i| {
                const f: f64 = @sin(@as(f64, @floatFromInt(i)) * 0.137) * 1.75 + @cos(@as(f64, @floatFromInt(i)) * 0.031) * 0.5;
                x_host[i] = @bitCast(@as(f16, @floatCast(f)));
            }

            const x_dev = try cli_suites.uploadSlice(device, mem_kind, std.mem.sliceAsBytes(x_host));
            defer device.freeMem(x_dev);
            const y_dev = try device.allocMem(0, buf_bytes, mem_kind);
            defer device.freeMem(y_dev);

            const fargs = abi.Hix2Fwht128Args{
                .x_va = x_dev.va,
                .y_va = y_dev.va,
                .num_tiles = num_tiles,
                .col_off = col_off,
                .seed = abi.HIX2_SEED_COL,
                .pad = 0,
            };
            const grid_x = (num_tiles + 1) / 2;
            try device.submitKernel(q, fwht_k, .{ grid_x, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&fargs), &sig);
            try device.waitSignal(q, &sig, 5_000_000_000);
            try device.copyD2H(std.mem.sliceAsBytes(y_gpu), y_dev, 0);

            cli_suites.fwht128CpuF64(x_host, y_ref, num_tiles, col_off, abi.HIX2_SEED_COL);

            var max_err: f64 = 0.0;
            var diff_bits: usize = 0;
            for (0..n_elems) |i| {
                const gv: f64 = @floatCast(@as(f16, @bitCast(y_gpu[i])));
                const rv: f64 = @floatCast(@as(f16, @bitCast(y_ref[i])));
                const err = @abs(gv - rv);
                if (err > max_err) max_err = err;
                if (y_gpu[i] != y_ref[i]) diff_bits += 1;
            }
            try out.print("[PASS] fwht128_dpp ({d} elems, col_off={d}): max_abs_err_vs_f64={e:.3} (fp16_ulp_diff_elems={d}/{d})\n", .{
                n_elems, col_off, max_err, diff_bits, n_elems,
            });
            if (max_err > 2.0e-3) return error.VerificationFailed;

            // Tests 3 & 4: Phase 1A HI2 v4.1 Mixed-Width GEMV + TP-Sharded down_proj
            var hi2_dump_acc = std.ArrayList(u8).empty;
            defer hi2_dump_acc.deinit(allocator);

            try cli_suites.runHi2GemvCase(allocator, device, q, &sig, fwht_scale_k, gemv_k, mem_kind, out, "gate_up_m1", 2304, 1, 2304, 1, 0, iters, &hi2_dump_acc);
            try cli_suites.runHi2GemvCase(allocator, device, q, &sig, fwht_scale_k, gemv_k, mem_kind, out, "gate_up_m8", 2304, 8, 2304, 1, 0, @min(iters, 50), &hi2_dump_acc);
            try cli_suites.runHi2GemvCase(allocator, device, q, &sig, fwht_scale_k, gemv_k, mem_kind, out, "down_tp2_r1", 2304, 1, 1152, 2, 1, 0, &hi2_dump_acc);
            try cli_suites.runHi2GemvCase(allocator, device, q, &sig, fwht_scale_k, gemv_k, mem_kind, out, "down_tp4_r3", 2304, 1, 1152, 4, 3, 0, &hi2_dump_acc);
        }
    }

    // -----------------------------------------------------------------------
    // Tests 5 & 6: Phase 1B & Phase 2 Inkling-2-Mini 48-Visit Decode Megakernel
    // -----------------------------------------------------------------------
    if (need_p1b_or_later) {
        const common_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "common_ops.hsaco");
        const glue_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "inkling2_glue.hsaco");
        const attn_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "inkling2_attn.hsaco");
        const moe_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "inkling2_moe_ops.hsaco");

        const p1b_k = layer0.Phase1BKernels{
            .fwht_scale = fwht_scale_k_opt.?,
            .hi2_gemv = gemv_k_opt.?,
            .rms_norm = try device.getKernel(common_mod, "hix2_rms_norm_f32_to_f16"),
            .attn_res = try device.getKernel(glue_mod, "hix2_attn_res_f32"),
            .msg_gate_down = try device.getKernel(glue_mod, "hix2_msg_gate_down_f32"),
            .msg_gate_mix = try device.getKernel(glue_mod, "hix2_msg_gate_mix_f32"),
            .sconv = try device.getKernel(glue_mod, "hix2_sconv_f32"),
            .dense_gemv = try device.getKernel(common_mod, "hix2_dense_gemv_f16"),
            .kv_prep = try device.getKernel(attn_mod, "hix2_kv_prep_f16"),
            .rel_attn = try device.getKernel(attn_mod, "hix2_rel_attn_decode_f16"),
            .router = try device.getKernel(moe_mod, "hix2_moe_router_topk8_f32"),
            .swiglu = try device.getKernel(moe_mod, "hix2_softcapped_swiglu_f16"),
            .moe_accum = try device.getKernel(common_mod, "hix2_moe_weighted_accum_f32"),
        };

        if (run_test_layer0) {
            var layer0_dump_acc = std.ArrayList(u8).empty;
            defer layer0_dump_acc.deinit(allocator);
            try layer0.runPhase1BSuite(allocator, io, device, q, &sig, p1b_k, mem_kind, out, &layer0_dump_acc, ref_path);
        }

        if (run_test_decode or run_contract) {
            const pa_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "inkling2_paged_attn.hsaco");
            const mega_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "inkling2_megakernel.hsaco");

            const p2_k = decode.Phase2Kernels{
                .kv_prep_paged = try device.getKernel(pa_mod, "hix2_kv_prep_paged_f16"),
                .rel_attn_split = try device.getKernel(pa_mod, "hix2_rel_attn_split_paged"),
                .rel_attn_reduce = try device.getKernel(pa_mod, "hix2_rel_attn_split_reduce"),
                .decode_megakernel = try device.getKernel(mega_mod, "hix2_decode_megakernel"),
                .fwht_scale = p1b_k.fwht_scale,
                .hi2_gemv = p1b_k.hi2_gemv,
                .rms_norm = p1b_k.rms_norm,
                .attn_res = p1b_k.attn_res,
                .msg_gate_down = p1b_k.msg_gate_down,
                .msg_gate_mix = p1b_k.msg_gate_mix,
                .sconv = p1b_k.sconv,
                .dense_gemv = p1b_k.dense_gemv,
                .router = p1b_k.router,
                .swiglu = p1b_k.swiglu,
                .moe_accum = p1b_k.moe_accum,
            };

            if (run_test_decode) {
                var phase2_dump_acc = std.ArrayList(u8).empty;
                defer phase2_dump_acc.deinit(allocator);
                try decode_test.runPhase2Suite(allocator, io, device, q, &sig, p2_k, mem_kind, out, &phase2_dump_acc, ref_path);
            }

            if (run_contract) {
                try decode_test.runContractSuite(allocator, io, device, q, &sig, p2_k, mem_kind, out);
            }
        }

        if (run_test_prefill or test_spec != null or run_bench_sched or run_test_graphs or run_bench_16k1k or run_test_kv_offload or run_test_server or run_serve or run_test_real_inkling2 or run_test_real_qwen4) {
            var p3_k = try prefill.loadPhase3KernelsForDev(allocator, io, device, hsaco_dir, 0, false);

            if (run_test_prefill) {
                var phase3_dump_acc = std.ArrayList(u8).empty;
                defer phase3_dump_acc.deinit(allocator);
                try prefill_test.runPhase3Suite(
                    allocator,
                    io,
                    device,
                    q,
                    &sig,
                    p3_k,
                    mem_kind,
                    out,
                    &phase3_dump_acc,
                    ref_path,
                    prefill_len,
                    prefill_chunk_opt orelse 512,
                );
            }

            if (test_spec) |kind| {
                switch (kind) {
                    .dspark => {
                        const dk = try cli_suites.loadDsparkKernels(io, allocator, device, hsaco_dir);
                        try dspark_test.runDsparkSuite(allocator, io, device, q, &sig, dk, p3_k, mem_kind, draft_vocab_path, out);
                    },
                }
            }

            if (run_bench_sched or run_test_graphs or run_bench_16k1k or run_test_kv_offload or run_test_server or run_serve or run_test_real_inkling2 or run_test_real_qwen4) {
                const bk_s = try batched_decode.loadBatchedDecodeKernelsForDev(allocator, io, device, hsaco_dir, 0, p3_k);

                const vit_s_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "inkling2_vit.hsaco");
                const vk_s = vision.VisionKernels{
                    .gather_patches = try device.getKernel(vit_s_mod, "hix2_vit_gather_patches"),
                    .gemm = try device.getKernel(vit_s_mod, "hix2_vit_gemm"),
                    .embed = try device.getKernel(vit_s_mod, "hix2_vit_embed"),
                    .layernorm = try device.getKernel(vit_s_mod, "hix2_vit_layernorm"),
                    .rope_tables = try device.getKernel(vit_s_mod, "hix2_vit_rope_tables"),
                    .rope_qk = try device.getKernel(vit_s_mod, "hix2_vit_rope_qk"),
                    .pool = try device.getKernel(vit_s_mod, "hix2_vit_pool"),
                    .attention = try device.getKernel(vit_s_mod, "hix2_vit_attention"),
                    .inject_embeds = try device.getKernel(vit_s_mod, "hix2_vit_inject_embeds"),
                    .rgb_to_cells = try device.getKernel(vit_s_mod, "hix2_vit_rgb_to_cells"),
                    .nv12_to_cells = try device.getKernel(vit_s_mod, "hix2_vit_nv12_to_cells"),
                };
                p3_k.vis_inject = vk_s.inject_embeds;

                const dk_s = try cli_suites.loadDsparkKernels(io, allocator, device, hsaco_dir);

                if (run_test_kv_offload) {
                    try kv_offload_test.runTestKvOffload(allocator, io, device, q, &sig, hsaco_dir, p3_k, bk_s, mem_kind, out);
                }

                if (run_bench_sched) {
                    if (tp_world > 1) {
                        try continuous_batch_bench.runSchedulerBenchSuiteTp(allocator, io, device, q, hsaco_dir, topo, gpu_list.items, p3_k, bk_s, vk_s, mem_kind, out);
                    } else {
                        try continuous_batch_bench.runSchedulerBenchSuite(allocator, device, q, p3_k, bk_s, vk_s, mem_kind, out);
                    }
                }
                if (run_test_graphs) {
                    try cli_graphs_bench.runGraphsTestSuite(allocator, io, device, q, &sig, hsaco_dir, topo, mem_kind, gpu_list.items, p3_k, bk_s, vk_s, out);
                }
                if (run_bench_16k1k) {
                    try cli_graphs_bench.runBench16k1kSuite(allocator, io, device, q, &sig, hsaco_dir, mem_kind, p3_k, bk_s, vk_s, out);
                }
                var resolved_model_opt: ?model_resolver.ResolvedModel = null;
                defer if (resolved_model_opt) |*rm| rm.deinit();
                var served_model_name: []const u8 = served_model_name_opt orelse "inkling-2-mini";
                var active_model_cfg: model_config.ModelConfig = .{};

                if (model_spec != null or pack_file_path != null or model_dir_path != null) {
                    if (run_test_real_inkling2 or run_test_real_qwen4 or run_test_server or run_serve) {
                        resolved_model_opt = try model_resolver.resolveAndPrepareModel(
                            allocator,
                            io,
                            em,
                            .{
                                .model_spec = model_spec,
                                .pack_file_override = pack_file_path,
                                .model_dir_override = model_dir_path,
                                .tokenizer_override = tokenizer_path,
                                .served_model_name_override = served_model_name_opt,
                                .revision = revision_opt,
                                .cache_dir = cache_dir_opt,
                                .hf_token = hf_token_opt,
                                .offline = offline_mode,
                                .prune_safetensors = prune_safetensors,
                            },
                            out,
                        );
                        const rm = &resolved_model_opt.?;
                        pack_file_path = rm.pack_path;
                        if (tokenizer_path == null) tokenizer_path = rm.tokenizer_path;
                        served_model_name = rm.served_model_name;
                        active_model_cfg = rm.config;
                    }
                }
                if (max_seq_len_opt) |ms| {
                    if (ms > active_model_cfg.max_position_embeddings) return error.InvalidArgs;
                }
                const default_eos_id: ?u32 = active_model_cfg.eos_token_id;
                if (run_test_real_inkling2) {
                    const pfp = pack_file_path orelse {
                        try out.print("Error: --test-real-inkling2 requires --pack-file <path>\n", .{});
                        return error.InvalidArgs;
                    };
                    try cli_suites.runRealInkling2Suite(allocator, io, device, q, &sig, mem_kind, pfp, ref_path, draft_vocab_path, tokenizer_path, p3_k, bk_s, vk_s, dk_s, out);
                }
                if (run_test_real_qwen4) {
                    const pfp = pack_file_path orelse {
                        try out.print("Error: --test-real-qwen4 requires --model <dir> or --pack-file <path>\n", .{});
                        return error.InvalidArgs;
                    };
                    if (active_model_cfg.arch != .qwen4_moe) {
                        try out.print("Error: --test-real-qwen4 requires a qwen4_moe pack/checkpoint\n", .{});
                        return error.InvalidArgs;
                    }
                    if (tp_world != 1 and tp_world != 2 and tp_world != 4) {
                        try out.print("Error: qwen4_moe supports --tp 1, 2, or 4 (got {d})\n", .{tp_world});
                        return error.InvalidArgs;
                    }
                    const q4_max_seq: u32 = @intCast(max_seq_len_opt orelse @min(@as(usize, 8192), active_model_cfg.max_position_embeddings));
                    const q4_chunk: u32 = @intCast(prefill_chunk_opt orelse 256);
                    const q4_kv_mode = kv_cache_mode_opt orelse .fp16;
                    const q4_est_t = try qwen4_runner.estimateServingVramFromPackTp(allocator, pfp, q4_max_seq, q4_chunk, 0, q4_kv_mode, tp_world);
                    for (0..tp_world) |r| {
                        _ = cli_serve.waitForVramDrain(
                            io,
                            allocator,
                            topo.gpus[r].drm_render_minor,
                            topo.gpus[r].vram_bytes,
                            q4_est_t.weights_bytes + q4_est_t.scratch_bytes + q4_est_t.per_slot_bytes,
                            512 * 1024 * 1024,
                        );
                    }
                    try qwen4_e2e_test.runRealQwen4SuiteTp(allocator, io, device, q, &sig, hsaco_dir, mem_kind, pfp, tokenizer_path, q4_max_seq, q4_chunk, ple_storage, q4_kv_mode, tp_world, topo, gpu_list.items, out);
                }
                if ((run_test_server or run_serve) and active_model_cfg.arch == .qwen4_moe) {
                    try cli_serve.runQwen4ServeOrLoopback(.{
                        .allocator = allocator,
                        .io = io,
                        .device = device,
                        .q = q,
                        .sig = &sig,
                        .hsaco_dir = hsaco_dir,
                        .topo = topo,
                        .mem_kind = mem_kind,
                        .pack_file_path = pack_file_path,
                        .tokenizer_path = tokenizer_path,
                        .served_model_name = served_model_name,
                        .active_model_cfg = active_model_cfg,
                        .default_eos_id = default_eos_id,
                        .tp_world = tp_world,
                        .gpu_ids = gpu_list.items,
                        .gpu_mem_util = gpu_mem_util,
                        .max_seq_len_opt = max_seq_len_opt,
                        .prefill_chunk_opt = prefill_chunk_opt,
                        .max_active_seqs = max_active_seqs,
                        .ple_storage = ple_storage,
                        .kv_cache_mode = kv_cache_mode_opt orelse .fp16,
                        .kv_blocks_opt = kv_blocks_opt,
                        .kv_offload_ram_mb = kv_offload_ram_mb,
                        .kv_offload_disk_path = kv_offload_disk_path,
                        .qsa_ws_vram_slots = qsa_ws_vram_slots,
                        .moe_offload_vram_mb = moe_offload_vram_mb,
                        .moe_offload_ram_mb = moe_offload_ram_mb,
                        .moe_offload_disk_path = moe_offload_disk_path,
                        .moe_lookahead = moe_lookahead,
                        .enable_graphs = enable_graphs,
                        .enable_megakernel = enable_megakernel,
                        .max_conns = max_conns,
                        .max_header_kb = max_header_kb,
                        .max_body_mb = max_body_mb,
                        .serve_host = serve_host,
                        .serve_port = serve_port,
                        .run_test_server = run_test_server,
                        .run_serve = run_serve,
                    }, out);
                } else if (run_test_server or run_serve) {
                    try cli_serve.runInkling2ServeOrLoopback(.{
                        .allocator = allocator,
                        .io = io,
                        .device = device,
                        .q = q,
                        .hsaco_dir = hsaco_dir,
                        .topo = topo,
                        .mem_kind = mem_kind,
                        .pack_file_path = pack_file_path,
                        .draft_vocab_path = draft_vocab_path,
                        .tokenizer_path = tokenizer_path,
                        .served_model_name = served_model_name,
                        .active_model_cfg = active_model_cfg,
                        .default_eos_id = default_eos_id,
                        .tp_world = tp_world,
                        .gpu_ids = gpu_list.items,
                        .gpu_mem_util = gpu_mem_util,
                        .kv_cache_mode = kv_cache_mode_opt orelse .int8_per32,
                        .dense_mode = dense_mode,
                        .moe_prefill_act = moe_prefill_act,
                        .speculator_mode = speculator_mode,
                        .spec_steps = spec_steps,
                        .vcn_mode = vcn_mode,
                        .enable_megakernel = enable_megakernel,
                        .enable_graphs = enable_graphs,
                        .max_active_seqs = max_active_seqs,
                        .max_snapshots = max_snapshots,
                        .prefill_chunk_opt = prefill_chunk_opt,
                        .vision_max_cells_opt = vision_max_cells_opt,
                        .vision_max_images_opt = vision_max_images_opt,
                        .max_seq_len_opt = max_seq_len_opt,
                        .kv_blocks_opt = kv_blocks_opt,
                        .kv_offload_ram_mb = kv_offload_ram_mb,
                        .kv_offload_disk_path = kv_offload_disk_path,
                        .moe_offload_vram_mb = moe_offload_vram_mb,
                        .moe_offload_ram_mb = moe_offload_ram_mb,
                        .moe_offload_disk_path = moe_offload_disk_path,
                        .moe_lookahead = moe_lookahead,
                        .backend_kind = backend_kind,
                        .p3_k = p3_k,
                        .bk_s = bk_s,
                        .vk_s = vk_s,
                        .dk_s = dk_s,
                        .max_conns = max_conns,
                        .max_header_kb = max_header_kb,
                        .max_body_mb = max_body_mb,
                        .serve_host = serve_host,
                        .serve_port = serve_port,
                        .run_test_server = run_test_server,
                        .run_serve = run_serve,
                    }, out);
                }
            }
        }

        if (run_concurrency or run_bench_decode_l3) {
            const common_c_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "common_ops.hsaco");
            const bat_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "inkling2_batched_decode.hsaco");
            const pglue_c_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "inkling2_prefill_glue.hsaco");
            const pa8_c_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "hi2_prefill_a8.hsaco");
            const mega_c_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "inkling2_megakernel.hsaco");

            const bk = batched_decode.BatchedDecodeKernels{
                .dense_multi = try device.getKernel(common_c_mod, "hix2_batched_dense_multi"),
                .kv_prep_paged = try device.getKernel(bat_mod, "hix2_batched_kv_prep_paged"),
                .rel_attn_split = try device.getKernel(bat_mod, "hix2_batched_rel_attn_split"),
                .rel_attn_reduce = try device.getKernel(bat_mod, "hix2_batched_rel_attn_reduce"),
                .decode_l3_mq4_fp16 = try device.getKernel(bat_mod, "hix2_decode_l3_mq4_fp16"),
                .decode_l3_mq4_i8 = try device.getKernel(bat_mod, "hix2_decode_l3_mq4_i8"),
                .decode_l3_mq8_fp16 = try device.getKernel(bat_mod, "hix2_decode_l3_mq8_fp16"),
                .decode_l3_mq8_i8 = try device.getKernel(bat_mod, "hix2_decode_l3_mq8_i8"),
                .sconv_res = try device.getKernel(bat_mod, "hix2_batched_sconv_res"),
                .moe_group = try device.getKernel(bat_mod, "hix2_batched_moe_group"),
                .moe_fwht_scale = try device.getKernel(bat_mod, "hix2_batched_moe_fwht_scale"),
                .hi2_moe = try device.getKernel(bat_mod, "hix2_batched_hi2_moe"),
                .moe_accum_sconv_res = try device.getKernel(bat_mod, "hix2_batched_moe_accum_sconv_res"),
                .softcap_argmax = try device.getKernel(common_c_mod, "hix2_batched_softcap_argmax"),
                .embed_norm = try device.getKernel(pglue_c_mod, "hix2_embed_norm_prefill"),
                .attn_res = try device.getKernel(pglue_c_mod, "hix2_attn_res_prefill"),
                .msg_gate_prep = try device.getKernel(pglue_c_mod, "hix2_msg_gate_prep_prefill"),
                .msg_gate_mix_norm = try device.getKernel(pglue_c_mod, "hix2_msg_gate_mix_norm_prefill"),
                .final_norm_tap = try device.getKernel(pglue_c_mod, "hix2_final_norm_tap_prefill"),
                .copy_f32 = try device.getKernel(common_c_mod, "hix2_copy_f32"),
                .moe_router_topk8_prefill = try device.getKernel(pa8_c_mod, "hix2_moe_router_topk8_prefill"),
                .decode_megakernel = try device.getKernel(mega_c_mod, "hix2_decode_megakernel"),
            };
            if (run_concurrency) {
                try batched_decode_test.runConcurrencySuite(allocator, io, device, q, &sig, bk, mem_kind, out);
            }
            if (run_bench_decode_l3) {
                try batched_decode_test.benchDecodeL3MultiQuerySuite(allocator, device, q, &sig, bk, mem_kind, out);
            }
        }
    }

    if (run_bench_attn) {
        const pattn_b_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "inkling2_prefill_attn.hsaco");
        const abk = prefill_test.AttnBenchKernels{
            .attn_tiled_fp16 = try device.getKernel(pattn_b_mod, "hix2_prefill_attn_tiled_fp16"),
            .attn_tiled_i8 = try device.getKernel(pattn_b_mod, "hix2_prefill_attn_tiled_i8"),
            .attn_l3_split_fp16 = try device.getKernel(pattn_b_mod, "hix2_prefill_attn_l3_split_fp16"),
            .attn_l3_split_i8 = try device.getKernel(pattn_b_mod, "hix2_prefill_attn_l3_split_i8"),
            .attn_l3_combine = try device.getKernel(pattn_b_mod, "hix2_prefill_attn_l3_combine"),
        };
        try prefill_test.benchFlashAttnL3Suite(allocator, device, q, &sig, abk, mem_kind, out);
    }

    if (run_vision) {
        const vit_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "inkling2_vit.hsaco");
        const vk = vision.VisionKernels{
            .gather_patches = try device.getKernel(vit_mod, "hix2_vit_gather_patches"),
            .gemm = try device.getKernel(vit_mod, "hix2_vit_gemm"),
            .embed = try device.getKernel(vit_mod, "hix2_vit_embed"),
            .layernorm = try device.getKernel(vit_mod, "hix2_vit_layernorm"),
            .rope_tables = try device.getKernel(vit_mod, "hix2_vit_rope_tables"),
            .rope_qk = try device.getKernel(vit_mod, "hix2_vit_rope_qk"),
            .pool = try device.getKernel(vit_mod, "hix2_vit_pool"),
            .attention = try device.getKernel(vit_mod, "hix2_vit_attention"),
            .inject_embeds = try device.getKernel(vit_mod, "hix2_vit_inject_embeds"),
            .rgb_to_cells = try device.getKernel(vit_mod, "hix2_vit_rgb_to_cells"),
            .nv12_to_cells = try device.getKernel(vit_mod, "hix2_vit_nv12_to_cells"),
        };
        try vision_test.runVisionSuite(allocator, device, q, topo, vk, mem_kind, out);
    }

    if (run_test_p2p) {
        try p2p_tp.runP2pSelfTest(allocator, io, device, hsaco_dir, topo, mem_kind, gpu_list.items, out);
    }
    if (run_test_tp) {
        try cli_suites.runTpSuite(allocator, io, device, hsaco_dir, topo, mem_kind, gpu_list.items, pack_file_path, out);
    }
    if (run_test_hi2v5) {
        try hi2_v5_test.runTestHi2V5(allocator, io, device, q, &sig, hsaco_dir, mem_kind, out);
    }
    if (run_test_vpage) {
        try vpage_test.runTestVPage(allocator, io, device, q, &sig, hsaco_dir, mem_kind, out);
    }
    if (run_test_moe_offload) {
        try moe_offload_test.runTestMoeOffload(allocator, io, device, q, &sig, hsaco_dir, mem_kind, out);
    }
    if (run_test_qwen4) {
        try qwen4_test.runTestQwen4(allocator, io, device, q, &sig, hsaco_dir, mem_kind, out);
    }
    if (run_test_qwen4_e2e) {
        try qwen4_e2e_test.runTestQwen4E2E(allocator, io, device, q, &sig, hsaco_dir, mem_kind, out);
    }
    if (run_test_qwen4_megakernel) {
        try qwen4_e2e_test.runTestQwen4Megakernel(allocator, io, device, q, &sig, hsaco_dir, mem_kind, out);
    }
    if (run_test_qwen4_tp) {
        try qwen4_tp_test.runTestQwen4Tp(allocator, io, device, q, &sig, hsaco_dir, topo, mem_kind, gpu_list.items, out);
    }

    if (run_test_ebpf) {
        const bpf_path: []const u8 = if (std.Io.Dir.cwd().statFile(io, "zig-out/ebpf/kfd_watch.bpf.o", .{})) |_|
            "zig-out/ebpf/kfd_watch.bpf.o"
        else |_| if (std.Io.Dir.cwd().statFile(io, "/opt/hix2/ebpf/kfd_watch.bpf.o", .{})) |_|
            "/opt/hix2/ebpf/kfd_watch.bpf.o"
        else |_|
            "zig-out/ebpf/kfd_watch.bpf.o";
        try ebpf_monitor.runEbpfWatchdogTest(allocator, io, bpf_path, out);
    }

    const ev_after = cli_suites.readEvictedMs(io, allocator);
    const ev_delta = ev_after -| ev_before;
    if (backend_kind == .kfd_aql) {
        try out.print("[{s}] kfd_evicted_ms_delta={d} ms\n", .{ if (ev_delta == 0) "PASS" else "FAIL", ev_delta });
        if (ev_delta != 0) return error.KfdEvictionDetected;
    } else {
        try out.print("[INFO] hip_runtime kfd_evicted_ms_delta={d} ms (ROCm CLR/HSA internal)\n", .{ev_delta});
    }

    _ = elf_hsaco;
}

test {
    _ = hal;
    _ = hal.aql_graph;
    _ = hip_thin;
    _ = arena;
    _ = hazards;
    _ = vpage;
    _ = vpage_test;
    _ = kv_offload;
    _ = kv_offload_test;
    _ = @import("mem/qsa_working_set.zig");
    _ = expert_pager;
    _ = inkling2_expert_pager;
    _ = moe_offload_test;
    _ = kv_conv_pager;
    _ = radix_tree;
    _ = safetensors;
    _ = hi2;
    _ = hix2pack;
    _ = @import("loader/safetensors_dir.zig");
    _ = @import("loader/hi2_blob.zig");
    _ = hf_hub;
    _ = model_config;
    _ = model_resolver;
    _ = tokenizer;
    _ = layer0;
    _ = decode;
    _ = decode_test;
    _ = prefill;
    _ = prefill_test;
    _ = dspark;
    _ = dspark_test;
    _ = batched_decode;
    _ = batched_decode_test;
    _ = vcn;
    _ = multimodal_decode;
    _ = openai_anthropic;
    _ = io_uring_http;
    _ = continuous_batch;
    _ = continuous_batch_bench;
    _ = p2p_tp;
    _ = ebpf_monitor;
    _ = vision;
    _ = vision_test;
    _ = qwen4_runner;
    _ = qwen4_test;
    _ = qwen4_e2e_test;
    _ = @import("model/qwen4/megakernel.zig");
    _ = qwen4_tp_test;
    _ = model_pack;
    _ = pack_inkling2;
    _ = pack_inkling2_test;
    _ = @import("model/qwen4/pack.zig");
    _ = @import("model/qwen4/pack_test.zig");
    _ = @import("model/qwen4/ngram.zig");
    _ = cli_suites;
    _ = cli_serve;
}
