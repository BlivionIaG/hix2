const std = @import("std");
const hal = @import("../hal/hal.zig");
const cpu_isa = @import("../cpu/isa.zig");
const cfg = @import("../model/inkling2/config.zig").Inkling2Config;
const kv_conv_pager = @import("../model/inkling2/kv_conv_pager.zig");
const continuous_batch = @import("../model/inkling2/engine.zig");
const qwen4_runner = @import("../model/qwen4/runner.zig");
const io_uring_http = @import("../server/io_uring_http.zig");

pub const CliConfig = struct {
    show_help: bool = false,
    backend_kind: hal.BackendKind = .kfd_aql,
    cpu_isa_opt: ?cpu_isa.CpuIsa = null,
    cpu_threads: usize = 0,
    gpu_arch_opt: ?[]const u8 = null,
    gpu_idx: u32 = 0,
    hsaco_dir_opt: ?[]const u8 = null,
    iters: u32 = 200,
    explicit_smoke: bool = false,
    ref_path: ?[]const u8 = null,
    run_test_layer0: bool = false,
    run_test_decode: bool = false,
    run_contract: bool = false,
    run_concurrency: bool = false,
    run_bench_attn: bool = false,
    run_bench_decode_l3: bool = false,
    run_test_prefill: bool = false,
    test_spec: ?continuous_batch.SpeculatorKind = null,
    run_vision: bool = false,
    draft_vocab_path: ?[]const u8 = null,
    prefill_len: usize = 16384,
    prefill_chunk_opt: ?usize = null,
    run_test_loader: bool = false,
    model_dir_path: ?[]const u8 = null,
    tokenizer_path: ?[]const u8 = null,
    run_bench_sched: bool = false,
    run_test_server: bool = false,
    run_serve: bool = false,
    run_test_real_inkling2: bool = false,
    run_test_real_qwen4: bool = false,
    pack_model_dir: ?[]const u8 = null,
    pack_out_path: ?[]const u8 = null,
    pack_file_path: ?[]const u8 = null,
    model_spec: ?[]const u8 = null,
    revision_opt: ?[]const u8 = null,
    cache_dir_opt: ?[]const u8 = null,
    hf_token_opt: ?[]const u8 = null,
    offline_mode: bool = false,
    prune_safetensors: bool = false,
    served_model_name_opt: ?[]const u8 = null,
    test_hf_repo: ?[]const u8 = null,
    serve_host: []const u8 = "0.0.0.0",
    serve_port: u16 = 8000,
    max_seq_len_opt: ?usize = null,
    kv_blocks_opt: ?usize = null,
    kv_offload_ram_mb: usize = 0,
    kv_offload_disk_path: ?[]const u8 = null,
    qsa_ws_vram_slots: u32 = 0,
    moe_offload_vram_mb: usize = 0,
    moe_offload_ram_mb: usize = 0,
    moe_offload_disk_path: ?[]const u8 = null,
    moe_lookahead: bool = true,
    gpu_mem_util: f64 = 0.90,
    kv_cache_mode_opt: ?kv_conv_pager.KvCacheMode = null,
    dense_mode: continuous_batch.DenseMode = .auto,
    moe_prefill_act: continuous_batch.MoePrefillAct = .int8,
    ple_storage: qwen4_runner.PleStorageMode = .auto,
    speculator_mode: continuous_batch.SpeculatorMode = .auto,
    spec_steps: u32 = 3,
    vcn_mode: continuous_batch.VcnMode = .auto,
    enable_megakernel: bool = true,
    enable_graphs: bool = true,
    max_active_seqs: usize = continuous_batch.DEFAULT_MAX_ACTIVE_SEQS,
    max_snapshots: usize = continuous_batch.DEFAULT_MAX_SNAPSHOTS,
    vision_max_cells_opt: ?usize = null,
    vision_max_images_opt: ?usize = null,
    max_conns: usize = io_uring_http.MAX_CONNS,
    max_body_mb: usize = io_uring_http.MAX_BODY_BYTES / (1024 * 1024),
    max_header_kb: usize = io_uring_http.MAX_HEADER_BYTES / 1024,
    tp_world: u32 = 1,
    gpus_csv: ?[]const u8 = null,
    run_test_p2p: bool = false,
    run_test_tp: bool = false,
    run_test_ebpf: bool = false,
    run_test_vpage: bool = false,
    run_test_kv_offload: bool = false,
    run_test_moe_offload: bool = false,
    run_test_hi2v5: bool = false,
    run_test_qwen4: bool = false,
    run_test_qwen4_e2e: bool = false,
    run_test_qwen4_vision: bool = false,
    run_test_graphs: bool = false,
    run_bench_16k1k: bool = false,
    run_test_qwen4_megakernel: bool = false,
    run_test_qwen4_tp: bool = false,
    run_test_lfm3: bool = false,
    run_bench_lfm3: bool = false,
    run_test_vektor1: bool = false,
    qwen4_vision_golden_dir: ?[]const u8 = null,
    qwen4_vision_model_dir: ?[]const u8 = null,
    lfm3_golden_dir: ?[]const u8 = null,
    lfm3_vision_dir: ?[]const u8 = null,
    lfm3_video_dir: ?[]const u8 = null,
    lfm3_audio_dir: ?[]const u8 = null,
    lfm3_speech_dir: ?[]const u8 = null,

    pub fn hasNonSmokeGpuAction(self: *const CliConfig) bool {
        return self.run_test_layer0 or self.run_test_decode or self.run_contract or
            self.run_concurrency or self.run_bench_attn or self.run_bench_decode_l3 or
            self.run_test_prefill or self.test_spec != null or self.run_vision or
            self.run_bench_sched or self.run_test_graphs or self.run_bench_16k1k or
            self.run_test_server or self.run_serve or self.run_test_real_inkling2 or
            self.run_test_real_qwen4 or self.run_test_p2p or self.run_test_tp or
            self.run_test_ebpf or self.run_test_vpage or self.run_test_kv_offload or
            self.run_test_moe_offload or self.run_test_hi2v5 or self.run_test_qwen4 or
            self.run_test_qwen4_e2e or self.run_test_qwen4_vision or self.run_test_qwen4_megakernel or self.run_test_qwen4_tp or
            self.run_test_lfm3 or self.run_bench_lfm3;
    }

    pub fn shouldRunSmoke(self: *const CliConfig) bool {
        return self.explicit_smoke or (!self.hasNonSmokeGpuAction() and !self.run_test_vektor1 and !self.run_test_loader and self.pack_model_dir == null and self.test_hf_repo == null);
    }

    pub fn shouldResolveModel(self: *const CliConfig) bool {
        if (self.model_spec == null and self.pack_file_path == null and self.model_dir_path == null) return false;
        return self.run_test_real_inkling2 or self.run_test_real_qwen4 or self.run_test_server or self.run_serve;
    }
};

fn parseBoolToggle(s: []const u8) !bool {
    if (std.ascii.eqlIgnoreCase(s, "on") or std.ascii.eqlIgnoreCase(s, "true") or std.mem.eql(u8, s, "1")) return true;
    if (std.ascii.eqlIgnoreCase(s, "off") or std.ascii.eqlIgnoreCase(s, "false") or std.mem.eql(u8, s, "0")) return false;
    return error.InvalidArgs;
}

fn parseEnvTrue(s: []const u8) bool {
    return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true");
}

fn parseBackendKind(s: []const u8) !hal.BackendKind {
    if (std.mem.eql(u8, s, "kfd")) return .kfd_aql;
    if (std.mem.eql(u8, s, "hip")) return .hip_thin;
    if (std.mem.eql(u8, s, "cpu")) return .cpu;
    return error.InvalidArgs;
}

fn parseKvCacheMode(s: []const u8) !kv_conv_pager.KvCacheMode {
    if (std.mem.eql(u8, s, "fp16")) return .fp16;
    if (std.mem.eql(u8, s, "int8")) return .int8_per32;
    return error.InvalidArgs;
}

fn parseIntRange(comptime T: type, s: []const u8, min_v: T, max_v: T) !T {
    const parsed = std.fmt.parseInt(T, s, 10) catch return error.InvalidArgs;
    if (parsed < min_v or parsed > max_v) return error.InvalidArgs;
    return parsed;
}

fn parseFloatRange(s: []const u8, min_v: f64, max_v: f64) !f64 {
    const parsed = std.fmt.parseFloat(f64, s) catch return error.InvalidArgs;
    if (parsed < min_v or parsed > max_v) return error.InvalidArgs;
    return parsed;
}

pub fn printUsage(out: anytype) !void {
    try out.print(
        \\hix2 — Zero-ROCm Bare-Metal RDNA2/RDNA3 (gfx1030/gfx1100) Inference Engine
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
        \\  --arch <gfx...>                 Restrict runtime GPU arch selection (env: HIX2_GPU_ARCH)
        \\  --backend <kfd|hip|cpu>         HAL backend (env: HIX2_BACKEND, default: kfd; cpu uses AVX2/AVX-512 SIMD)
        \\  --cpu-isa <auto|scalar|avx2|avx512> CPU SIMD ISA (env: HIX2_CPU_ISA, default: auto)
        \\  --cpu-threads <n>               CPU worker thread count, 0=auto (env: HIX2_CPU_THREADS, default: 0)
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
        \\  --test-server | --test-p2p | --test-tp | --test-ebpf | --test-vpage | --test-kv-offload | --test-moe-offload | --test-hi2v5 | --test-qwen4 | --test-qwen4-e2e | --test-qwen4-megakernel | --test-qwen4-tp | --test-lfm3 [--pack-file P --golden-dir D] | --bench-lfm3 --pack-file P | --test-vektor1
        \\  --prefill-len <n> | --iters <n> | --ref <path>
        \\  -h, --help                      Show this help message
        \\
    , .{cfg.max_position_embeddings});
}

fn nonEmptyEnv(em: anytype, key: []const u8) ?[]const u8 {
    const v = em.get(key) orelse return null;
    return if (v.len > 0) v else null;
}

pub fn applyEnv(c: *CliConfig, em: anytype) !void {
    if (nonEmptyEnv(em, "HIX2_HOST")) |v| c.serve_host = v;
    if (nonEmptyEnv(em, "HIX2_PORT")) |v| c.serve_port = std.fmt.parseInt(u16, v, 10) catch return error.InvalidArgs;
    if (nonEmptyEnv(em, "HIX2_PACK_FILE")) |v| c.pack_file_path = v;
    if (nonEmptyEnv(em, "HIX2_MODEL")) |v| c.model_spec = v;
    if (nonEmptyEnv(em, "HIX2_REVISION")) |v| c.revision_opt = v;
    if (nonEmptyEnv(em, "HIX2_SERVED_MODEL_NAME")) |v| c.served_model_name_opt = v;
    if (nonEmptyEnv(em, "HF_HUB_OFFLINE")) |v| if (parseEnvTrue(v)) {
        c.offline_mode = true;
    };
    if (nonEmptyEnv(em, "HIX2_OFFLINE")) |v| if (parseEnvTrue(v)) {
        c.offline_mode = true;
    };
    if (nonEmptyEnv(em, "HIX2_PRUNE_SAFETENSORS")) |v| if (parseEnvTrue(v)) {
        c.prune_safetensors = true;
    };
    if (nonEmptyEnv(em, "HIX2_TOKENIZER")) |v| c.tokenizer_path = v;
    if (nonEmptyEnv(em, "HIX2_DRAFT_VOCAB")) |v| c.draft_vocab_path = v;
    if (nonEmptyEnv(em, "HIX2_HSACO_DIR")) |v| c.hsaco_dir_opt = v;
    if (nonEmptyEnv(em, "HIX2_GPU_ARCH")) |v| c.gpu_arch_opt = v;
    if (nonEmptyEnv(em, "HIX2_BACKEND")) |v| c.backend_kind = try parseBackendKind(v);
    if (nonEmptyEnv(em, "HIX2_CPU_ISA")) |v| c.cpu_isa_opt = try cpu_isa.parseCpuIsa(v);
    if (nonEmptyEnv(em, "HIX2_CPU_THREADS")) |v| c.cpu_threads = std.fmt.parseInt(usize, v, 10) catch return error.InvalidArgs;
    if (nonEmptyEnv(em, "HIX2_TP")) |v| c.tp_world = std.fmt.parseInt(u32, v, 10) catch return error.InvalidArgs;
    if (nonEmptyEnv(em, "HIX2_GPU")) |v| c.gpu_idx = std.fmt.parseInt(u32, v, 10) catch return error.InvalidArgs;
    if (nonEmptyEnv(em, "HIX2_GPUS")) |v| c.gpus_csv = v;
    if (nonEmptyEnv(em, "HIX2_MAX_SEQ_LEN")) |v| c.max_seq_len_opt = try parseIntRange(usize, v, 128, std.math.maxInt(usize));
    if (nonEmptyEnv(em, "HIX2_KV_CACHE")) |v| c.kv_cache_mode_opt = try parseKvCacheMode(v);
    if (nonEmptyEnv(em, "HIX2_KV_BLOCKS")) |v| c.kv_blocks_opt = try parseIntRange(usize, v, 16, std.math.maxInt(usize));
    if (nonEmptyEnv(em, "HIX2_KV_OFFLOAD_RAM_MB")) |v| c.kv_offload_ram_mb = std.fmt.parseInt(usize, v, 10) catch return error.InvalidArgs;
    if (nonEmptyEnv(em, "HIX2_KV_OFFLOAD_DISK")) |v| c.kv_offload_disk_path = v;
    if (nonEmptyEnv(em, "HIX2_QSA_WS_VRAM_SLOTS")) |v| c.qsa_ws_vram_slots = std.fmt.parseInt(u32, v, 10) catch return error.InvalidArgs;
    if (nonEmptyEnv(em, "HIX2_MOE_OFFLOAD_VRAM_MB")) |v| c.moe_offload_vram_mb = std.fmt.parseInt(usize, v, 10) catch return error.InvalidArgs;
    if (nonEmptyEnv(em, "HIX2_MOE_OFFLOAD_RAM_MB")) |v| c.moe_offload_ram_mb = std.fmt.parseInt(usize, v, 10) catch return error.InvalidArgs;
    if (nonEmptyEnv(em, "HIX2_MOE_OFFLOAD_DISK")) |v| c.moe_offload_disk_path = v;
    if (nonEmptyEnv(em, "HIX2_MOE_LOOKAHEAD")) |v| c.moe_lookahead = try parseBoolToggle(v);
    if (nonEmptyEnv(em, "HIX2_GPU_MEMORY_UTILIZATION")) |v| c.gpu_mem_util = try parseFloatRange(v, 0.10, 0.98);
    if (nonEmptyEnv(em, "HIX2_DENSE_MODE")) |v| c.dense_mode = try continuous_batch.parseDenseMode(v);
    if (nonEmptyEnv(em, "HIX2_MOE_PREFILL_ACT")) |v| c.moe_prefill_act = try continuous_batch.parseMoePrefillAct(v);
    if (nonEmptyEnv(em, "HIX2_PLE_STORAGE")) |v| c.ple_storage = try qwen4_runner.parsePleStorageMode(v);
    if (nonEmptyEnv(em, "HIX2_SPECULATOR")) |v| c.speculator_mode = try continuous_batch.parseSpeculatorMode(v);
    if (nonEmptyEnv(em, "HIX2_SPEC_STEPS")) |v| c.spec_steps = try parseIntRange(u32, v, 1, 7);
    if (nonEmptyEnv(em, "HIX2_VCN")) |v| c.vcn_mode = try continuous_batch.parseVcnMode(v);
    if (nonEmptyEnv(em, "HIX2_MEGAKERNEL")) |v| c.enable_megakernel = try parseBoolToggle(v);
    if (nonEmptyEnv(em, "HIX2_GRAPHS")) |v| c.enable_graphs = try parseBoolToggle(v);
    if (nonEmptyEnv(em, "HIX2_MAX_ACTIVE_SEQS")) |v| c.max_active_seqs = try parseIntRange(usize, v, 1, continuous_batch.MAX_ACTIVE_SEQS_LIMIT);
    if (nonEmptyEnv(em, "HIX2_MAX_SNAPSHOTS")) |v| c.max_snapshots = try parseIntRange(usize, v, 0, continuous_batch.MAX_SNAPSHOTS_LIMIT);
    if (nonEmptyEnv(em, "HIX2_PREFILL_CHUNK")) |v| c.prefill_chunk_opt = try parseIntRange(usize, v, 32, 2048);
    if (nonEmptyEnv(em, "HIX2_VISION_MAX_CELLS")) |v| c.vision_max_cells_opt = try parseIntRange(usize, v, 16, 16384);
    if (nonEmptyEnv(em, "HIX2_VISION_MAX_IMAGES")) |v| c.vision_max_images_opt = try parseIntRange(usize, v, 1, 256);
    if (nonEmptyEnv(em, "HIX2_MAX_CONNS")) |v| c.max_conns = try parseIntRange(usize, v, 1, 1024);
    if (nonEmptyEnv(em, "HIX2_MAX_BODY_MB")) |v| c.max_body_mb = try parseIntRange(usize, v, 1, 512);
    if (nonEmptyEnv(em, "HIX2_MAX_HEADER_KB")) |v| c.max_header_kb = try parseIntRange(usize, v, 4, 1024);
}

pub fn applyArgs(c: *CliConfig, arg_it: anytype, out: anytype) !void {
    while (arg_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            c.show_help = true;
            return;
        } else if (std.mem.eql(u8, arg, "--backend")) {
            c.backend_kind = try parseBackendKind(arg_it.next() orelse return error.InvalidArgs);
        } else if (std.mem.eql(u8, arg, "--cpu-isa")) {
            const raw_isa = arg_it.next() orelse return error.InvalidArgs;
            c.cpu_isa_opt = cpu_isa.parseCpuIsa(raw_isa) catch {
                try out.print("Error: unknown --cpu-isa '{s}' (expected auto, scalar, avx2, or avx512)\n", .{raw_isa});
                return error.InvalidArgs;
            };
        } else if (std.mem.eql(u8, arg, "--cpu-threads")) {
            c.cpu_threads = std.fmt.parseInt(usize, arg_it.next() orelse return error.InvalidArgs, 10) catch return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--gpu")) {
            c.gpu_idx = try std.fmt.parseInt(u32, arg_it.next() orelse return error.InvalidArgs, 10);
        } else if (std.mem.eql(u8, arg, "--hsaco-dir")) {
            c.hsaco_dir_opt = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--arch")) {
            c.gpu_arch_opt = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--iters")) {
            c.iters = try std.fmt.parseInt(u32, arg_it.next() orelse return error.InvalidArgs, 10);
        } else if (std.mem.eql(u8, arg, "--smoke")) {
            c.explicit_smoke = true;
        } else if (std.mem.eql(u8, arg, "--ref")) {
            c.ref_path = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--test-layer0")) {
            c.run_test_layer0 = true;
        } else if (std.mem.eql(u8, arg, "--test-decode")) {
            c.run_test_decode = true;
        } else if (std.mem.eql(u8, arg, "--contract")) {
            c.run_contract = true;
        } else if (std.mem.eql(u8, arg, "--concurrency")) {
            c.run_concurrency = true;
        } else if (std.mem.eql(u8, arg, "--bench-attn")) {
            c.run_bench_attn = true;
        } else if (std.mem.eql(u8, arg, "--bench-decode-l3")) {
            c.run_bench_decode_l3 = true;
        } else if (std.mem.eql(u8, arg, "--test-prefill")) {
            c.run_test_prefill = true;
        } else if (std.mem.eql(u8, arg, "--test-spec")) {
            var look = arg_it.*;
            if (look.next()) |peek| {
                if (!std.mem.startsWith(u8, peek, "-")) {
                    _ = arg_it.next();
                    c.test_spec = continuous_batch.parseSpeculatorKind(peek) catch {
                        try out.print("Error: unknown --test-spec '{s}' (supported: dspark)\n", .{peek});
                        return error.InvalidArgs;
                    };
                    continue;
                }
            }
            c.test_spec = .dspark;
        } else if (std.mem.eql(u8, arg, "--vision")) {
            c.run_vision = true;
        } else if (std.mem.eql(u8, arg, "--draft-vocab")) {
            c.draft_vocab_path = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--prefill-len")) {
            c.prefill_len = try std.fmt.parseInt(usize, arg_it.next() orelse return error.InvalidArgs, 10);
        } else if (std.mem.eql(u8, arg, "--prefill-chunk")) {
            c.prefill_chunk_opt = try parseIntRange(usize, arg_it.next() orelse return error.InvalidArgs, 32, 2048);
        } else if (std.mem.eql(u8, arg, "--test-loader")) {
            c.run_test_loader = true;
        } else if (std.mem.eql(u8, arg, "--model-dir")) {
            c.model_dir_path = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--tokenizer")) {
            c.tokenizer_path = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--pack-model")) {
            c.pack_model_dir = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--pack-out")) {
            c.pack_out_path = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--pack-file")) {
            c.pack_file_path = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--model")) {
            c.model_spec = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--revision")) {
            c.revision_opt = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--cache-dir")) {
            c.cache_dir_opt = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--hf-token")) {
            c.hf_token_opt = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--offline")) {
            c.offline_mode = true;
        } else if (std.mem.eql(u8, arg, "--prune-safetensors")) {
            c.prune_safetensors = true;
        } else if (std.mem.eql(u8, arg, "--served-model-name")) {
            c.served_model_name_opt = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--test-hf")) {
            c.test_hf_repo = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--test-real-inkling2")) {
            c.run_test_real_inkling2 = true;
        } else if (std.mem.eql(u8, arg, "--test-real-qwen4")) {
            c.run_test_real_qwen4 = true;
        } else if (std.mem.eql(u8, arg, "--bench-sched")) {
            c.run_bench_sched = true;
        } else if (std.mem.eql(u8, arg, "--test-server")) {
            c.run_test_server = true;
        } else if (std.mem.eql(u8, arg, "--serve")) {
            c.run_serve = true;
            var look = arg_it.*;
            if (look.next()) |peek| {
                if (!std.mem.startsWith(u8, peek, "-")) {
                    _ = arg_it.next();
                    c.model_spec = peek;
                }
            }
        } else if (std.mem.eql(u8, arg, "--host")) {
            c.serve_host = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--port")) {
            c.serve_port = try std.fmt.parseInt(u16, arg_it.next() orelse return error.InvalidArgs, 10);
        } else if (std.mem.eql(u8, arg, "--max-seq-len")) {
            c.max_seq_len_opt = try parseIntRange(usize, arg_it.next() orelse return error.InvalidArgs, 128, std.math.maxInt(usize));
        } else if (std.mem.eql(u8, arg, "--kv-blocks")) {
            c.kv_blocks_opt = try parseIntRange(usize, arg_it.next() orelse return error.InvalidArgs, 16, std.math.maxInt(usize));
        } else if (std.mem.eql(u8, arg, "--kv-offload-ram-mb")) {
            c.kv_offload_ram_mb = try std.fmt.parseInt(usize, arg_it.next() orelse return error.InvalidArgs, 10);
        } else if (std.mem.eql(u8, arg, "--kv-offload-disk")) {
            c.kv_offload_disk_path = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--moe-offload-vram-mb")) {
            c.moe_offload_vram_mb = try std.fmt.parseInt(usize, arg_it.next() orelse return error.InvalidArgs, 10);
        } else if (std.mem.eql(u8, arg, "--moe-offload-ram-mb")) {
            c.moe_offload_ram_mb = try std.fmt.parseInt(usize, arg_it.next() orelse return error.InvalidArgs, 10);
        } else if (std.mem.eql(u8, arg, "--moe-offload-disk")) {
            c.moe_offload_disk_path = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--moe-lookahead")) {
            c.moe_lookahead = try parseBoolToggle(arg_it.next() orelse return error.InvalidArgs);
        } else if (std.mem.eql(u8, arg, "--gpu-memory-utilization")) {
            c.gpu_mem_util = try parseFloatRange(arg_it.next() orelse return error.InvalidArgs, 0.10, 0.98);
        } else if (std.mem.eql(u8, arg, "--kv-cache")) {
            c.kv_cache_mode_opt = try parseKvCacheMode(arg_it.next() orelse return error.InvalidArgs);
        } else if (std.mem.eql(u8, arg, "--qsa-ws-vram-slots")) {
            c.qsa_ws_vram_slots = try std.fmt.parseInt(u32, arg_it.next() orelse return error.InvalidArgs, 10);
        } else if (std.mem.eql(u8, arg, "--dense-mode")) {
            const dv = arg_it.next() orelse return error.InvalidArgs;
            c.dense_mode = continuous_batch.parseDenseMode(dv) catch {
                try out.print("Error: unknown --dense-mode '{s}' (expected auto, fp16, or w8a16)\n", .{dv});
                return error.InvalidArgs;
            };
        } else if (std.mem.eql(u8, arg, "--moe-prefill-act")) {
            const mv = arg_it.next() orelse return error.InvalidArgs;
            c.moe_prefill_act = continuous_batch.parseMoePrefillAct(mv) catch {
                try out.print("Error: unknown --moe-prefill-act '{s}' (expected int8 or fp16)\n", .{mv});
                return error.InvalidArgs;
            };
        } else if (std.mem.eql(u8, arg, "--ple-storage")) {
            const pv = arg_it.next() orelse return error.InvalidArgs;
            c.ple_storage = qwen4_runner.parsePleStorageMode(pv) catch {
                try out.print("Error: unknown --ple-storage '{s}' (expected auto, ram, or disk)\n", .{pv});
                return error.InvalidArgs;
            };
        } else if (std.mem.eql(u8, arg, "--speculator")) {
            const sv = arg_it.next() orelse return error.InvalidArgs;
            c.speculator_mode = continuous_batch.parseSpeculatorMode(sv) catch {
                try out.print("Error: unknown --speculator '{s}' (expected auto, none, or dspark)\n", .{sv});
                return error.InvalidArgs;
            };
        } else if (std.mem.eql(u8, arg, "--spec-steps")) {
            c.spec_steps = try parseIntRange(u32, arg_it.next() orelse return error.InvalidArgs, 1, 7);
        } else if (std.mem.eql(u8, arg, "--vcn")) {
            const vv = arg_it.next() orelse return error.InvalidArgs;
            c.vcn_mode = continuous_batch.parseVcnMode(vv) catch {
                try out.print("Error: unknown --vcn '{s}' (expected auto or off)\n", .{vv});
                return error.InvalidArgs;
            };
        } else if (std.mem.eql(u8, arg, "--megakernel")) {
            c.enable_megakernel = try parseBoolToggle(arg_it.next() orelse return error.InvalidArgs);
        } else if (std.mem.eql(u8, arg, "--graphs")) {
            c.enable_graphs = try parseBoolToggle(arg_it.next() orelse return error.InvalidArgs);
        } else if (std.mem.eql(u8, arg, "--max-active-seqs")) {
            c.max_active_seqs = try parseIntRange(usize, arg_it.next() orelse return error.InvalidArgs, 1, continuous_batch.MAX_ACTIVE_SEQS_LIMIT);
        } else if (std.mem.eql(u8, arg, "--max-snapshots")) {
            c.max_snapshots = try parseIntRange(usize, arg_it.next() orelse return error.InvalidArgs, 0, continuous_batch.MAX_SNAPSHOTS_LIMIT);
        } else if (std.mem.eql(u8, arg, "--vision-max-cells")) {
            c.vision_max_cells_opt = try parseIntRange(usize, arg_it.next() orelse return error.InvalidArgs, 16, 16384);
        } else if (std.mem.eql(u8, arg, "--vision-max-images")) {
            c.vision_max_images_opt = try parseIntRange(usize, arg_it.next() orelse return error.InvalidArgs, 1, 256);
        } else if (std.mem.eql(u8, arg, "--max-conns")) {
            c.max_conns = try parseIntRange(usize, arg_it.next() orelse return error.InvalidArgs, 1, 1024);
        } else if (std.mem.eql(u8, arg, "--max-body-mb")) {
            c.max_body_mb = try parseIntRange(usize, arg_it.next() orelse return error.InvalidArgs, 1, 512);
        } else if (std.mem.eql(u8, arg, "--max-header-kb")) {
            c.max_header_kb = try parseIntRange(usize, arg_it.next() orelse return error.InvalidArgs, 4, 1024);
        } else if (std.mem.eql(u8, arg, "--tp")) {
            c.tp_world = try std.fmt.parseInt(u32, arg_it.next() orelse return error.InvalidArgs, 10);
        } else if (std.mem.eql(u8, arg, "--gpus")) {
            c.gpus_csv = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--test-p2p")) {
            c.run_test_p2p = true;
        } else if (std.mem.eql(u8, arg, "--test-tp")) {
            c.run_test_tp = true;
        } else if (std.mem.eql(u8, arg, "--test-ebpf")) {
            c.run_test_ebpf = true;
        } else if (std.mem.eql(u8, arg, "--test-vpage")) {
            c.run_test_vpage = true;
        } else if (std.mem.eql(u8, arg, "--test-kv-offload")) {
            c.run_test_kv_offload = true;
        } else if (std.mem.eql(u8, arg, "--test-moe-offload")) {
            c.run_test_moe_offload = true;
        } else if (std.mem.eql(u8, arg, "--test-hi2v5")) {
            c.run_test_hi2v5 = true;
        } else if (std.mem.eql(u8, arg, "--test-qwen4")) {
            c.run_test_qwen4 = true;
        } else if (std.mem.eql(u8, arg, "--test-qwen4-e2e")) {
            c.run_test_qwen4_e2e = true;
        } else if (std.mem.eql(u8, arg, "--test-qwen4-vision")) {
            c.run_test_qwen4_vision = true;
        } else if (std.mem.eql(u8, arg, "--qwen4-vision-golden-dir")) {
            c.qwen4_vision_golden_dir = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--qwen4-vision-model-dir")) {
            c.qwen4_vision_model_dir = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--test-graphs")) {
            c.run_test_graphs = true;
        } else if (std.mem.eql(u8, arg, "--bench-16k1k")) {
            c.run_bench_16k1k = true;
        } else if (std.mem.eql(u8, arg, "--test-qwen4-megakernel")) {
            c.run_test_qwen4_megakernel = true;
        } else if (std.mem.eql(u8, arg, "--test-qwen4-tp")) {
            c.run_test_qwen4_tp = true;
        } else if (std.mem.eql(u8, arg, "--speech-golden-dir")) {
            c.lfm3_speech_dir = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--audio-golden-dir")) {
            c.lfm3_audio_dir = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--video-golden-dir")) {
            c.lfm3_video_dir = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--vision-golden-dir")) {
            c.lfm3_vision_dir = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--golden-dir")) {
            c.lfm3_golden_dir = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--bench-lfm3")) {
            c.run_bench_lfm3 = true;
        } else if (std.mem.eql(u8, arg, "--test-lfm3")) {
            c.run_test_lfm3 = true;
        } else if (std.mem.eql(u8, arg, "--test-vektor1")) {
            c.run_test_vektor1 = true;
        } else {
            try out.print("Unknown argument: {s} (use --help)\n", .{arg});
            return error.InvalidArgs;
        }
    }
}

pub fn resolveGpuList(c: *CliConfig, allocator: std.mem.Allocator, out: anytype) ![]u32 {
    var gpu_list = std.ArrayList(u32).empty;
    errdefer gpu_list.deinit(allocator);
    if (c.gpus_csv) |csv| {
        var it_g = std.mem.splitScalar(u8, csv, ',');
        while (it_g.next()) |tok| {
            const trimmed = std.mem.trim(u8, tok, " \t");
            if (trimmed.len == 0) continue;
            try gpu_list.append(allocator, try std.fmt.parseInt(u32, trimmed, 10));
        }
        if (gpu_list.items.len == 0) return error.InvalidArgs;
        if (c.tp_world == 1 and gpu_list.items.len > 1) {
            c.tp_world = @intCast(gpu_list.items.len);
        } else if (c.tp_world > 1 and gpu_list.items.len != c.tp_world) {
            try out.print("Error: --tp {d} does not match --gpus count {d}\n", .{ c.tp_world, gpu_list.items.len });
            return error.InvalidArgs;
        }
        c.gpu_idx = gpu_list.items[0];
    } else {
        if (c.run_test_qwen4_tp and c.tp_world == 1) c.tp_world = 2;
        if (c.tp_world == 0 or c.tp_world > 8) return error.InvalidArgs;
        for (0..c.tp_world) |r| {
            try gpu_list.append(allocator, c.gpu_idx + @as(u32, @intCast(r)));
        }
    }
    return gpu_list.toOwnedSlice(allocator);
}

test "CliConfig shouldRunSmoke and hasNonSmokeGpuAction handle loader and test flags" {
    var c = CliConfig{};
    try std.testing.expect(c.shouldRunSmoke());
    try std.testing.expect(!c.hasNonSmokeGpuAction());

    c.run_test_loader = true;
    try std.testing.expect(!c.shouldRunSmoke());
    try std.testing.expect(!c.hasNonSmokeGpuAction());

    c.run_test_qwen4 = true;
    try std.testing.expect(!c.shouldRunSmoke());
    try std.testing.expect(c.hasNonSmokeGpuAction());
}
