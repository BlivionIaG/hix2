pub const Inkling2Config = struct {
    pub const vocab_size: u32 = 200_058;
    pub const padded_vocab_size: u32 = 201_024;
    pub const max_position_embeddings: usize = 1_048_576;
    pub const hidden_size: u32 = 2304;
    pub const num_hidden_layers: u32 = 24;
    pub const loop_start: u32 = 6;
    pub const loop_end: u32 = 18;
    pub const loop_num_passes: u32 = 3;
    pub const total_visits: u32 = num_hidden_layers + (loop_num_passes - 1) * (loop_end - loop_start);
    pub const loop_gate_rank: u32 = 64;

    pub const num_attention_heads: u32 = 24;
    pub const num_key_value_heads: u32 = 8;
    pub const head_dim: u32 = 128;
    pub const sliding_window_size: u32 = 1024;
    pub const d_rel: u32 = 16;
    pub const rel_extent: u32 = 1024;
    pub const log_scaling_n_floor: u32 = 8192;
    pub const log_scaling_alpha: f32 = 0.1;
    pub const rms_norm_eps: f32 = 1.0e-6;
    pub const sconv_kernel_size: u32 = 4;

    pub const intermediate_size: u32 = 1152;
    pub const n_routed_experts: u32 = 128;
    pub const num_experts_per_tok: u32 = 8;
    pub const route_scale: f32 = 8.0;
    pub const qk_l2_clip_threshold: f32 = 22.627416997969522;
    pub const rel_l2_clip_threshold: f32 = 8.0;
    pub const n_layers_per_attn_res_block: u32 = 6;
    pub const aux_hidden_state_layers: [3]u32 = .{ 5, 23, 41 };

    pub const mlp_gate_softcap: f32 = 4.0;
    pub const mlp_up_softcap: f32 = 25.0;
    pub const final_logit_softcapping: f32 = 30.0;
    pub const image_token_id: u32 = 200_054;

    pub fn isSlidingLayer(layer_idx: u32) bool {
        return ((layer_idx + 1) % n_layers_per_attn_res_block) != 0;
    }

    pub fn isBlockBoundary(layer_idx: u32) bool {
        return (layer_idx % n_layers_per_attn_res_block) == 0;
    }

    pub fn isLoopLayer(layer_idx: u32) bool {
        return layer_idx >= loop_start and layer_idx < loop_end;
    }
};
