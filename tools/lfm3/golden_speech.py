"""Dump golden activations of the HF LFM3-Omni-2B SPEECH OUTPUT path (depthformer + MaskGIT, codebook feedback,
interleaved text/audio generation, LiquidCodec decode to 24 kHz; CPU, fp32, eager attention).

Usage: python -I golden_speech.py <snapshot_dir> <out_dir>      (env MAX_SLOTS=120 MAX_SLOTS_AUDIO=80 THREADS=24)
Every array is float32 C order unless noted. Codebook index k is always the row/first axis in codebook order 0..11.
  tensors.txt                                    audio-out tensor names/shapes/dtypes (model + codec decoder side)
  token_ids.json                                 special token ids used by the state machine
  E2E interleaved run ("Say hello.", generation_mode="interleaved", greedy text, argmax audio, no penalties):
    gen_trace.json                               every generated slot: text id/piece or 12 codes (+eos, +perm)
    codes.npy (int32 [12,N])                     non-EOS frames, codec order
    e2e_hidden.npy [S,2048]                      backbone last hidden (after embedding_norm) that produced slot s
    e2e_fed.npy [S',2048]                        embedding fed to the backbone for slot s (token emb or feedback)
    e2e_positions.npy (int64 [S'])               position id of each fed slot; e2e_prompt_ids.npy (int64)
  E2E audio-mode run (TTS system prompt, generation_mode="audio"): gen_trace_audio.json, codes_audio.npy
  DEPTHFORMER (one frame from h0 = e2e_hidden at the first audio slot, permutation forced to the E2E one):
    h0.npy [2048], depth_perm.npy (int32 [12]), depth_s.npy [12,1024] (depth_linear(h0) reshaped)
    per pass P in 0..2: depth_masked_passP (uint8 [12]), depth_codes_in_passP (int32 [12], 0 where masked),
      depth_z_passP [12,1024] (trunk input), depth_layerNN_passP [12,1024] (NN=00..02),
      depth_trunk_norm_passP [12,1024] (trunk embedding_norm), depth_cbnorm_passP [12,1024] (per-codebook norm),
      depth_logits_passP [12,2017], depth_codes_after_passP (int32 [12], -1 = still hidden)
    depth_codes_argmax.npy (int32 [12]) == codes of the first E2E frame
    sampled frame (seed 11, audio_temperature 0.4, audio_repetition_penalty 1.2, history = sample_history):
      sample_history.npy (int32 [H,12]), sample_perm.npy, sample_logits_passP [12,2017], sample_probs.npy [12,2017]
      (softmax(penalised logits / T) of the pass that sampled codebook k), sample_codes.npy (int32 [12])
  FEEDBACK: feedback_emb.npy [2048] = sum_k codebook_embedding[c_k + 2017 k] for depth_codes_argmax,
    feedback_eos_emb.npy [2048] for the all-2016 end-of-audio frame
  CODEC DECODE (codes.npy): fsq_digits (int32 [N,12,4]), fsq_values [N,48], q_project_out [N,256],
    from_quantizer [N,512], upsampled [6N,512], codec_layerNN [6N,512] (8 layers), codec_final_norm [6N,512],
    codec_lin [6N,1282], spec_logmag [641,6N], spec_angle [641,6N], istft_window [1280], istft_frames [1280,6N],
    ola_audio / ola_envelope [(6N-1)*320+1280], wav.npy [1920 N], out.wav (24 kHz s16 mono), streaming.json
"""
import json
import os
import sys
import time
import wave

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoModelForImageTextToText, AutoProcessor
from transformers.dynamic_module_utils import get_class_from_dynamic_module

snap, out = sys.argv[1], sys.argv[2]
MAX_SLOTS = int(os.environ.get("MAX_SLOTS", "120"))
MAX_SLOTS_AUDIO = int(os.environ.get("MAX_SLOTS_AUDIO", "80"))
torch.set_num_threads(int(os.environ.get("THREADS", "24")))
os.makedirs(out, exist_ok=True)
torch.manual_seed(0)


def save(name, a, dtype=np.float32):
    if isinstance(a, torch.Tensor):
        a = a.detach().cpu()
        a = (a.float() if dtype == np.float32 else a).numpy()
    np.save(f"{out}/{name}.npy", np.ascontiguousarray(np.asarray(a).astype(dtype)))


def maxdiff(a, b):
    return float((a.double() - b.double()).abs().max())


# 0. tensor inventory (audio-out side only)
inv = []
with safe_open(f"{snap}/model.safetensors", "pt") as f:
    for k in sorted(f.keys()):
        if k.startswith(("model.depth_decoder.", "model.codebook_embedding", "lm_head")):
            s = f.get_slice(k)
            inv.append(f"model.safetensors  {k}  {s.get_shape()}  {s.get_dtype()}")
with safe_open(f"{snap}/audio_tokenizer/model.safetensors", "pt") as f:
    for k in sorted(f.keys()):
        if k.startswith(("decoder.", "from_quantizer.", "quantizer.")):
            s = f.get_slice(k)
            inv.append(f"audio_tokenizer    {k}  {s.get_shape()}  {s.get_dtype()}")
with open(f"{out}/tensors.txt", "w") as fh:
    fh.write("\n".join(inv) + "\n")
print(f"tensor inventory: {len(inv)} entries")

# 1. model (fp32 eager), processor, codec (fp32)
t0 = time.time()
model = AutoModelForImageTextToText.from_pretrained(snap, trust_remote_code=True, dtype=torch.float32,
                                                    attn_implementation="eager").eval()
proc = AutoProcessor.from_pretrained(snap, trust_remote_code=True)
Codec = get_class_from_dynamic_module("modeling_liquid_codec.LiquidCodecModel", snap)
codec = Codec.from_pretrained(f"{snap}/audio_tokenizer", dtype=torch.float32, attn_implementation="eager").eval()
print(f"loaded in {time.time() - t0:.1f}s; codec attn={codec.config._attn_implementation}")
cfg, tok = model.config, proc.tokenizer
NCB, CBS, EOS = cfg.num_codebooks, cfg.codebook_size, cfg.audio_eos_code
names = ["<|im_end|>", "<|im_start|>", "<|startoftext|>", "<|audio_start|>", "<|text_end|>", "<|mixed_start|>",
         "<|audio_out|>", "<|audio|>", "<|image|>", "<|video|>", "<think>", "</think>", "<|pad|>"]
tid = {n: tok.convert_tokens_to_ids(n) for n in names}
tid.update(cfg_audio_out=cfg.audio_out_token_id, cfg_audio_start=cfg.audio_start_token_id,
           cfg_text_end=cfg.text_end_token_id, cfg_mixed_start=cfg.mixed_start_token_id,
           gen_eos=list(model.generation_config.eos_token_id), gen_pad=model.generation_config.pad_token_id,
           gen_bos=model.generation_config.bos_token_id)
with open(f"{out}/token_ids.json", "w") as fh:
    json.dump(tid, fh, indent=1)
print("token ids:", tid)

dd = model.model.depth_decoder
lm = model.model.language_model

# 2. instrumentation: randperm (MaskGIT order), backbone calls, depth calls
_randperm = torch.randperm
perms, forced = [], []


def randperm(n, *a, **k):
    r = forced.pop(0).clone() if (n == NCB and forced) else _randperm(n, *a, **k)
    if n == NCB:
        perms.append(r.clone())
    return r


torch.randperm = randperm
lm_log, dd_log = [], []


def lm_hook(mod, args, kwargs, output):
    e, p = kwargs["inputs_embeds"], kwargs.get("position_ids")
    lm_log.append(dict(n=e.shape[1], fed=e[0, -1].clone(), pos=None if p is None else int(p[0, -1]),
                       hid=output.last_hidden_state[0, -1].clone()))


def dd_hook(mod, args, output):
    dd_log.append(dict(h=args[0].clone(), codes=args[1].clone(), masked=args[2].clone(), logits=output.clone()))


h_lm = lm.register_forward_hook(lm_hook, with_kwargs=True)
h_dd = dd.register_forward_hook(dd_hook)


def chat(system, user):
    text = proc.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                    tokenize=False, add_generation_prompt=True)
    enc = proc(text=text, return_tensors="pt")
    return text, enc["input_ids"], enc.get("attention_mask")


def simulate(kinds, tokens, eos_flags, mode0):
    """Re-derive which slots must be audio from the documented state machine; returns per-slot state notes."""
    mode, slots_left, speaking, text_done, notes = mode0, cfg.interleaved_n_text, False, False, []
    for s, kind in enumerate(kinds):
        inter = mode == "interleaved"
        expect = "audio" if (mode == "audio" or (inter and speaking)) else "text"
        assert expect == kind, f"slot {s}: state machine expects {expect}, run emitted {kind}"
        notes.append(dict(mode=mode, speaking=speaking, slots_left=slots_left, text_done=text_done))
        if kind == "audio":
            if eos_flags[s]:
                mode = "text"
        else:
            t = tokens[s]
            if t == cfg.text_end_token_id:
                if inter:
                    text_done, speaking = True, True
            elif t in tid["gen_eos"]:
                pass
            elif inter:
                pass
            elif t == cfg.audio_start_token_id:
                mode = "audio"
            elif t == cfg.mixed_start_token_id:
                mode, slots_left, speaking, text_done = "interleaved", cfg.interleaved_n_text, False, False
        if inter and not text_done:
            slots_left -= 1
            if slots_left == 0:
                speaking = not speaking
                slots_left = cfg.interleaved_n_audio if speaking else cfg.interleaved_n_text
    return notes


def run_e2e(system, user, mode, max_slots, seed, tag):
    text, ids, am = chat(system, user)
    perms.clear(), lm_log.clear(), dd_log.clear()
    torch.manual_seed(seed)
    t0 = time.time()
    with torch.no_grad():
        o = model.generate(input_ids=ids, attention_mask=am, generation_mode=mode, max_new_tokens=max_slots,
                           do_sample=False, repetition_penalty=1.0, audio_temperature=0.0,
                           audio_repetition_penalty=1.0, return_audio_eos=True, return_dict_in_generate=True)
    dt = time.time() - t0
    P = lm_log[0]["n"]  # prefill length, including the appended mode marker
    gen = o.sequences[0, P:int(o.sequence_lengths[0])].tolist()
    codes_all = o.audio_codes[0, :, :int(o.audio_lengths[0])]
    slots, kinds, toks, eosf, fi, frames = [], [], [], [], 0, []
    for s, t in enumerate(gen):
        if t == cfg.audio_out_token_id:
            c = codes_all[:, fi]
            is_eos = bool((c == EOS).all())
            slots.append(dict(slot=s, kind="audio", frame=fi, codes=c.tolist(), eos=is_eos, perm=perms[fi].tolist()))
            kinds.append("audio"), toks.append(None), eosf.append(is_eos)
            if not is_eos:
                frames.append(c)
            fi += 1
        else:
            slots.append(dict(slot=s, kind="text", id=t, piece=tok.convert_ids_to_tokens(t)))
            kinds.append("text"), toks.append(t), eosf.append(False)
    assert fi == len(perms) == len(dd_log) // len(cfg.maskgit_schedule), (fi, len(perms), len(dd_log))
    notes = simulate(kinds, toks, eosf, mode)
    for sl, n in zip(slots, notes):
        sl["state_before"] = n
    hid = torch.stack([e["hid"] for e in lm_log[: len(gen)]])
    fed = torch.stack([e["fed"] for e in lm_log[1:]]) if len(lm_log) > 1 else torch.zeros(0, hid.shape[1])
    pos = [e["pos"] for e in lm_log[1:]]
    # feedback check: what the loop fed for slot s == token embedding or codebook sum
    emb = model.get_input_embeddings().weight
    cbw = model.model.codebook_embedding.weight
    fb_err, txt_err = 0.0, 0.0
    for sl in slots[: fed.shape[0]]:
        if sl["kind"] == "audio":
            c = torch.tensor(sl["codes"])
            ref = cbw[c + torch.arange(NCB) * CBS].sum(0)
            fb_err = max(fb_err, maxdiff(fed[sl["slot"]], ref))
        else:
            txt_err = max(txt_err, maxdiff(fed[sl["slot"]], emb[sl["id"]]))
    last = gen[-1] if gen else None
    stop = ("im_end/eos text token" if last in tid["gen_eos"] and kinds[-1] == "text"
            else f"max_new_tokens={max_slots}" if len(gen) == max_slots else "other")
    ntext = [tok.convert_ids_to_tokens(t) for t in toks if t is not None]
    trace = dict(tag=tag, system=system, user=user, generation_mode=mode, prompt_text=text,
                 prompt_ids=ids[0].tolist(), prefill_ids_with_marker=o.sequences[0, :P].tolist(),
                 marker_appended=P != ids.shape[1], settings=dict(
                     do_sample=False, text_repetition_penalty=1.0, audio_temperature=0.0,
                     audio_repetition_penalty=1.0, seed=seed, max_new_tokens=max_slots, return_audio_eos=True),
                 num_slots=len(gen), num_frames_incl_eos=fi, num_frames=len(frames), stop_reason=stop,
                 text=tok.decode([t for t in toks if t is not None], skip_special_tokens=False),
                 text_skip_special=tok.decode([t for t in toks if t is not None], skip_special_tokens=True),
                 text_pieces=ntext, feedback_max_abs_err=fb_err, text_embed_max_abs_err=txt_err,
                 positions_fed=pos, slots=slots)
    print(f"[{tag}] {len(gen)} slots in {dt:.1f}s, frames {len(frames)} (+{fi - len(frames)} eos), stop: {stop}, "
          f"feedback err {fb_err:.2e}, text-embed err {txt_err:.2e}")
    print(f"[{tag}] kinds: {''.join('A' if k == 'audio' else 'T' for k in kinds)}")
    print(f"[{tag}] text: {trace['text']!r}")
    codes = torch.stack(frames, 1).to(torch.int32) if frames else torch.zeros(NCB, 0, dtype=torch.int32)
    return trace, codes, hid, fed, pos, ids


SYS_I = "Respond with interleaved text and audio."
trace, codes, hid, fed, pos, ids = run_e2e(SYS_I, "Say hello.", "interleaved", MAX_SLOTS, 1234, "interleaved")
with open(f"{out}/gen_trace.json", "w") as fh:
    json.dump(trace, fh, indent=1)
save("codes", codes, np.int32)
save("e2e_hidden", hid)
save("e2e_fed", fed)
save("e2e_positions", np.array(pos), np.int64)
save("e2e_prompt_ids", ids[0], np.int64)
first_audio = next(sl for sl in trace["slots"] if sl["kind"] == "audio")
h0 = hid[first_audio["slot"]].clone()
assert torch.equal(h0, dd_log[0]["h"][0]), "h0 must be the hidden the first depth pass consumed"
save("h0", h0)
e2e_perm0 = torch.tensor(first_audio["perm"])
e2e_codes0 = torch.tensor(first_audio["codes"])

SYS_A = "Perform TTS in American English using a female voice."
trace_a, codes_a, *_ = run_e2e(SYS_A, "Say hello.", "audio", MAX_SLOTS_AUDIO, 1234, "audio")
with open(f"{out}/gen_trace_audio.json", "w") as fh:
    json.dump(trace_a, fh, indent=1)
save("codes_audio", codes_a, np.int32)
h_lm.remove(), h_dd.remove()

# 3. depthformer, one frame, with per-pass activations
act = {}


def rec(name):
    return lambda m, i, o: act.setdefault(name, []).append(o.detach().clone())


hooks = [dd.depth_linear.register_forward_hook(rec("s")),
         dd.model.register_forward_pre_hook(lambda m, a, k: act.setdefault("z", []).append(k["inputs_embeds"].clone()),
                                            with_kwargs=True),
         dd.model.embedding_norm.register_forward_hook(rec("trunk_norm")),
         dd.register_forward_hook(lambda m, a, o: act.setdefault("call", []).append(
             (a[1].clone(), a[2].clone(), o.clone())))]
hooks += [layer.register_forward_hook(rec(f"layer{i}")) for i, layer in enumerate(dd.model.layers)]
hooks += [e.embedding_norm.register_forward_hook(rec(f"cbnorm{k}")) for k, e in enumerate(dd.depth_embeddings)]
forced[:] = [e2e_perm0]
perms.clear()
with torch.no_grad():
    codes_argmax = model.sample_audio_frame(h0, temperature=0.0, top_k=None, repetition_penalty=None, history=None)
assert torch.equal(perms[0], e2e_perm0)
print("depth argmax codes:", codes_argmax.tolist(), "E2E frame 0:", e2e_codes0.tolist(),
      "equal:", torch.equal(codes_argmax, e2e_codes0))
assert torch.equal(codes_argmax, e2e_codes0)
save("depth_perm", e2e_perm0, np.int32)
save("depth_s", act["s"][0].reshape(NCB, -1))
sched = list(cfg.maskgit_schedule)
bounds = np.cumsum([0] + sched)
for p in range(len(sched)):
    codes_in, masked, logits = act["call"][p]
    save(f"depth_masked_pass{p}", masked[0], np.uint8)
    save(f"depth_codes_in_pass{p}", codes_in[0], np.int32)
    save(f"depth_z_pass{p}", act["z"][p][0])
    for i in range(len(dd.model.layers)):
        save(f"depth_layer{i:02d}_pass{p}", act[f"layer{i}"][p][0])
    save(f"depth_trunk_norm_pass{p}", act["trunk_norm"][p][0])
    save(f"depth_cbnorm_pass{p}", torch.stack([act[f"cbnorm{k}"][p][0] for k in range(NCB)]))
    save(f"depth_logits_pass{p}", logits[0])
    after = torch.full((NCB,), -1, dtype=torch.int32)
    rev = e2e_perm0[: bounds[p + 1]]
    after[rev] = codes_argmax[rev].to(torch.int32)
    save(f"depth_codes_after_pass{p}", after, np.int32)
save("depth_codes_argmax", codes_argmax, np.int32)


# manual re-implementation of the depthformer from raw weights (spec check)
def depth_manual(h, codes, masked):
    sd = dd.state_dict()
    dc = cfg.depth_config
    nh, nkv, hd, eps = dc.num_attention_heads, dc.num_key_value_heads, dc.head_dim, dc.norm_eps

    def rms(x, w):
        return w * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps))

    s = (h @ sd["depth_linear.weight"].T + sd["depth_linear.bias"]).reshape(NCB, -1)
    E = torch.stack([sd[f"depth_embeddings.{k}.embedding.weight"] for k in range(NCB)])  # [12,2017,1024]
    ce = E[torch.arange(NCB), codes]
    x = s + torch.where(masked[:, None], sd["mask_embedding"][None], ce)
    theta = dc.rope_parameters["full_attention"]["rope_theta"]
    inv = 1.0 / theta ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd)
    ang = torch.arange(NCB, dtype=torch.float32)[:, None] * inv[None]
    cos, sin = torch.cat([ang.cos()] * 2, -1), torch.cat([ang.sin()] * 2, -1)

    def rope(t):  # t [heads, 12, hd]
        t1, t2 = t[..., : hd // 2], t[..., hd // 2:]
        return t * cos + torch.cat([-t2, t1], -1) * sin

    outs = []
    for i in range(dc.num_hidden_layers):
        g = lambda n: sd[f"model.layers.{i}.{n}"]  # noqa: E731
        xn = rms(x, g("operator_norm.weight"))
        q = rms((xn @ g("self_attn.q_proj.weight").T).view(NCB, nh, hd), g("self_attn.q_norm.weight")).transpose(0, 1)
        k = rms((xn @ g("self_attn.k_proj.weight").T).view(NCB, nkv, hd), g("self_attn.k_norm.weight")).transpose(0, 1)
        v = (xn @ g("self_attn.v_proj.weight").T).view(NCB, nkv, hd).transpose(0, 1)
        q, k = rope(q), rope(k)
        k, v = k.repeat_interleave(nh // nkv, 0), v.repeat_interleave(nh // nkv, 0)
        a = torch.softmax(q @ k.transpose(1, 2) * hd ** -0.5, -1) @ v  # bidirectional, no mask
        gate = torch.sigmoid(xn @ g("self_attn.gate_proj.weight").T)  # [12, heads]
        a = (a.transpose(0, 1) * gate[..., None]).reshape(NCB, nh * hd)
        x = x + a @ g("self_attn.o_proj.weight").T
        xn = rms(x, g("ffn_norm.weight"))
        x = x + (F.silu(xn @ g("feed_forward.w1.weight").T) * (xn @ g("feed_forward.w3.weight").T)) @ g(
            "feed_forward.w2.weight").T
        outs.append(x)
    u = rms(x, sd["model.embedding_norm.weight"])
    logits = torch.stack([rms(u[k], sd[f"depth_embeddings.{k}.embedding_norm.weight"]) @ E[k].T for k in range(NCB)])
    return outs, u, logits


with torch.no_grad():
    for p in range(len(sched)):
        codes_in, masked, logits = act["call"][p]
        outs, u, lg = depth_manual(h0, codes_in[0], masked[0])
        print(f"manual depth pass{p}: layer max|d| {[f'{maxdiff(o, act[f'layer{i}'][p][0]):.1e}' for i, o in enumerate(outs)]}"
              f" norm {maxdiff(u, act['trunk_norm'][p][0]):.1e} logits {maxdiff(lg, logits[0]):.1e}")
for hk in hooks:
    hk.remove()

# 3b. sampled frame: temperature 0.4, repetition penalty 1.2 over a real history
hist = codes.T[: min(8, codes.shape[1])].long()  # [H,12] previous frames
save("sample_history", hist, np.int32)
calls = []
Cls = type(model)


def sample_rec(logits, temperature, top_k, repetition_penalty=None, history=None, suppress=(), top_p=None,
               min_p=None, warpers=None):
    r = Cls._sample(logits, temperature, top_k, repetition_penalty, history, suppress, top_p, min_p, warpers)
    calls.append((logits.clone(), None if history is None else history.clone(), int(r)))
    return r


model._sample = sample_rec
forced[:] = [e2e_perm0.roll(5)]
perms.clear()
dd_calls = []
hdl = dd.register_forward_hook(lambda m, a, o: dd_calls.append(o[0].clone()))
torch.manual_seed(11)
with torch.no_grad():
    sc = model.sample_audio_frame(h0, temperature=0.4, top_k=None, repetition_penalty=1.2, history=hist)
hdl.remove()
del model._sample
sperm = perms[0]
probs = torch.zeros(NCB, CBS)
order = sperm.tolist()
pen_err = 0.0
from transformers.generation.logits_process import RepetitionPenaltyLogitsProcessor  # noqa: E402

for j, (lg, hh, r) in enumerate(calls):
    k = order[j]
    sc_ = lg.float().clone()
    for t in set(hh.tolist()):
        sc_[t] = sc_[t] * 1.2 if sc_[t] < 0 else sc_[t] / 1.2
    ref = RepetitionPenaltyLogitsProcessor(1.2)(hh.reshape(1, -1), lg.float()[None].clone())[0]
    pen_err = max(pen_err, maxdiff(sc_, ref))
    probs[k] = torch.softmax(sc_ / 0.4, -1)
    assert r == int(sc[k]) and probs[k, r] > 0
for p in range(len(sched)):
    save(f"sample_logits_pass{p}", dd_calls[p])
save("sample_perm", sperm, np.int32)
save("sample_probs", probs)
save("sample_codes", sc, np.int32)
print(f"sampled frame codes {sc.tolist()} perm {order}; penalty impl max|d| vs HF {pen_err:.1e}; "
      f"p(chosen) {[round(float(probs[k, int(sc[k])]), 3) for k in range(NCB)]}")

# 4. feedback embedding
with torch.no_grad():
    fb = model.model.get_audio_out_embeds(codes_argmax[None])[0]
    cbw = model.model.codebook_embedding.weight
    fb_ref = cbw[codes_argmax + torch.arange(NCB) * CBS].sum(0)
    fb_eos = model.model.get_audio_out_embeds(torch.full((1, NCB), EOS))[0]
print(f"feedback get_audio_out_embeds vs manual sum max|d| {maxdiff(fb, fb_ref):.1e}; "
      f"vs E2E fed slot {first_audio['slot']} {maxdiff(fb, fed[first_audio['slot']]):.1e}")
save("feedback_emb", fb)
save("feedback_eos_emb", fb_eos)

# 5. codec decode, stage by stage
N = codes.shape[1]
c = codes.long()[None]  # [1,12,N]
q = codec.quantizer
with torch.no_grad():
    idx = c.transpose(1, 2).unsqueeze(-1)
    digits = (idx // q.basis) % q.levels
    half = q.levels // 2
    vals = ((digits - half) / half).reshape(1, N, -1).float()
    save("fsq_digits", digits[0], np.int32)
    save("fsq_values", vals[0])
    lat = q.decode(c)  # [1,256,N]
    print(f"quantizer.decode vs project_out(fsq_values) max|d| {maxdiff(lat.mT, q.project_out(vals)):.1e}")
    save("q_project_out", lat[0].mT)
    emb = codec.from_quantizer(lat.mT)
    save("from_quantizer", emb[0])
    up = F.interpolate(emb.mT, N * codec.decoder.frame_stack, mode="nearest-exact").mT
    assert torch.equal(up, emb.repeat_interleave(codec.decoder.frame_stack, 1))
    save("upsampled", up[0])
    clfm = codec.decoder.lfm
    cact = {}
    ch = [layer.register_forward_hook(lambda m, i, o, n=n: cact.__setitem__(n, o.clone()))
          for n, layer in enumerate(clfm.layers)]
    ch.append(clfm.embedding_norm.register_forward_hook(lambda m, i, o: cact.__setitem__("norm", o.clone())))
    hs = clfm(inputs_embeds=up, use_cache=False).last_hidden_state
    for hk in ch:
        hk.remove()
    for n in range(len(clfm.layers)):
        save(f"codec_layer{n:02d}", cact[n][0])
    save("codec_final_norm", cact["norm"][0])
    lin = codec.decoder.lin(hs)
    save("codec_lin", lin[0])
    logmag, angle = torch.chunk(lin.mT.contiguous(), 2, 1)
    save("spec_logmag", logmag[0])
    save("spec_angle", angle[0])
    win = codec.decoder.istft.window
    print(f"istft window max|d| vs torch.hann_window(1280, periodic=True): "
          f"{maxdiff(win, torch.hann_window(1280)):.1e}; dtype {win.dtype}")
    save("istft_window", win)
    spec = torch.polar(logmag.float().exp(), angle.float())
    frames = torch.fft.irfft(spec, 1280, dim=1, norm="backward") * win[None, :, None]
    save("istft_frames", frames[0])
    audio, env = codec.decoder.istft(spec)
    save("ola_audio", audio[0])
    save("ola_envelope", env)
    trim = (1280 - 320) // 2
    wav = (audio[:, trim:-trim] / env[trim:-trim])[0]
    ref = codec.decode(c).audio_values[0]
    print(f"codec: N={N} frames -> {wav.numel()} samples; stagewise vs codec.decode max|d| {maxdiff(wav, ref):.1e}")
    # numpy re-implementation of the iSTFT (spec check)
    fr = np.fft.irfft(spec[0].numpy().astype(np.complex128), 1280, axis=0) * win.numpy()[:, None].astype(np.float64)
    T = fr.shape[1]
    ola, en = np.zeros((T - 1) * 320 + 1280), np.zeros((T - 1) * 320 + 1280)
    for j in range(T):
        ola[j * 320: j * 320 + 1280] += fr[:, j]
        en[j * 320: j * 320 + 1280] += win.numpy().astype(np.float64) ** 2
    wav_np = ola[trim:-trim] / en[trim:-trim]
    print(f"numpy iSTFT vs torch max|d| {np.abs(wav_np - ref.double().numpy()).max():.1e}; "
          f"interior envelope {en[2000]:.4f}, edge env[480] {en[480]:.4f}")
    save("wav", ref)
    pcm = np.clip(np.round(ref.numpy() * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(f"{out}/out.wav", "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(24000), w.writeframes(pcm.tobytes())

    # 6. streaming equivalence
    SC = get_class_from_dynamic_module("modeling_liquid_codec.LiquidCodecStreamingCache", snap)
    st = {}
    for chunk in (1, 4):
        cache, pieces = SC(codec.config), []
        for i in range(0, N, chunk):
            pieces.append(codec.decode(c[..., i:i + chunk], streaming_cache=cache,
                                       finalize=i + chunk >= N).audio_values[0])
        sw = torch.cat(pieces)
        st[f"cache_chunk{chunk}"] = dict(max_abs=maxdiff(sw, ref), bitwise=bool(torch.equal(sw, ref)),
                                         samples_per_chunk=[int(x.numel()) for x in pieces[:3]] + ["..."] + [
                                             int(pieces[-1].numel())])
    # cache-less window recompute: frame i decoded from codes[i-ctx .. i] only
    i = N - 1
    g0, g1 = 1920 * i, 1920 * i + 1440  # global trimmed samples finished once frame i is known (no look-ahead)
    win_res = {}
    for ctx in (0, 1, 2, 5, 10, 15, 19, 20, 21, 25):
        if ctx > i:
            continue
        j0 = i - ctx
        part = codec.decode(c[..., j0:i + 1]).audio_values[0]
        win_res[ctx] = maxdiff(part[g0 - 1920 * j0: g1 - 1920 * j0], ref[g0:g1])
    st["window_recompute_frame"] = i
    st["window_recompute_max_abs_by_ctx_frames"] = win_res
    st["rms_wav"] = float(ref.pow(2).mean().sqrt())
    with open(f"{out}/streaming.json", "w") as fh:
        json.dump(st, fh, indent=1)
    print("streaming:", json.dumps(st))
print("files:", len(os.listdir(out)))
