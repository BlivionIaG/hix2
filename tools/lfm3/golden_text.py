"""Dump golden activations of the HF LFM3-Omni-2B backbone (text only, CPU, fp32).

Usage: python -I golden_text.py <snapshot_dir> <out_dir> [prompt]
Writes one .npy per array into <out_dir> (ids.npy int64, hNN.npy fp32 [T,H] hidden states,
logits_last.npy fp32), the layout `hix2 --test-lfm3 --golden-dir` reads. Used to gate the hix2 text backbone (PR 1).
"""
import os
import sys
import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

snap, out = sys.argv[1], sys.argv[2]
prompt = sys.argv[3] if len(sys.argv) > 3 else "The capital of France is"
tok = AutoTokenizer.from_pretrained(snap)
model = AutoModelForImageTextToText.from_pretrained(snap, trust_remote_code=True, dtype=torch.float32).eval()
msgs = [{"role": "user", "content": prompt}]
text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids
with torch.no_grad():
    o = model(input_ids=ids, output_hidden_states=True)
hs = [h[0].numpy() for h in o.hidden_states]
os.makedirs(out, exist_ok=True)
np.save(f"{out}/ids.npy", ids[0].numpy().astype(np.int64))
np.save(f"{out}/logits_last.npy", o.logits[0, -1].numpy().astype(np.float32))
for i, h in enumerate(hs):
    np.save(f"{out}/h{i:02d}.npy", h.astype(np.float32))
print("template:", repr(text))
print("ids:", ids.shape, "layers saved:", len(hs), "argmax:", int(o.logits[0, -1].argmax()),
      repr(tok.decode(o.logits[0, -1].argmax())))
