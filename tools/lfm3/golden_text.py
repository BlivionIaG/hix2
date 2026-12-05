"""Dump golden activations of the HF LFM3-Omni-2B backbone (text only, CPU, fp32).

Usage: python -I golden_text.py <snapshot_dir> <out.npz> [prompt]
Saves token ids, per-layer hidden states (after each block), final normed hidden state
and last-position logits. Used to gate the hix2 text backbone (PR 1).
"""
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
np.savez(out, ids=ids[0].numpy(), logits_last=o.logits[0, -1].numpy(),
         **{f"h{i:02d}": h for i, h in enumerate(hs)})
print("template:", repr(text))
print("ids:", ids.shape, "layers saved:", len(hs), "argmax:", int(o.logits[0, -1].argmax()),
      repr(tok.decode(o.logits[0, -1].argmax())))
