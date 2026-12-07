import sys, os, json, numpy as np, torch, subprocess
from PIL import Image
import io
out = sys.argv[2]; os.makedirs(out, exist_ok=True)
snap = os.popen("ls -d ~/.cache/huggingface/hub/models--LiquidAI--LFM3-Omni-2B/snapshots/*/").read().strip()
from transformers import AutoProcessor, AutoModelForImageTextToText, AutoModel
proc = AutoProcessor.from_pretrained(snap, trust_remote_code=True)
mov = sys.argv[1]; fps = float(sys.argv[3])
# frames: split the MJPEG track by SOI/EOI from the .mjpeg sibling
raw = open(sys.argv[4],'rb').read()
frames=[]; pos=0
while True:
    s=raw.find(b'\xff\xd8',pos)
    if s<0: break
    e=raw.find(b'\xff\xd9',s+2)
    frames.append(np.array(Image.open(io.BytesIO(raw[s:e+2])).convert('RGB'))); pos=e+2
video = np.stack(frames)  # T,H,W,3
print("frames", video.shape)
from transformers.video_utils import VideoMetadata
meta = VideoMetadata(total_num_frames=len(frames), fps=fps, frames_indices=list(range(len(frames))), duration=len(frames)/fps)
import wave
wav = None
if len(sys.argv) > 5:
    w = wave.open(sys.argv[5]); wav = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32)/32768.0
msgs=[{"role":"user","content":[{"type":"video"}]+([{"type":"audio"}] if wav is not None else [])+[{"type":"text","text":"What is said in this video, and what does the red square do?"}]}]
text = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
print(repr(text))
kw = dict(text=text, videos=[video], video_metadata=[meta], return_tensors="pt")
if wav is not None:
    kw["audio"]=[wav]; kw["videos_kwargs"]={"use_audio_in_video": True}
try:
    inp = proc(**kw)
except TypeError as e:
    print("retry", e); kw.pop("videos_kwargs",None); kw["use_audio_in_video"]=True; inp = proc(**kw)
ids = inp["input_ids"][0].tolist()
print("n_ids", len(ids), list(inp.keys()))
np.save(f"{out}/input_ids.npy", np.array(ids, dtype=np.int32))
import re
d=proc.tokenizer.decode(ids)
d=re.sub(r"(<\|video\|>)+", lambda m: "<video x%d>"%(len(m.group(0))//9), d)
d=re.sub(r"(<\|audio\|>)+", lambda m: "<audio x%d>"%(len(m.group(0))//9), d)
print(d)
np.save(f"{out}/pixel_values_videos.npy", inp["pixel_values_videos"].numpy())
np.save(f"{out}/video_grid_thw.npy", inp["video_grid_thw"].numpy())
n=len(frames); num=int(inp["video_grid_thw"][0][0])*2
idx=np.linspace(0,n-1,num).round().astype(int)
np.save(f"{out}/src_frames_u8.npy", video[idx]); np.save(f"{out}/src_hw.npy", np.array(video.shape[1:3],dtype=np.int64)); print("sampled", idx.tolist())
print("grid", inp["video_grid_thw"], "pixels", inp["pixel_values_videos"].shape)
if "input_features" in inp: print("audio feats", inp["input_features"].shape)
model = AutoModel.from_pretrained(snap, trust_remote_code=True, dtype=torch.float32).eval()
with torch.no_grad():
    vf = model.get_video_features(inp["pixel_values_videos"].float(), inp["video_grid_thw"])
vf = vf if torch.is_tensor(vf) else torch.cat(list(vf)) if isinstance(vf,(list,tuple)) else vf.pooler_output
np.save(f"{out}/video_embed.npy", vf.float().numpy()); print("video_embed", vf.shape)
