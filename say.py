"""python say.py scripts/<film>.json [take]  ->  out/<film>/<passage>_<take>.wav
One narrator (Qwen3-TTS, free and open), one direction, long passages, so the tone stays the same. Each passage that is already there is skipped."""
import json, os, sys, time
import numpy as np, soundfile as sf, torch
from qwen_tts import Qwen3TTSModel

path, take = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0
film = os.path.splitext(os.path.basename(path))[0]; J = json.load(open(path)); os.makedirs(f"out/{film}", exist_ok=True)
torch.set_num_threads(os.cpu_count() or 2)
m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", device_map="cpu", dtype=torch.float32)
for p, text in enumerate(J["passages"]):
    f = f"out/{film}/{p}_{take}.wav"
    if os.path.exists(f): continue
    t0 = time.time(); torch.manual_seed(11 + 20 * take)
    w, sr = m.generate_custom_voice(text=text, language="English", speaker=J["speaker"], instruct=J["direction"], max_new_tokens=520)
    sf.write(f, np.asarray(w[0]), sr); print(p, round(len(w[0]) / sr, 1), "s of speech in", round(time.time() - t0), "s", flush=True)
