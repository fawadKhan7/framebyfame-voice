# framebyfame-voice

Turns a short text into narration with a free, open voice model (Qwen3-TTS).

1. Put the text in `scripts/<name>.json`: `speaker`, `direction`, `passages`.
2. The workflow makes one sound file per passage and saves them on the branch `out`.

On your own computer: `pip install qwen-tts soundfile`, then `python say.py scripts/<name>.json`.
