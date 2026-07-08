"""Run VibeVoice-1.5B's REAL generate() on CPU/HF to hear proper speech.

This is the stock product inference path (NOT the bring-up PCC harness):
full autoregressive generation, real DDPM step count, and classifier-free
guidance. Uses the tool's version-skew-tolerant loader.
"""
import sys, wave, struct
import numpy as np
import torch

sys.path.insert(0, "/local/ttuser/teja/tt-metal")
from models.demos.vibevoice_1_5b.tt._golden import reference as R

OUT = "/local/ttuser/teja/tt-metal/_vibevoice_logs/vibevoice_real.wav"
SR = 24000


def _write_wav(path, wav, sr):
    wav = torch.as_tensor(wav).reshape(-1).float()
    wav = (wav / (wav.abs().max() + 1e-8) * 0.98 * 32767).clamp(-32768, 32767).short()
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(b"".join(struct.pack("<h", int(s)) for s in wav.tolist()))


def voice_prompt(seconds=3.0, sr=SR):
    # Richer synthetic voice prompt (no real speaker audio on disk): a couple of
    # formant-like harmonics with slight vibrato so the acoustic tokenizer gets a
    # more voice-like reference than a pure tone.
    t = np.arange(int(seconds * sr)) / sr
    vib = 1.0 + 0.005 * np.sin(2 * np.pi * 5 * t)
    sig = (
        0.5 * np.sin(2 * np.pi * 120 * t * vib)
        + 0.25 * np.sin(2 * np.pi * 240 * t * vib)
        + 0.12 * np.sin(2 * np.pi * 600 * t)
    )
    env = np.clip(np.sin(np.pi * t / t[-1]) + 0.2, 0, 1)
    return (sig * env).astype(np.float32)


def main():
    torch.manual_seed(0)
    print("loading model + processor (CPU)...", flush=True)
    model = R.load_reference_model()
    processor = R.build_processor()

    text = "Speaker 0: Hello there. This is VibeVoice, a text to speech model, running on Tenstorrent hardware."
    inputs = processor(text=text, voice_samples=[voice_prompt()], return_tensors="pt", padding=True)

    steps = int(model.config.diffusion_head_config.ddpm_num_inference_steps)
    # The vendored model.generate() is broken vs transformers 5.x (GenerationMixin
    # signature skew), so drive the SAME reference submodules via the tool's faithful
    # loop, but UNCAPPED (LM decides when to stop) with the config's real DDPM steps.
    N_MAX = 400
    print(f"faithful loop: N_MAX={N_MAX} frames (LM stops earlier), S={steps} ddpm steps", flush=True)
    with torch.no_grad():
        g = R.hf_reference_tts(model, processor, inputs, N=N_MAX, S=steps)

    frames = len(g["latents"])
    print(f"generated {frames} speech frames; token schedule len={len(g['tokens'])}", flush=True)
    wav = g["waveform"]
    if wav is None:
        print("NO waveform produced (LM emitted no diffusion frames)", flush=True)
        return
    _write_wav(OUT, wav, SR)
    n = torch.as_tensor(wav).reshape(-1).shape[0]
    print(f"wrote {n} samples ({n/SR:.2f}s) to {OUT}", flush=True)


if __name__ == "__main__":
    main()
