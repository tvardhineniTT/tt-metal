"""Learned capture driver for VibeVoiceForConditionalGeneration (microsoft/VibeVoice-1.5B).

VibeVoice is a TTS stack: a Qwen2.5 LM backbone + an acoustic VAE tokenizer, a
semantic tokenizer, two speech connectors, and a diffusion prediction head. Its
monolithic training-style ``forward`` requires a mutually-consistent set of speech
tensors + masks (``speech_tensors``/``speech_masks``/``acoustic_input_mask``/
``acoustic_loss_mask``/``speech_semantic_tensors``); the generic capture framework
can't synthesize those, so the audio components (acoustic/semantic tokenizers,
connectors, diffusion head) never fired and fell back to synthesized PCC inputs.

Instead of reconstructing that fragile forward, this driver exercises each audio
sub-stack DIRECTLY with correctly-shaped inputs derived from the config
(acoustic_vae_dim, semantic_vae_dim, decoder hidden, diffusion latent), so capture
records real IO tensors for every audio component. Each sub-stack call is isolated
in its own try/except so one failure never blocks the others.

Persisted as a learned driver (DATA, not framework code); loaded automatically by
``auto_capture_driver_onboard.load_learned_drivers``.
"""
from scripts.tt_hw_planner.capture_drivers import register_capture_driver


def driver(model, sample_input=None):
    import torch

    inner = getattr(model, "model", model)
    if not hasattr(inner, "acoustic_tokenizer"):
        inner = model

    def _p(mod):
        try:
            p = next(mod.parameters())
            return p.dtype, p.device
        except StopIteration:
            return torch.float32, torch.device("cpu")

    try:
        model.eval()
    except Exception:
        pass

    cfg = getattr(model, "config", None)
    ac_dim = getattr(cfg, "acoustic_vae_dim", 64) if cfg else 64
    se_dim = getattr(cfg, "semantic_vae_dim", 128) if cfg else 128
    try:
        hidden = cfg.decoder_config.hidden_size
    except Exception:
        hidden = 1536
    try:
        latent = cfg.diffusion_head_config.latent_size
    except Exception:
        latent = ac_dim

    # A few seconds of dummy waveform, [B, 1, L]; L a multiple of common tokenizer ratios.
    L = 3200 * 20

    with torch.no_grad():
        # 1) acoustic tokenizer: full encode -> sample -> decode (encoder + decoder convs/norms)
        try:
            dt, dev = _p(inner.acoustic_tokenizer)
            inner.acoustic_tokenizer(torch.randn(1, 1, L, dtype=dt, device=dev))
        except Exception:
            pass
        # 2) semantic tokenizer: encode (semantic encoder)
        try:
            dt, dev = _p(inner.semantic_tokenizer)
            inner.semantic_tokenizer(torch.randn(1, 1, L, dtype=dt, device=dev))
        except Exception:
            pass
        # 3) acoustic connector: [B, T, acoustic_vae_dim] -> hidden
        try:
            dt, dev = _p(inner.acoustic_connector)
            inner.acoustic_connector(torch.randn(1, 8, ac_dim, dtype=dt, device=dev))
        except Exception:
            pass
        # 4) semantic connector: [B, T, semantic_vae_dim] -> hidden
        try:
            dt, dev = _p(inner.semantic_connector)
            inner.semantic_connector(torch.randn(1, 8, se_dim, dtype=dt, device=dev))
        except Exception:
            pass
        # 5) diffusion prediction head: (noisy[N, latent], timesteps[N], condition[N, hidden])
        try:
            dt, dev = _p(inner.prediction_head)
            n = 8
            noisy = torch.randn(n, latent, dtype=dt, device=dev)
            t = torch.randint(0, 1000, (n,)).to(dtype=dt, device=dev)
            cond = torch.randn(n, hidden, dtype=dt, device=dev)
            inner.prediction_head(noisy, t, cond)
        except Exception:
            pass
    return None


@register_capture_driver(matcher=lambda m: type(m).__name__ in ("VibeVoiceForConditionalGeneration", "VibeVoiceModel"))
def _registered_driver(model, sample_input=None):
    try:
        driver(model)
    except Exception:
        pass
