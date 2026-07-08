"""Validate a VibeVoice capture driver: load the model, install forward hooks on
every named module, run the driver, and report which of the previously-uncaptured
audio components actually fired. Run from repo root inside python_env."""
import sys, torch

MODEL_ID = "microsoft/VibeVoice-1.5B"


# ---- the candidate driver (will be copied into learned_drivers/ if it works) ----
def driver(model, sample_input=None):
    import torch

    # Resolve the inner VibeVoiceModel (holds the speech sub-stacks).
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
        # 1) acoustic tokenizer: full encode->sample->decode (fires encoder+decoder convs/norms)
        try:
            dt, dev = _p(inner.acoustic_tokenizer)
            audio = torch.randn(1, 1, L, dtype=dt, device=dev)
            inner.acoustic_tokenizer(audio)
        except Exception:
            pass
        # 2) semantic tokenizer: encode (fires semantic encoder)
        try:
            dt, dev = _p(inner.semantic_tokenizer)
            audio = torch.randn(1, 1, L, dtype=dt, device=dev)
            inner.semantic_tokenizer(audio)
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
        # 5) diffusion prediction head: (noisy[N,latent], timesteps[N], condition[N,hidden])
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


# ---- end driver ----

TARGETS = [
    "model.acoustic_tokenizer",
    "model.semantic_tokenizer",
    "model.acoustic_connector",
    "model.semantic_connector",
    "model.prediction_head",
]


def main():
    import importlib.util

    loader_path = "/tmp/tt_hw_planner_microsoft_VibeVoice-1.5B_1783465526/models/demos/vibevoice_1_5b/tests/pcc/_reference_loader.py"
    spec = importlib.util.spec_from_file_location("_vv_ref_loader", loader_path)
    rl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rl)
    print("loading model via tool's reference loader...", flush=True)
    model = rl.load_reference_model(MODEL_ID)
    model.eval()
    print("class:", type(model).__name__, flush=True)

    fired = set()
    handles = []
    for path, mod in model.named_modules():
        if not path:
            continue
        handles.append(mod.register_forward_hook(lambda m, a, o, p=path: fired.add(p)))

    driver(model)
    for h in handles:
        h.remove()

    print("\n=== target audio components fired? ===")
    for t in TARGETS:
        hit = any(f == t or f.startswith(t + ".") for f in fired)
        print(f"  {'FIRED ' if hit else 'MISS  '} {t}")
    print(f"\ntotal submodules fired: {len(fired)}")


if __name__ == "__main__":
    main()
