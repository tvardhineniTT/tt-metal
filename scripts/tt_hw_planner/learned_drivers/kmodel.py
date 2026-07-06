"""Capture driver for Kokoro's ``KModel`` (hexgrad/Kokoro-82M).

``KModel`` is a StyleTTS2 + ISTFTNet TTS module. Its ``forward(phonemes: str,
ref_s)`` takes a phoneme *string* (requiring the misaki G2P stack) and its
generic ``forward(pixel_values=...)`` / introspected-forward paths fail, so the
generic capture framework can only fire a handful of submodules.

``forward_with_tokens(input_ids, ref_s, speed)`` runs the exact same end-to-end
graph (text BERT -> prosody/duration predictor -> text encoder -> ISTFTNet
decoder) but takes an integer token tensor directly — no phonemizer needed. We
drive that with a small random-but-valid token sequence and a ``[1, 256]`` style
reference vector, which fires every component (bert, bert_encoder, predictor,
text_encoder, decoder) so capture records real IO tensors for per-component PCC.

Persisted as a learned driver (DATA, not framework code) so the generic capture
modules stay model-agnostic; loaded automatically by
``auto_capture_driver_onboard.load_learned_drivers``.
"""
from scripts.tt_hw_planner.capture_drivers import register_capture_driver


def driver(model, sample_input=None):
    import torch

    try:
        # Vocab size: derive from the model's own vocab map when present
        # (Kokoro config ships `n_token = 178`), else fall back.
        vocab = getattr(model, "vocab", None)
        if isinstance(vocab, dict) and vocab:
            n_token = max(int(v) for v in vocab.values()) + 1
        else:
            n_token = 178

        seq_len = 16
        ids = torch.randint(1, max(2, n_token), (seq_len,), dtype=torch.long).tolist()
        # forward() frames the sequence with leading/trailing 0; mirror that.
        input_ids = torch.LongTensor([[0, *ids, 0]])
        # ref_s is a [1, 2*style_dim] style vector: [:, :128] -> decoder,
        # [:, 128:] -> prosody predictor (style_dim = 128).
        ref_s = torch.randn(1, 256)

        try:
            model.eval()
        except Exception:
            pass

        with torch.no_grad():
            if hasattr(model, "forward_with_tokens"):
                model.forward_with_tokens(input_ids, ref_s, 1)
            else:
                model(input_ids, ref_s)
    except Exception:
        # Drivers must never raise; capture falls back to synthetic inputs.
        pass


@register_capture_driver(matcher=lambda m: type(m).__name__ == "KModel")
def _registered_driver(model, sample_input=None):
    driver(model)
