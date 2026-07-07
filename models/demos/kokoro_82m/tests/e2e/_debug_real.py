import os
import sys

import ttnn
from models.common.utility_functions import comp_pcc

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pcc"))
from _reference_loader import load_reference_model

from models.demos.kokoro_82m.tt import ops
from models.demos.kokoro_82m.tt import pipeline as P


def pcc(a, b, n):
    a = a.detach().float().reshape(-1)
    b = b.detach().float().reshape(-1)
    k = min(a.numel(), b.numel())
    v = comp_pcc(a[:k], b[:k], 0.9)[1]
    print(f"  {n}: pcc={v:.6f} lenA={a.numel()} lenB={b.numel()}")
    return v


m = load_reference_model("hexgrad/Kokoro-82M").float().eval()
P.determinize_reference(m)
input_ids, ref_s = P.build_input(m)
# hook the decoder to capture its real inputs during the golden forward
cap = {}


def hk(mod, args, out):
    cap["asr"], cap["F0"], cap["N"], cap["s"] = args[0], args[1], args[2], args[3]
    cap["audio"] = out


h = m.decoder.register_forward_hook(hk)
gold, gold_dur = P.hf_reference_tts(m, input_ids, ref_s)
h.remove()
print("golden audio len", gold.numel(), "decoder out", cap["audio"].shape)

dev = ttnn.open_device(device_id=0, l1_small_size=24576)
try:
    pipe = P.build_pipeline(dev, model=m)
    wav, pred_dur = P.run_tts(pipe, input_ids, ref_s)
    pcc(gold, wav, "FULL run_tts vs golden")
    # TT decode with the golden's captured F0/N/asr
    dss = ops.to_tt(dev, cap["s"])
    asr_tt = ops._const(dev, cap["asr"])
    F0_tt = ops._const(dev, cap["F0"])
    N_tt = ops._const(dev, cap["N"])
    wav2 = pipe._decode(asr_tt, F0_tt, N_tt, dss)
    pcc(gold, ttnn.to_torch(wav2), "TT decode(HF-captured F0/N/asr) vs golden")
finally:
    ttnn.close_device(dev)
