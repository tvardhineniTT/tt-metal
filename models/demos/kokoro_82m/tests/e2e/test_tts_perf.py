# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Perf test for the Kokoro-82M 'tts' TTNN pipeline.

Builds + runs the SAME shared pipeline the demo (demo/demo_tts.py) drives —
P.build_pipeline / P.run_tts — entirely IN-PROCESS so tracy can profile every
device op. Perf only: no PCC / correctness assertions.
"""
from __future__ import annotations

import os
import sys
import time

import ttnn
from models.demos.kokoro_82m.tt import pipeline as P

PERF_MAX_NEW_TOKENS = int(os.environ.get("TT_PERF_MAX_NEW_TOKENS", "4"))
PERF_FLUSH_EVERY = int(os.environ.get("TT_PERF_FLUSH_EVERY", "32"))
# perf-only depth cap: profile a few blocks so a deep model's marker stream (x mesh chips) does not
# overflow / bloat the profiler; pipelines that read TT_PERF_LAYERS honor it, others ignore it. This
# is set in-process here so ONLY the perf run is capped (the correctness/e2e gate runs the full model).
os.environ.setdefault("TT_PERF_LAYERS", "2")

# CAP THE INPUT SIZE SMALL: a short phoneme string keeps every profiled forward dispatch-dense but
# fast. Do NOT use P.DEFAULT_PHONEMES / any production max-seq string — under tracy a large forward
# stalls host sync for minutes. Env-overridable, small default.
PERF_PHONEMES = os.environ.get("TT_PERF_PHONEMES", "kˈOkəɹO")
PERF_VOICE = os.environ.get("TT_PERF_VOICE", "af_heart")
PERF_SPEED = float(os.environ.get("TT_PERF_SPEED", "1.0"))

_PERF_TRACE = os.environ.get("TT_PERF_TRACE", "1") == "1"
# The demo SELF-OPENS a single device via ttnn.open_device(device_id=0, l1_small_size=24576),
# so the test self-opens the SAME way (no pytest device fixture) and closes it in a finally.
_DEV_PARAMS = {"l1_small_size": 24576}
if _PERF_TRACE:
    _DEV_PARAMS["trace_region_size"] = int(os.environ.get("TT_PERF_TRACE_REGION", "23887872"))
    _DEV_PARAMS["num_command_queues"] = int(os.environ.get("TT_PERF_NUM_CQ", "2"))


def _load_reference_model():
    # lift the demo's reference-model loader (tests/pcc/_reference_loader.py)
    _pcc = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "tests", "pcc")
    if _pcc not in sys.path:
        sys.path.insert(0, _pcc)
    from _reference_loader import load_reference_model

    return load_reference_model("hexgrad/Kokoro-82M").float().eval()


def test_tts_perf():
    model = _load_reference_model()
    input_ids, ref_s = P.build_input(model, phonemes=PERF_PHONEMES, voice=PERF_VOICE)

    device = ttnn.open_device(device_id=0, **_DEV_PARAMS)

    # drain the device profiler every PERF_FLUSH_EVERY ops. MODEL-AGNOSTIC: wrap EVERY ttnn
    # operation (type 'FastOperation') across ttnn + its op submodules, so the flush counter
    # tracks TOTAL device dispatch for ANY op mix. A curated op list under-counts (sdpa/eltwise/
    # transpose/reduction slip through) and the 12000-marker buffer overflows on some device,
    # dropping ops -> non-reproducible device_ms. Wrapping by TYPE never misses an op.
    counter = [0]
    _orig = []

    def _draining(fn):
        def inner(*a, **k):
            r = fn(*a, **k)
            counter[0] += 1
            if PERF_FLUSH_EVERY and counter[0] % PERF_FLUSH_EVERY == 0:
                try:
                    ttnn.ReadDeviceProfiler(device)
                except Exception:
                    pass
            return r

        return inner

    _mods = [ttnn] + [getattr(ttnn, _m, None) for _m in ("transformer", "experimental")]
    for _mod in [_m for _m in _mods if _m is not None]:
        for _n in dir(_mod):
            _op = getattr(_mod, _n, None)
            if type(_op).__name__ == "FastOperation":  # every dispatched ttnn op, by type
                _orig.append((_mod, _n, _op))
                setattr(_mod, _n, _draining(_op))

    out = None
    _fw0 = time.monotonic()
    try:
        # BOUNDED: run_tts is a single end-to-end forward (no autoregressive decode loop), so one
        # forward over the small capped input is the representative dispatch-dense pass.
        pipe = P.build_pipeline(device, model=model)
        wav, pred_dur = P.run_tts(pipe, input_ids, ref_s, speed=PERF_SPEED)
        out = wav
        try:
            ttnn.ReadDeviceProfiler(device)
        except Exception:
            pass
    finally:
        for _mod, _n, _f in _orig:
            setattr(_mod, _n, _f)
        try:
            ttnn.close_device(device)
        except Exception:
            pass
    print("FORWARD_WALL_MS=%.4f" % ((time.monotonic() - _fw0) * 1000.0))
    assert out is not None  # perf only — NO PCC

    if _PERF_TRACE:
        dev = None
        try:
            from models.experimental.perf_automation.agent.perf_adapter import PipelineStageAdapter
            from models.experimental.perf_automation.agent.trace_replay import measure_adapter

            dev = ttnn.open_device(device_id=0, **_DEV_PARAMS)

            def _build_for_perf(_d):
                from models.demos.kokoro_82m.tt.pipeline import build_pipeline

                return build_pipeline(_d, model=model)

            _prompt_ids = input_ids
            # Stage adapter profiles WHATEVER emit-e2e emitted: every PIPELINE_STAGES entry gets
            # traced (+2CQ where the stage stages its inputs). Falls back to the single decode
            # contract for pipelines that expose only decode_step.
            _adapter = PipelineStageAdapter(_build_for_perf, _prompt_ids, batch=1)
            measure_adapter(_adapter, dev, mode="auto")
        except Exception as _te:  # noqa: BLE001
            print("TRACE_REPLAY_SKIPPED=%r" % (_te,), flush=True)
        finally:
            if dev is not None:
                try:
                    ttnn.close_device(dev)
                except Exception:
                    pass
