# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Build an editable dark/purple slide deck of the VibeVoice-1.5B tt_hw_planner experience.

Each content slide = left narrative column + a right 'terminal' card showing the REAL tool log
snippet for that stage. Colors: near-black bg, purple highlights, white/gray text, green log accents.
"""
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

# palette
BG = RGBColor(0x12, 0x12, 0x1A)
CARD = RGBColor(0x1D, 0x1D, 0x2A)
CARD_EDGE = RGBColor(0x33, 0x33, 0x44)
PURPLE = RGBColor(0xA8, 0x7C, 0xFF)
PURPLE_DK = RGBColor(0x7C, 0x53, 0xD6)
WHITE = RGBColor(0xF2, 0xF2, 0xF6)
GRAY = RGBColor(0x9A, 0x9A, 0xAD)
GREEN = RGBColor(0x5A, 0xD1, 0x8B)
AMBER = RGBColor(0xE0, 0xA5, 0x4B)
MONO = "Consolas"
SANS = "Calibri"

EMU = 914400
SW, SH = 13.333, 7.5

prs = Presentation()
prs.slide_width = Emu(int(SW * EMU))
prs.slide_height = Emu(int(SH * EMU))
BLANK = prs.slide_layouts[6]


def _bg(slide):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = BG


def _rect(slide, x, y, w, h, fill, line=None, line_w=1.0, radius=None):
    shp = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
        Inches(x),
        Inches(y),
        Inches(w),
        Inches(h),
    )
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(line_w)
    shp.shadow.inherit = False
    if radius:
        try:
            shp.adjustments[0] = radius
        except Exception:
            pass
    return shp


def _text(
    slide,
    x,
    y,
    w,
    h,
    runs,
    size=16,
    font=SANS,
    color=WHITE,
    bold=False,
    align=PP_ALIGN.LEFT,
    anchor=MSO_ANCHOR.TOP,
    line_spacing=1.0,
    space_after=4,
):
    """runs: str, or list of paragraphs; each paragraph = list of (text, color, bold) tuples."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    if isinstance(runs, str):
        runs = [[(runs, color, bold)]]
    for i, para in enumerate(runs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        p.space_after = Pt(space_after)
        p.space_before = Pt(0)
        if isinstance(para, str):
            para = [(para, color, bold)]
        for txt, c, b in para:
            r = p.add_run()
            r.text = txt
            r.font.size = Pt(size)
            r.font.name = font
            r.font.bold = b
            r.font.color.rgb = c
    return tb


def _title(slide, text, kicker=None):
    if kicker:
        _text(slide, 0.62, 0.42, 11, 0.4, [[(kicker, PURPLE, True)]], size=13, bold=True)
    _text(slide, 0.6, 0.72, 12.1, 0.9, [[(text, WHITE, True)]], size=30, bold=True)
    _rect(slide, 0.64, 1.52, 1.5, 0.06, PURPLE)


def _logcard(slide, title, lines, x=7.35, y=1.9, w=5.35, h=4.8):
    _rect(slide, x, y, w, h, CARD, line=CARD_EDGE, line_w=1.0, radius=0.04)
    # header dots
    for i, c in enumerate((RGBColor(0xE0, 0x6C, 0x75), RGBColor(0xE0, 0xB0, 0x4B), RGBColor(0x5A, 0xD1, 0x8B))):
        d = slide.shapes.add_shape(
            MSO_SHAPE.OVAL, Inches(x + 0.22 + i * 0.26), Inches(y + 0.2), Inches(0.14), Inches(0.14)
        )
        d.fill.solid()
        d.fill.fore_color.rgb = c
        d.line.fill.background()
        d.shadow.inherit = False
    _text(slide, x + 1.2, y + 0.13, w - 1.3, 0.3, [[(title, GRAY, False)]], size=11, font=MONO, color=GRAY)
    # each entry authored as [[...tuples...]] -> unwrap one level to a paragraph (list of tuples)
    flat = [ln[0] if (isinstance(ln, list) and len(ln) == 1 and isinstance(ln[0], list)) else ln for ln in lines]
    _text(slide, x + 0.28, y + 0.55, w - 0.5, h - 0.7, flat, size=11.2, font=MONO, line_spacing=1.12, space_after=2)


def _bullets(slide, items, x=0.62, y=1.9, w=6.35, h=4.9, size=15):
    paras = []
    for it in items:
        if isinstance(it, tuple):  # (marker_color, runs)
            mc, runs = it
            paras.append([(("•  "), mc, True)] + runs)
        else:
            paras.append(it)
    _text(slide, x, y, w, h, paras, size=size, line_spacing=1.08, space_after=9)


def new_slide(kicker, title):
    s = prs.slides.add_slide(BLANK)
    _bg(s)
    _title(s, title, kicker)
    return s


# ─────────────────────────────────────────────────────────────── slide 1: title
s = prs.slides.add_slide(BLANK)
_bg(s)
_rect(s, 0, 0, SW, 0.14, PURPLE)
_rect(s, 0, SH - 0.14, SW, 0.14, PURPLE_DK)
_text(s, 0.9, 2.35, 11.5, 1.2, [[("VibeVoice-1.5B on Tenstorrent", WHITE, True)]], size=44, bold=True)
_text(
    s,
    0.92,
    3.5,
    11.5,
    0.7,
    [
        [
            ("Bring-up & optimization experience with the ", GRAY, False),
            ("tt_hw_planner", PURPLE, True),
            (" tool", GRAY, False),
        ]
    ],
    size=20,
)
_text(
    s,
    0.92,
    4.35,
    11.5,
    0.6,
    [
        [
            (
                "Text-to-speech  ·  single P150 Blackhole  ·  100% native TTNN  ·  e2e PCC 0.9998  ·  ~real-time (RTF ≈ 1.0)",
                PURPLE,
                True,
            )
        ]
    ],
    size=14,
    bold=True,
)
_text(
    s,
    0.92,
    6.4,
    11,
    0.5,
    [[("Qwen2.5-1.5B LM backbone  +  acoustic/semantic tokenizers  +  diffusion speech head", GRAY, False)]],
    size=13,
)

# ─────────────────────────────────────────────────────── slide 2: model & hardware
s = new_slide("CONTEXT", "The model & why a single P150")
_bullets(
    s,
    [
        (
            PURPLE,
            [
                ("Model:  ", WHITE, True),
                ("microsoft/VibeVoice-1.5B", GRAY, False),
                (" — a text-to-speech model, ~2.7B params.", GRAY, False),
            ],
        ),
        (
            PURPLE,
            [
                ("Architecture:  ", WHITE, True),
                (
                    "Qwen2.5-1.5B language-model backbone + acoustic/semantic tokenizers + an iterative diffusion speech head.",
                    GRAY,
                    False,
                ),
            ],
        ),
        (
            PURPLE,
            [
                ("Non-standard:  ", WHITE, True),
                ("doesn't even load via plain AutoModel — the tool still planned, ported and graded it.", GRAY, False),
            ],
        ),
        (
            PURPLE,
            [
                ("Hardware:  ", WHITE, True),
                ("one ", GRAY, False),
                ("P150 Blackhole", WHITE, True),
                (" chip. The tool's fit-check sized it and confirmed one chip is comfortable.", GRAY, False),
            ],
        ),
        (
            PURPLE,
            [
                ("Template:  ", WHITE, True),
                ("scaffolded from the XTTS-v2 TTS demo, reusing existing Qwen LM building blocks.", GRAY, False),
            ],
        ),
    ],
    size=15.5,
)
_logcard(
    s,
    "tt_hw_planner  plan",
    [
        [[("Step 1/6  Static analysis (plan + compat)", GRAY, False)]],
        [[("", WHITE, False)]],
        [[("device       need   usable   free   verdict", GRAY, False)]],
        [[("P150 bf16    2.35G  28.60G  26.25G ", WHITE, False), ("FITS", GREEN, True)]],
        [[("", WHITE, False)]],
        [[("Component classification:", GRAY, False)]],
        [[("  6 REUSE   0 ADAPT   ", WHITE, False), ("19 NEW", PURPLE, True), ("  (25)", WHITE, False)]],
        [[("", WHITE, False)]],
        [[("REUSE -> existing tt modules:", GRAY, False)]],
        [[("  qwen2_attention  -> attention.py", WHITE, False)]],
        [[("  qwen2_m_l_p       -> mlp.py", WHITE, False)]],
        [[("  qwen2_rmsnorm/rope-> common/*", WHITE, False)]],
        [[("", WHITE, False)]],
        [[("flagged risks: Conv1d family,", AMBER, False)]],
        [[("iterative diffusion head", AMBER, False)]],
    ],
    h=4.9,
)

# ─────────────────────────────────────────────────────── slide 3: bring-up
s = new_slide("STAGE 1 — auto-up + promote", "Autonomous, component-by-component bring-up")
_bullets(
    s,
    [
        (
            PURPLE,
            [
                ("The tool ported the model ", WHITE, True),
                ("one component at a time", WHITE, True),
                (", compiling each on the P150 and verifying it vs HuggingFace at ", GRAY, False),
                ("PCC ≥ 0.99", PURPLE, True),
                (" before graduating it.", GRAY, False),
            ],
        ),
        (
            PURPLE,
            [
                ("Fully autonomous", WHITE, True),
                (
                    " — an agent writes the TTNN port, tests on device, and moves on. No manual coding in this stage.",
                    GRAY,
                    False,
                ),
            ],
        ),
        (
            PURPLE,
            [
                ("Resumable:  ", WHITE, True),
                ("promote", PURPLE, True),
                (" skips everything already graduated and finishes the rest — the audio side cleared in ", GRAY, False),
                ("one round, zero wedges.", WHITE, True),
            ],
        ),
        (
            PURPLE,
            [
                ("Result:  ", WHITE, True),
                ("25/25 components on device (100%), 0 on CPU, 0 kernels missing", GREEN, True),
                (".", GRAY, False),
            ],
        ),
        (PURPLE, [("Both flagged-risky parts (Conv1d family, diffusion head) graduated cleanly.", GRAY, False)]),
    ],
    size=15,
)
_logcard(
    s,
    "graduation log (live)",
    [
        [[("| module               | grad  | left |", GRAY, False)]],
        [[("| block1_d             | ", WHITE, False), ("1/25", GREEN, False), ("  | 24 |", WHITE, False)]],
        [[("| convlayer            | ", WHITE, False), ("2/25", GREEN, False), ("  | 23 |", WHITE, False)]],
        [[("| ...                  |       |    |", GRAY, False)]],
        [[("| qwen2_decoder_layer  | ", WHITE, False), ("9/25", GREEN, False), ("  | 16 |", WHITE, False)]],
        [[("| qwen2_model          | ", WHITE, False), ("10/25", GREEN, False), (" | 15 |", WHITE, False)]],
        [[("| s_conv1d             | ", WHITE, False), ("11/25", GREEN, False), (" | 14 |", WHITE, False)]],
        [[("| speech_connector     | ", WHITE, False), ("13/25", GREEN, False), (" | 12 |", WHITE, False)]],
        [[("| vibe_voice_diffusion | ", WHITE, False), ("18/25", GREEN, False), (" |  7 |", WHITE, False)]],
        [[("| ..._semantic_tok     | ", WHITE, False), ("19/25", GREEN, False), (" |  6 |", WHITE, False)]],
        [[("", WHITE, False)]],
        [[("BRING-UP DONE  graduated=19", PURPLE, True)]],
        [[("compute split: ", GRAY, False), ("25/25 on device", GREEN, True)]],
        [[("on CPU: 0   kernel-missing: 0", GREEN, False)]],
    ],
    h=4.9,
)

# ─────────────────────────────────────────────────────── slide 4: emit-e2e
s = new_slide("STAGE 2 — emit-e2e", "Assemble the pipeline & independently grade it")
_bullets(
    s,
    [
        (
            PURPLE,
            [
                (
                    "A builder agent wired the 19 graduated components into the full TTS pipeline, then a fix-loop graded it end-to-end.",
                    GRAY,
                    False,
                )
            ],
        ),
        (PURPLE, [("Gate 1 — native TTNN:  ", WHITE, True), ("no torch/CPU fallback  ✔", GREEN, True)]),
        (PURPLE, [("Gate 2 — coverage:  ", WHITE, True), ("all 19 modules invoked  ✔", GREEN, True)]),
        (PURPLE, [("Gate 3 — correctness:  ", WHITE, True), ("end-to-end PCC 0.9998 vs HF golden  ✔", GREEN, True)]),
        (
            PURPLE,
            [
                ("Proof it's really on device:  ", WHITE, True),
                ("host-op selftest reports ", GRAY, False),
                ("0 host aten ops", GREEN, True),
                (".", GRAY, False),
            ],
        ),
        (
            PURPLE,
            [
                ("The tool also validated trace+2CQ ", WHITE, True),
                ("per-stage", WHITE, True),
                (
                    " (prefill/decode/diffusion captured host-free at PCC 1.0) — but the live loop still ran eagerly. That gap set up the next stage.",
                    GRAY,
                    False,
                ),
            ],
        ),
    ],
    size=14,
)
_logcard(
    s,
    "emit-e2e  grade",
    [
        [[("builder finished (exit 0)", WHITE, False)]],
        [[("cc engine: rounds=1 can_stop=True", WHITE, False)]],
        [[("", WHITE, False)]],
        [[("Gate 1 native ttnn ......... ", GRAY, False), ("PASS", GREEN, True)]],
        [[("Gate 2 19/19 invoked ....... ", GRAY, False), ("PASS", GREEN, True)]],
        [[("Gate 3 e2e PCC = ", GRAY, False), ("0.9998", GREEN, True)]],
        [[("", WHITE, False)]],
        [[("host-op selftest:", GRAY, False)]],
        [[("  on_device=True", WHITE, False)]],
        [[("  ", WHITE, False), ("0 host aten ops", GREEN, True)]],
        [[("", WHITE, False)]],
        [[("trace self-test (per stage):", GRAY, False)]],
        [[("  prefill/decode/diffusion", WHITE, False)]],
        [[("  host-free  trace PCC ", GRAY, False), ("1.0", GREEN, True)]],
    ],
    h=4.9,
)

# ─────────────────────────────────────────────────────── slide 5: optimize
s = new_slide("STAGE 3 — optimize  (tool + structural)", "A tool + engineering partnership")
_bullets(
    s,
    [
        (
            PURPLE,
            [
                ("Per-op ladder:  ", WHITE, True),
                ("the optimizer tunes each hot op by climbing levers — ", GRAY, False),
                ("core-grid → dtype (precision) → custom kernels (tt-lang / C++)", WHITE, True),
                (" — keeping only changes that beat baseline with correctness preserved.", GRAY, False),
            ],
        ),
        (PURPLE, [("Tool wins committed:", WHITE, True)]),
        (
            GREEN,
            [
                ("native ttnn.rms_norm", WHITE, True),
                (" (fused norm, all 28 LM layers)  ·  ", GRAY, False),
                ("fused KV-write C++ kernel", WHITE, True),
                ("  →  +7.8% op-level", GRAY, False),
            ],
        ),
        (
            PURPLE,
            [
                ("Tool then flagged the rest as ", WHITE, True),
                ("structural / irreducible", AMBER, True),
                (" (host-dispatch idle + conv layout-churn) — not fixable by per-op knobs.", GRAY, False),
            ],
        ),
        (
            PURPLE,
            [
                ("We did the structural rewrite it pointed to (PCC-gated):", WHITE, True),
                (" fixed-capacity KV-cache  ·  trace+2CQ folded into run().", GRAY, False),
            ],
        ),
        (GREEN, [("Combined result:  RTF 2.22 → ~1.0  (≈2×, into real-time), PCC held 0.9998.", GREEN, True)]),
    ],
    size=13.5,
    y=1.8,
    h=4.7,
)
_text(
    s,
    0.62,
    6.66,
    6.5,
    0.6,
    [
        [
            (
                "Reference (VibeVoice-1.5B): RTF ≈ 0.5 on H200 (fp16, default steps), 0.74 on M2 Max (INT4, S=10).",
                GRAY,
                False,
            )
        ]
    ],
    size=10.5,
    color=GRAY,
)
_logcard(
    s,
    "optimize  attempts",
    [
        [[("baseline 336 ms  (roofline 261)", GRAY, False)]],
        [[("eltwise 35% datamove 33% mm 28%", GRAY, False)]],
        [[("", WHITE, False)]],
        [[("op                lever  result", GRAY, False)]],
        [[("Reduce->rms_norm   cpp   ", WHITE, False), ("win", GREEN, True)]],
        [[("BinaryNg KV-write  cpp   ", WHITE, False), ("win", GREEN, True)]],
        [[("Matmul x4          cpp   ", WHITE, False), ("no gain", GRAY, False)]],
        [[("Tilize/Slice x4    host  ", WHITE, False), ("no gain", GRAY, False)]],
        [[("LayerNorm          host  ", WHITE, False), ("no gain", GRAY, False)]],
        [[("", WHITE, False)]],
        [[("+7.8% op-level, 2 wins", GREEN, False)]],
        [[("remaining = ", GRAY, False), ("structural", AMBER, True)]],
        [[("(host-dispatch, eager loop)", GRAY, False)]],
        [[("", WHITE, False)]],
        [[("-> trace+2CQ: ", GRAY, False), ("RTF 2.22->1.0", GREEN, True)]],
    ],
    h=5.0,
)

# ─────────────────────────────────────────────────────── slide 6: demo/verify
s = new_slide("STAGE 4 — demo & verification", "Real output + verified performance")
_bullets(
    s,
    [
        (
            PURPLE,
            [
                ("Working demo:  ", WHITE, True),
                (
                    "text + voice → 24 kHz speech, generated end-to-end on the P150 by the 19 native TTNN stubs.",
                    GRAY,
                    False,
                ),
            ],
        ),
        (
            PURPLE,
            [
                ("Real output verified:  ", WHITE, True),
                (
                    "5.20 s utterance (124,800 samples); the traced+2CQ path writes the exact customer bytes to a .wav.",
                    GRAY,
                    False,
                ),
            ],
        ),
        (
            PURPLE,
            [
                ("Correctness gate re-run green:  ", WHITE, True),
                ("test_e2e_tts_traced — 19/19 stubs, PCC 0.9998.", GREEN, True),
            ],
        ),
        (
            PURPLE,
            [
                ("Performance verified:  ", WHITE, True),
                (
                    "best-of-3 bench, both paths forced to the same 39 diffusion frames for a fair comparison.",
                    GRAY,
                    False,
                ),
            ],
        ),
        (PURPLE, [("eager RTF 2.03  →  traced+2CQ RTF 1.01  (2.01× speedup).", GREEN, True)]),
    ],
    size=14.5,
)
_logcard(
    s,
    "verify  (fresh run)",
    [
        [[("test_e2e_tts_traced", GRAY, False)]],
        [[("  19/19 stubs native  missing=[]", WHITE, False)]],
        [[("  e2e PCC = ", GRAY, False), ("0.9998", GREEN, True), ("  ", WHITE, False), ("PASSED", GREEN, True)]],
        [[("", WHITE, False)]],
        [[("RTF  (N=39, S=20, 5.20s @24kHz)", GRAY, False)]],
        [[("  eager      2.03  271 ms/frame", WHITE, False)]],
        [[("  traced+2CQ ", WHITE, False), ("1.01", GREEN, True), ("  135 ms/frame", WHITE, False)]],
        [[("  speedup    ", WHITE, False), ("2.01x", GREEN, True)]],
        [[("", WHITE, False)]],
        [[("wrote 124800 samples (5.20s)", WHITE, False)]],
        [[("  -> vibevoice_tt_trace2cq.wav", GRAY, False)]],
    ],
    h=4.9,
)

# ─────────────────────────────────────────────────────── slide 7: takeaway
s = new_slide("TAKEAWAY", "What the tool did well — and what's next")
_bullets(
    s,
    [
        (
            GREEN,
            [
                ("Brought up a non-standard model 100% native", WHITE, True),
                (", PCC-verified, largely hands-off (auto-up + promote).", GRAY, False),
            ],
        ),
        (
            GREEN,
            [
                ("Independently graded end-to-end", WHITE, True),
                (" — 0 host aten ops, PCC 0.9998 — not just a component headcount.", GRAY, False),
            ],
        ),
        (
            GREEN,
            [
                ("Rigorous optimizer", WHITE, True),
                (
                    " — profiled to a roofline, tried a full ladder, kept only verified wins, and flagged the rest as structural.",
                    GRAY,
                    False,
                ),
            ],
        ),
        (
            GREEN,
            [
                ("Together we reached ~real-time", WHITE, True),
                (" on a single Blackhole (RTF ≈ 1.0, ~2× over eager).", GRAY, False),
            ],
        ),
        (
            AMBER,
            [
                ("Current limitation:  ", WHITE, True),
                (
                    "the optimizer traces stages that are already allocation-stable; it doesn't yet auto-rewrite a host-bound loop into a trace-ready one — we did that by hand. That learning feeds back into the tool.",
                    GRAY,
                    False,
                ),
            ],
        ),
        (
            AMBER,
            [
                ("Next:  ", WHITE, True),
                (
                    "bf16 diffusion-head pass (compute is fp32 today) + Tracy op-level validation to push RTF comfortably < 1.0.",
                    GRAY,
                    False,
                ),
            ],
        ),
    ],
    size=14.5,
    w=12.0,
)

# ─────────────────────────────────────────────── slide 8: future enhancements
s = new_slide("WHAT'S NEXT", "Future enhancements — refining the automation")
_bullets(
    s,
    [
        (
            PURPLE,
            [
                ("Per-op runtime visualization", WHITE, True),
                (" in the automated optimizer for vision & transformer models.  ", GRAY, False),
                ("(ref: Saurabh's work)", PURPLE, False),
            ],
        ),
        (
            PURPLE,
            [
                ("Guide & automate deployment", WHITE, True),
                (" — walk the user through the next steps to deploy, automatically.  ", GRAY, False),
                ("(ref: Teja — AI & deployments; Urmiya — bank deployment)", PURPLE, False),
            ],
        ),
        (
            PURPLE,
            [
                ("pi-0 / TTNN-v2-style parallelism", WHITE, True),
                (
                    " — combine pipeline-, data- and tensor-parallel for latency-sensitive Galaxy use cases.",
                    GRAY,
                    False,
                ),
            ],
        ),
        (
            PURPLE,
            [
                ("Automated GPU benchmarking", WHITE, True),
                (
                    " — run GPU benchmarks and set perf targets from GPU references and same-category models already on TTNN.",
                    GRAY,
                    False,
                ),
            ],
        ),
    ],
    size=15,
    y=1.9,
    w=12.0,
    h=4.8,
)

out = "/local/ttuser/teja/tt-metal/_vibevoice_logs/VibeVoice_1.5B_experience.pptx"
prs.save(out)
print("wrote", out, "-", len(prs.slides.__iter__.__self__._sldIdLst), "slides")
