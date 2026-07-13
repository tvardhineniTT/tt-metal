# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Build the editable VibeVoice-1.5B tool-experience deck (dark theme, purple highlights,
log panel on the right of each stage slide). Pure python-pptx so every shape/text stays editable."""
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn

OUT = "/local/ttuser/teja/tt-metal/_vibevoice_logs/vibevoice_experience.pptx"

BG = RGBColor(0x0F, 0x11, 0x17)
PANEL = RGBColor(0x1A, 0x1D, 0x26)
BORDER = RGBColor(0x30, 0x35, 0x45)
TITLE = RGBColor(0xC0, 0x84, 0xFC)  # light purple
ACCENT = RGBColor(0xA8, 0x55, 0xF7)  # purple
TEXT = RGBColor(0xE6, 0xE8, 0xEE)
MUTED = RGBColor(0x9A, 0xA0, 0xAD)
GREEN = RGBColor(0x4A, 0xDE, 0x80)
LOG = RGBColor(0xC9, 0xD1, 0xD9)
AMBER = RGBColor(0xF5, 0xB3, 0x4D)

FONT = "Segoe UI"
MONO = "Consolas"

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
SW, SH = prs.slide_width, prs.slide_height


def _solid(shape, color):
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()


def bg(slide):
    r = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SW, SH)
    _solid(r, BG)
    r.shadow.inherit = False
    slide.shapes._spTree.remove(r._element)
    slide.shapes._spTree.insert(2, r._element)
    return r


def box(slide, x, y, w, h, fill=None, line=None, radius=False, line_w=1.0):
    shp = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
        Inches(x),
        Inches(y),
        Inches(w),
        Inches(h),
    )
    shp.shadow.inherit = False
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(line_w)
    return shp


def text(
    slide,
    x,
    y,
    w,
    h,
    runs,
    size=16,
    color=TEXT,
    bold=False,
    font=FONT,
    align=PP_ALIGN.LEFT,
    anchor=MSO_ANCHOR.TOP,
    line_spacing=1.0,
):
    """runs: str, or list of paragraphs; each paragraph = list of (txt, {color,bold,size,italic,font})."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    if isinstance(runs, str):
        runs = [[(runs, {})]]
    for i, para in enumerate(runs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        if isinstance(para, tuple):
            para = [para]
        if isinstance(para, str):
            para = [(para, {})]
        for txt, sty in para:
            r = p.add_run()
            r.text = txt
            r.font.name = sty.get("font", font)
            r.font.size = Pt(sty.get("size", size))
            r.font.bold = sty.get("bold", bold)
            r.font.italic = sty.get("italic", False)
            r.font.color.rgb = sty.get("color", color)
        # spacing
        p.space_after = Pt(sty.get("space_after", 6) if isinstance(sty, dict) else 6)
    return tb


def title_bar(slide, kicker, title):
    box(slide, 0.55, 0.5, 0.14, 0.62, fill=ACCENT)
    text(slide, 0.8, 0.42, 9.5, 0.4, kicker, size=13, color=ACCENT, bold=True)
    text(slide, 0.8, 0.72, 11.8, 0.7, title, size=27, color=TEXT, bold=True)


def log_panel(slide, header, lines, x=8.35, y=1.55, w=4.45, h=5.4):
    box(slide, x, y, w, h, fill=PANEL, line=BORDER, radius=True, line_w=1.25)
    # header dot + label
    box(slide, x + 0.28, y + 0.32, 0.14, 0.14, fill=GREEN, radius=True)
    text(
        slide,
        x + 0.5,
        y + 0.16,
        w - 0.7,
        0.4,
        [
            [
                ("log ", {"color": MUTED, "size": 11.5, "font": MONO}),
                (header, {"color": TITLE, "size": 11.5, "font": MONO, "bold": True}),
            ]
        ],
    )
    # body
    tb = slide.shapes.add_textbox(Inches(x + 0.28), Inches(y + 0.62), Inches(w - 0.5), Inches(h - 0.8))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, item in enumerate(lines):
        if isinstance(item, str):
            item, col = item, LOG
        else:
            item, col = item
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.line_spacing = 1.02
        p.space_after = Pt(1.5)
        r = p.add_run()
        r.text = item
        r.font.name = MONO
        r.font.size = Pt(9.7)
        r.font.color.rgb = col
    return tb


def bullets(slide, items, x=0.85, y=1.65, w=7.1, h=5.3, size=15.5):
    """items: list of (text, level, {opts}) or (list-of-runs, level, {opts})."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, it in enumerate(items):
        content, level, opts = it
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.level = level
        p.line_spacing = 1.08
        p.space_after = Pt(opts.get("space_after", 9))
        p.space_before = Pt(opts.get("space_before", 0))
        marker = opts.get("marker", "•" if level == 0 else "–")
        mcolor = opts.get("marker_color", ACCENT if level == 0 else MUTED)
        if marker:
            rm = p.add_run()
            rm.text = marker + "  "
            rm.font.name = FONT
            rm.font.size = Pt(size)
            rm.font.bold = True
            rm.font.color.rgb = mcolor
        runs = content if isinstance(content, list) else [(content, {})]
        for txt, sty in runs:
            r = p.add_run()
            r.text = txt
            r.font.name = FONT
            r.font.size = Pt(sty.get("size", size - (1 if level else 0)))
            r.font.bold = sty.get("bold", False)
            r.font.color.rgb = sty.get("color", TEXT if level == 0 else MUTED)
    return tb


def H(txt, **kw):  # purple highlight run
    d = {"color": TITLE, "bold": True}
    d.update(kw)
    return (txt, d)


def G(txt, **kw):
    d = {"color": GREEN, "bold": True}
    d.update(kw)
    return (txt, d)


def N(txt, d=None, **kw):  # normal
    opts = dict(d or {})
    opts.update(kw)
    return (txt, opts)


# ─────────────────────────────────────────────────────────── Slide 1 — title
s = prs.slides.add_slide(BLANK)
bg(s)
box(s, 0.0, 0.0, 0.22, SH.inches, fill=ACCENT)
text(s, 1.0, 1.7, 11.5, 0.5, "TENSTORRENT · MODEL BRING-UP", size=15, color=ACCENT, bold=True)
text(
    s,
    1.0,
    2.25,
    11.5,
    1.3,
    [
        [("Bringing up ", {"color": TEXT}), ("VibeVoice-1.5B", {"color": TITLE})],
        [("on a single P150 Blackhole", {"color": TEXT})],
    ],
    size=40,
    bold=True,
    line_spacing=1.02,
)
text(
    s,
    1.02,
    4.35,
    11.0,
    0.6,
    "Text-to-speech (Qwen2.5-1.5B LM + diffusion speech head) ported end-to-end with the tt_hw_planner tool",
    size=16,
    color=MUTED,
)
# stat chips
chips = [
    ("25/25", "components on device"),
    ("0.9998", "e2e PCC vs HF"),
    ("~1.0", "RTF (real-time)"),
    ("2.0×", "traced vs eager"),
]
cx = 1.0
for val, lab in chips:
    box(s, cx, 5.2, 2.75, 1.05, fill=PANEL, line=BORDER, radius=True, line_w=1.25)
    text(s, cx, 5.34, 2.75, 0.5, val, size=25, color=TITLE, bold=True, align=PP_ALIGN.CENTER)
    text(s, cx, 5.85, 2.75, 0.35, lab, size=11.5, color=MUTED, align=PP_ALIGN.CENTER)
    cx += 2.95

# ─────────────────────────────────────────────────────────── Slide 2 — Plan
s = prs.slides.add_slide(BLANK)
bg(s)
title_bar(s, "STAGE 1 · PLAN", "Automated planning & hardware fit")
bullets(
    s,
    [
        (
            [
                N("Model: "),
                H("VibeVoice-1.5B"),
                N(" — ~2.7B-param TTS: a "),
                H("Qwen2.5-1.5B"),
                N(" LM backbone + acoustic/semantic tokenizers + a "),
                H("diffusion speech head"),
                N("."),
            ],
            0,
            {},
        ),
        (
            [
                N("Non-standard arch — doesn't load via plain "),
                N("AutoModel", {"font": MONO, "color": AMBER}),
                N("; the tool still planned & scaffolded it."),
            ],
            0,
            {},
        ),
        (
            [
                N("Hardware = a "),
                H("single P150 Blackhole"),
                N(". The tool's own fit-check sized it and picked one chip:"),
            ],
            0,
            {},
        ),
        (
            [
                N("needs "),
                H("2.35 GB of 28.6 GB"),
                N(" usable → "),
                G("FITS comfortably"),
                N(" (26 GB headroom) — no need to scale out."),
            ],
            1,
            {},
        ),
        ([N("Component classification: "), H("6 REUSE · 0 ADAPT · 19 NEW"), N("  (25 total)")], 0, {}),
        ([N("REUSE = maps straight onto existing tt-transformer modules (attention, MLP, RoPE, RMSNorm).")], 1, {}),
        ([N("NEW = 19 stubs to port — the audio / diffusion side.")], 1, {}),
        (
            [
                N("Risk-aware: it "),
                H("pre-flagged"),
                N(" the two hard parts (Conv1d family, iterative diffusion head)."),
            ],
            0,
            {},
        ),
    ],
    w=7.35,
)
log_panel(
    s,
    "plan / fit-check",
    [
        ("BOX        DTYPE   NEED    USABLE   VERDICT", MUTED),
        ("P150       bf16    2.35G   28.60G", LOG),
        ("                            FITS (comfortable)", GREEN),
        ("", LOG),
        ("Component status (REUSE/ADAPT/NEW):", MUTED),
        ("  Summary: 6 REUSE, 0 ADAPT, 19 NEW", LOG),
        ("  [REUSE] qwen2_attention  -> tt/attention.py", LOG),
        ("  [REUSE] qwen2_m_l_p       -> tt/mlp.py", LOG),
        ("  [REUSE] qwen2_rotary_...  -> tt/rope.py", LOG),
        ("  [NEW]   19 stub(s) under _stubs/", AMBER),
        ("", LOG),
        ("risk: Conv1d/ConvTranspose1d not in", MUTED),
        ("      REUSE/ADAPT lists", MUTED),
        ("risk: DiffusionHead = iterative sampling", MUTED),
    ],
)

# ─────────────────────────────────────────────────────────── Slide 3 — Bring-up
s = prs.slides.add_slide(BLANK)
bg(s)
title_bar(s, "STAGE 2 · BRING-UP  (auto-up + promote)", "Autonomous, component-by-component graduation")
bullets(
    s,
    [
        (
            [
                N("The tool ran an LLM agent "),
                H("per component"),
                N(": port to TTNN, compile & run on the P150, verify vs HuggingFace at "),
                H("PCC ≥ 0.99"),
                N(" — then \u201cgraduate\u201d it."),
            ],
            0,
            {},
        ),
        (
            [
                N("A component groups many leaf modules — e.g. "),
                N("qwen2_decoder_layer", {"font": MONO, "color": AMBER}),
                N(" is one component reused "),
                H("28×"),
                N(" in the backbone."),
            ],
            0,
            {},
        ),
        ([N("First pass graduated the "), H("entire LM half"), N(" (decoder layer + full Qwen2.5 backbone).")], 0, {}),
        (
            [
                N("Resumable: "),
                N("promote", {"font": MONO, "color": AMBER}),
                N(" skips everything already done and finishes the rest — the "),
                H("9 audio components in one clean round"),
                N("."),
            ],
            0,
            {},
        ),
        (
            [
                G("Result: 25/25 components on device (100%), 0 on CPU, 0 kernels missing."),
            ],
            0,
            {"space_before": 4},
        ),
        (
            [
                N("Both planner-flagged risks ("),
                N("Conv1d", {"font": MONO}),
                N(", "),
                N("diffusion_head", {"font": MONO}),
                N(") graduated cleanly."),
            ],
            1,
            {},
        ),
    ],
    w=7.35,
)
log_panel(
    s,
    "auto-up / promote",
    [
        ("| event       | module               | grad |", MUTED),
        ("| GRADUATED   | block1_d             | 1/25 |", GREEN),
        ("| GRADUATED   | qwen2_decoder_layer  | 9/25 |", GREEN),
        ("| GRADUATED   | qwen2_model          |10/25 |", GREEN),
        ("  ... promote (resume, skips graduated) ...", MUTED),
        ("| GRADUATED   | s_conv1d             |11/25 |", GREEN),
        ("| GRADUATED   | speech_connector     |13/25 |", GREEN),
        ("| GRADUATED   | tokenizer_decoder    |15/25 |", GREEN),
        ("| GRADUATED   | vibe_voice_diffusion |18/25 |", GREEN),
        ("| GRADUATED   | ..._semantic_tok...  |19/25 |", GREEN),
        ("", LOG),
        ("BRING-UP DONE   rounds=1  graduated=19", TITLE),
        ("compute split: 25/25 on device (100%)", GREEN),
        ("  REUSE=6 NEW-native=19 fallback=0", LOG),
        ("on device: 19  kernel-missing: 0  pending: 0", LOG),
    ],
)

# ─────────────────────────────────────────────────────────── Slide 4 — emit-e2e
s = prs.slides.add_slide(BLANK)
bg(s)
title_bar(s, "STAGE 3 · EMIT-E2E", "Assemble the pipeline, then independently grade it")
bullets(
    s,
    [
        (
            [
                N("A "),
                H("builder agent"),
                N(" wired the 19 graduated stubs into the full TTS pipeline ("),
                N("tt/pipeline.py", {"font": MONO, "color": AMBER}),
                N(")."),
            ],
            0,
            {},
        ),
        (
            [N("A separate grade/fix loop ran the assembled model against a "), H("3-gate"), N(" end-to-end check:")],
            0,
            {},
        ),
        ([G("Gate 1"), N("  native TTNN — no torch/CPU fallback in forward")], 1, {}),
        ([G("Gate 2"), N("  coverage — all 19 graduated modules invoked (missing=[])")], 1, {}),
        ([G("Gate 3"), N("  correctness — "), H("end-to-end PCC 0.9998"), N(" vs HF golden")], 1, {}),
        (
            [
                N("Host-op selftest proved it: "),
                H("on_device=True, 0 host aten ops"),
                N(" — the real proof, beyond a component headcount."),
            ],
            0,
            {},
        ),
        (
            [
                N("Trace+2CQ at this stage: the tool "),
                H("captured prefill / decode / diffusion host-free"),
                N(" (trace PCC 1.0) as isolated self-tests; the live loop still ran eager → the lever we took next."),
            ],
            0,
            {},
        ),
    ],
    w=7.35,
)
log_panel(
    s,
    "emit-e2e gate",
    [
        ("===== BUILDER agent (plan -> build) =====", MUTED),
        ("  builder finished (exit 0)", GREEN),
        ("===== e2e harness fix-loop (cc) =====", MUTED),
        ("  rounds=1 can_stop=True halted=False", LOG),
        ("", LOG),
        ("Gate 1 (native ttnn) ............ PASS", GREEN),
        ("Gate 2 (19/19 invoked, missing=[]) PASS", GREEN),
        ("Gate 3 (end-to-end PCC) = 0.9998 . PASS", GREEN),
        ("  hidden 0.997  latents 0.998", LOG),
        ("  audio  0.987  semantic 0.9998", LOG),
        ("", LOG),
        ("host-op selftest:", MUTED),
        ("  on_device=True, 0 host aten ops", GREEN),
        ("final gate run: 3 passed", TITLE),
    ],
)

# ─────────────────────────────────────────────────────────── Slide 5 — Optimize
s = prs.slides.add_slide(BLANK)
bg(s)
title_bar(s, "STAGE 4 · OPTIMIZE  (tool + guided structural)", "Automated tuning, then trace+2CQ it pointed us to")
bullets(
    s,
    [
        (
            [
                N("The tool profiled to a "),
                H("roofline"),
                N(" (baseline 336 ms, floor 261 ms) and drove the ladder "),
                N("grid → dtype → tt-lang → cpp → host", {"font": MONO, "color": AMBER}),
                N("."),
            ],
            0,
            {},
        ),
        ([N("It "), H("tried 13 levers"), N(" and kept only the PCC-safe wins:")], 0, {}),
        (
            [G("win"), N("  native "), N("ttnn.rms_norm", {"font": MONO}), N(" (replaces a hand-written norm chain)")],
            1,
            {},
        ),
        ([G("win"), N("  fused "), N("KV-write", {"font": MONO}), N(" 3-op chain → one C++ Metalium kernel")], 1, {}),
        (
            [
                N(
                    "also tried & measured: C++ matmul variants, tilize/untilize + slice layout reworks, layernorm, host-overhead → "
                ),
                H("reverted (no gain)"),
                N("."),
            ],
            1,
            {},
        ),
        ([G("+7.8% op-level device time"), N(", PCC held at 0.9998.")], 0, {"space_before": 2}),
        (
            [
                N("Key: the tool correctly diagnosed the rest as "),
                H("structural / irreducible"),
                N(" (host-dispatch + layout-churn) — so it pointed at "),
                H("trace+2CQ"),
                N("."),
            ],
            0,
            {},
        ),
        (
            [
                N("We landed that structural rewrite (fixed-cap KV-cache, resident buffers) → "),
                H("RTF 2.22 → ~1.0, ~2× faster"),
                N(", PCC-gated."),
            ],
            0,
            {},
        ),
    ],
    w=7.35,
    y=1.5,
    size=14.5,
)
log_panel(
    s,
    "optimize summary",
    [
        ("baseline 336.5 ms -> final 310.2 ms  (+7.8%)", TITLE),
        ("op                    lever   result", MUTED),
        ("Reduce (rms_norm)     cpp     WIN", GREEN),
        ("BinaryNg (kv-write)   cpp     WIN", GREEN),
        ("Matmul 96x1536x8960   cpp     no gain", MUTED),
        ("Matmul 96x8960x1536   cpp     no gain", MUTED),
        ("TilizeWithValPadding  host    no gain", MUTED),
        ("Untilize / Slice      host    no gain", MUTED),
        ("LayerNorm             host    no gain", MUTED),
        ("host_overhead         host    no gain", MUTED),
        ("committed wins: 2   PCC 0.99985", LOG),
    ],
    y=1.5,
    h=3.55,
)
# tt-lang / Kokoro callout box
box(s, 8.35, 5.25, 4.45, 1.72, fill=RGBColor(0x22, 0x1A, 0x33), line=ACCENT, radius=True, line_w=1.25)
text(s, 8.62, 5.36, 4.0, 0.35, "tt-lang rung — note", size=12.5, color=TITLE, bold=True)
text(
    s,
    8.62,
    5.72,
    4.0,
    1.2,
    [
        [("Skipped here (this box is Python 3.10; the tt-lang wheel is 3.12-only). ", {"color": LOG, "size": 10.8})],
        [
            ("On a 3.12 machine the tool authored a real tt-lang kernel for the ", {"color": LOG, "size": 10.8}),
            ("Kokoro-82M", {"color": TITLE, "size": 10.8, "bold": True}),
            (" model.", {"color": LOG, "size": 10.8}),
        ],
    ],
    line_spacing=1.05,
)

# ─────────────────────────────────────────────────────────── Slide 6 — Demo & verify
s = prs.slides.add_slide(BLANK)
bg(s)
title_bar(s, "STAGE 5 · DEMO & VERIFICATION", "Real output + performance re-verified on device")
bullets(
    s,
    [
        (
            [
                N("Demo synthesizes real speech on the P150: "),
                H("5.20 s @ 24 kHz"),
                N(" (124,800 samples) written to WAV."),
            ],
            0,
            {},
        ),
        ([N("Correctness re-verified after the optimize commits — traced e2e gate is "), G("green"), N(":")], 0, {}),
        ([H("PCC 0.9998"), N(" vs HF · "), H("19/19"), N(" stubs native · TT frame schedule == HF")], 1, {}),
        ([N("Performance re-measured (best-of-3, same forced frame count so it's apples-to-apples):")], 0, {}),
        (
            [N("eager "), H("RTF 2.03"), N("  →  traced+2CQ "), H("RTF 1.01"), N("  ("), G("2.01× faster"), N(")")],
            1,
            {},
        ),
        ([N("Reported numbers are "), H("reproducible"), N(" from committed tests — not one-off.")], 0, {}),
        (
            [N("Open / next: bf16 diffusion-head pass (untapped headroom) + Tracy op-level validation.")],
            0,
            {"marker_color": AMBER},
        ),
    ],
    w=7.35,
)
log_panel(
    s,
    "postopt_verify",
    [
        ("=== traced e2e PCC gate ===", MUTED),
        ("[traced+2cq] invoked 19/19 stubs; missing=[]", GREEN),
        ("[traced+2cq] diffusion frames TT=6 HF=6", LOG),
        ("[traced+2cq] e2e PCC=0.99985", GREEN),
        ("PASSED  (64.68s)", GREEN),
        ("", LOG),
        ("=== RTF bench (N=39 / S=20, 5.20s) ===", MUTED),
        ("eager      : 10573 ms | RTF 2.033", LOG),
        ("traced+2CQ :  5269 ms | RTF 1.013", TITLE),
        ("speedup    : 2.01x", GREEN),
        ("wrote 124800 samples (5.20s) -> .wav", LOG),
        ("=== DONE ===", MUTED),
    ],
)

prs.save(OUT)
print("wrote", OUT, "-", len(prs.slides.__iter__.__self__._sldIdLst), "slides")
