# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Render the VibeVoice-1.5B Trace+2CQ scorecard as a PNG matching the Kokoro card style
(light card, dark header bar, sub-rows, colored highlight values). Accurate text via matplotlib."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

OUT = "/local/ttuser/teja/tt-metal/_vibevoice_logs/vibevoice_scorecard.png"
TITLE = "VibeVoice-1.5B — Trace+2CQ Scorecard (TTS, 5.20 s utterance)"
SUB1 = "Model: microsoft/VibeVoice-1.5B (~2.7B params, Qwen2.5-1.5B LM + diffusion speech head), fp32"
SUB2 = "Impl: branch tvardhineni/models_bringup @ 31c410d182"

GREEN = "#1a9d5a"
ORANGE = "#c2701a"
DARK = "#1b1b1b"
GRAY = "#6b7280"
HEADER_BG = "#2b303a"
ALT = "#f3f4f6"
WHITE = "#ffffff"
BORDER = "#000000"
PAGE = "#000000"

# (indent, label, value, value_color)
ROWS = [
    (0, "Host / machine", "sjc-snva-tp101", None),
    (0, "Hardware", "Tenstorrent Blackhole p150 — single ASIC, mesh 1\u00d71", None),
    (0, "Mesh / TP / DP", "1\u00d71, TP=1, DP=1, shard=False", None),
    (0, "On-device", "True", None),
    (0, "Audio", "5.20 s @ 24 kHz (124,800 samples)", None),
    (0, "Precision", "fp32 (LM + diffusion matmuls; bf16 only in embed + KV write)", None),
    (0, "Pipeline latency (trace+2CQ)", "5548 ms  (39 frames \u00b7 S=20)", None),
    (1, "\u251c per-frame trace replay (\u00d739)", "142.3 ms / frame", None),
    (1, "\u2514 frame budget @ 24 kHz (real-time)", "133.3 ms / frame", None),
    (0, "Real-Time Factor (RTF)", "1.067  (0.94\u00d7 real-time)", ORANGE),
    (0, "Dynamic baseline (eager run_tts)", "11538 ms  (RTF 2.219)", None),
    (0, "Speedup (traced vs eager)", "2.08\u00d7", GREEN),
    (0, "Quality — waveform PCC vs HF gold", "0.9998  (gate \u2265 0.95)", GREEN),
]

n = len(ROWS)
m = 0.16  # black outer margin
pad_top = 0.42
title_h = 0.40
sub_h = 0.30
gap_tbl = 0.42
hh = 0.52  # header bar height
rh = 0.50  # row height
pad_bot = 0.34
fig_w = 12.8

content_h = pad_top + title_h + 0.12 + 2 * sub_h + gap_tbl + hh + n * rh + pad_bot
fig_h = content_h + 2 * m

fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=200)
fig.patch.set_facecolor(PAGE)
ax.set_facecolor(PAGE)
ax.set_xlim(0, fig_w)
ax.set_ylim(0, fig_h)
ax.axis("off")

# white card
card = FancyBboxPatch(
    (m, m),
    fig_w - 2 * m,
    fig_h - 2 * m,
    boxstyle="round,pad=0.02,rounding_size=0.14",
    linewidth=2.0,
    edgecolor=BORDER,
    facecolor=WHITE,
)
ax.add_patch(card)

cl = m + 0.35  # card left content x
cr = fig_w - m - 0.35  # card right content x
top = fig_h - m - pad_top

ax.text(cl, top, TITLE, color=DARK, fontsize=19, fontweight="bold", va="top", ha="left")
ax.text(cl, top - title_h - 0.10, SUB1, color=GRAY, fontsize=10.5, va="top", ha="left")
ax.text(cl, top - title_h - 0.10 - sub_h, SUB2, color=GRAY, fontsize=10.5, va="top", ha="left")

tbl_top = top - title_h - 0.12 - 2 * sub_h - gap_tbl
x_val = cl + 5.75

# header bar
ax.add_patch(Rectangle((m + 0.12, tbl_top - hh), fig_w - 2 * m - 0.24, hh, facecolor=HEADER_BG, edgecolor="none"))
ax.text(cl, tbl_top - hh / 2, "Metric", color=WHITE, fontsize=12, fontweight="bold", va="center")
ax.text(x_val, tbl_top - hh / 2, "Value", color=WHITE, fontsize=12, fontweight="bold", va="center")

y = tbl_top - hh
for i, (indent, label, value, vcolor) in enumerate(ROWS):
    if i % 2 == 1:
        ax.add_patch(Rectangle((m + 0.12, y - rh), fig_w - 2 * m - 0.24, rh, facecolor=ALT, edgecolor="none"))
    ycen = y - rh / 2
    is_sub = indent > 0
    lbl_color = GRAY if is_sub else DARK
    lbl_x = cl + (0.30 if is_sub else 0.0)
    ax.text(lbl_x, ycen, label, color=lbl_color, fontsize=11.5, fontweight="normal" if is_sub else "bold", va="center")
    ax.text(
        x_val,
        ycen,
        value,
        color=vcolor if vcolor else (GRAY if is_sub else DARK),
        fontsize=11.5,
        fontweight="bold" if vcolor else "normal",
        va="center",
    )
    y -= rh

plt.savefig(OUT, facecolor=PAGE, bbox_inches="tight", pad_inches=0.12)
print("wrote", OUT)
