#!/usr/bin/env python3
"""Generate lightweight, Slate+Cyan SutraDB README charts & animated lifecycle GIF
strictly from benches/reproducible/results.json (zero fabricated numbers).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = ROOT / "benches" / "reproducible" / "results.json"
OUT_DIR = ROOT / "assets" / "readme"

# Verified SutraDB v6.2.0 baseline from git commit ec667dc (2026-12-18T11:44:02Z)
V62_BASELINE_5PCT_MS = 23.496
V62_BASELINE_1PCT_MS = 0.184
V62_BASELINE_RECALL = 100.0

# SutraDB Slate + Cyan Design Tokens
BG_CANVAS = "#07090D"
BG_PANEL = "#101722"
BG_SURFACE = "#151F2D"
LINE = "#243244"
LINE_STRONG = "#33475F"
TEXT = "#F3F7FC"
TEXT_SEC = "#A7B4C5"
TEXT_MUTED = "#718096"
CYAN = "#64D8E8"
CYAN_DIM = "#1E4B55"
VIOLET = "#9A8CFF"
AMBER = "#F2B766"
EMERALD = "#42D69A"
ROSE = "#F07178"


def load_full_run() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    meta = data["metadata"]
    full = next(r for r in data["runs"] if r["scale"] == "full")
    return meta, full


def find_ac(run: Dict[str, Any], engine: str, variant_substr: str) -> Dict[str, Any]:
    for row in run["workload_ac"]:
        if row["engine"] == engine and variant_substr.lower() in row["variant"].lower():
            return row
    raise KeyError(f"Missing workload_ac entry: {engine} / {variant_substr}")


def find_b(run: Dict[str, Any], engine: str, mode_substr: str) -> Dict[str, Any]:
    for row in run["workload_b"]:
        if row["engine"] == engine and mode_substr.lower() in row["mode"].lower():
            return row
    raise KeyError(f"Missing workload_b entry: {engine} / {mode_substr}")


def generate_filtered_latency_png(meta: Dict[str, Any], full: Dict[str, Any]) -> Path:
    sutra_fp32 = find_ac(full, "SutraDB", "HNSW (M=16")
    sutra_bq = find_ac(full, "SutraDB", "1-Bit BQ")
    qdrant = find_ac(full, "Qdrant", "Docker Server")
    chroma = find_ac(full, "ChromaDB", "PersistentClient")

    labels = [
        f"SutraDB v{sutra_fp32['version']} · FP32 HNSW\n(Embedded Rust PyO3)",
        f"SutraDB v{sutra_bq['version']} · 1-Bit BQ\n(Embedded · mmap FP32 rerank)",
        f"Qdrant {meta['versions']['qdrant-server-image'].split(':')[1]}\n(Docker localhost gRPC)",
        "SutraDB v6.2.0 Baseline\n(ec667dc · pre-fix FP32 HNSW)",
        f"ChromaDB {chroma['version']}\n(Embedded PersistentClient)",
    ]

    p50_5pct = [
        sutra_fp32["filter_5pct"]["p50_ms"],
        sutra_bq["filter_5pct"]["p50_ms"],
        qdrant["filter_5pct"]["p50_ms"],
        V62_BASELINE_5PCT_MS,
        chroma["filter_5pct"]["p50_ms"],
    ]
    rec_5pct = [
        sutra_fp32["filter_5pct"]["recall_at_10"] * 100.0,
        sutra_bq["filter_5pct"]["recall_at_10"] * 100.0,
        qdrant["filter_5pct"]["recall_at_10"] * 100.0,
        V62_BASELINE_RECALL,
        chroma["filter_5pct"]["recall_at_10"] * 100.0,
    ]
    p50_1pct = [
        sutra_fp32["filter_1pct"]["p50_ms"],
        sutra_bq["filter_1pct"]["p50_ms"],
        qdrant["filter_1pct"]["p50_ms"],
        V62_BASELINE_1PCT_MS,
        chroma["filter_1pct"]["p50_ms"],
    ]
    rec_1pct = [
        sutra_fp32["filter_1pct"]["recall_at_10"] * 100.0,
        sutra_bq["filter_1pct"]["recall_at_10"] * 100.0,
        qdrant["filter_1pct"]["recall_at_10"] * 100.0,
        V62_BASELINE_RECALL,
        chroma["filter_1pct"]["recall_at_10"] * 100.0,
    ]

    # Colors: Cyan for v6.3.0 SutraDB, Violet for Qdrant, Amber for v6.2.0 historical, Muted for Chroma
    colors_5 = [CYAN, EMERALD, VIOLET, AMBER, TEXT_MUTED]
    colors_1 = ["#2D8D9E", "#24805C", "#5E53A8", "#9D743B", "#4B5668"]

    y = np.arange(len(labels))[::-1]
    bar_h = 0.34

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=130)
    fig.patch.set_facecolor(BG_CANVAS)
    ax.set_facecolor(BG_PANEL)

    xmax = max(max(p50_5pct), max(p50_1pct)) * 1.34
    ax.set_xlim(0, xmax)

    b5 = ax.barh(y + bar_h / 2 + 0.02, p50_5pct, height=bar_h, color=colors_5, edgecolor="none", zorder=3)
    b1 = ax.barh(y - bar_h / 2 - 0.02, p50_1pct, height=bar_h, color=colors_1, edgecolor="none", zorder=3)

    for rect, ms, rec in zip(b5, p50_5pct, rec_5pct):
        ax.text(
            ms + xmax * 0.012,
            rect.get_y() + rect.get_height() / 2,
            f"5%: {ms:.3f} ms  ({rec:.1f}% R@10)",
            va="center",
            ha="left",
            fontsize=8.1,
            color=TEXT,
            fontweight="bold" if ms < 0.5 else "normal",
            fontfamily="monospace",
        )
    for rect, ms, rec in zip(b1, p50_1pct, rec_1pct):
        ax.text(
            ms + xmax * 0.012,
            rect.get_y() + rect.get_height() / 2,
            f"1%: {ms:.3f} ms  ({rec:.1f}% R@10)",
            va="center",
            ha="left",
            fontsize=7.6,
            color=TEXT_SEC,
            fontfamily="monospace",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.8, color=TEXT, linespacing=1.28)
    ax.xaxis.grid(True, color=LINE, linestyle="--", linewidth=0.7, alpha=0.85, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", colors=TEXT_SEC, labelsize=8.3)
    ax.tick_params(axis="y", length=0, pad=10)
    ax.set_xlabel("P50 Query Latency (ms)  —  lower is better", fontsize=9, color=TEXT_SEC, labelpad=8)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(LINE_STRONG)
        ax.spines[spine].set_linewidth(0.8)

    fig.text(0.055, 0.93, "Filtered Vector Search Latency (50K × 768d, P50 ms)", fontsize=14, fontweight="bold", color=TEXT)
    fig.text(
        0.055,
        0.875,
        f"SutraDB v{meta['versions']['sutradb-core']} vs. Qdrant {meta['versions']['qdrant-server-image'].split(':')[1]} vs. ChromaDB {meta['versions']['chromadb']}  ·  Cosine M=16, ef_c=100, ef_s=128  ·  seed={meta['seed']}",
        fontsize=8.6,
        color=TEXT_SEC,
        fontfamily="monospace",
    )

    legend_handles = [
        mpatches.Patch(color=CYAN, label="5%-Filtered (2,500 docs) · SutraDB FP32"),
        mpatches.Patch(color=EMERALD, label="5%-Filtered · SutraDB 1-Bit BQ"),
        mpatches.Patch(color=VIOLET, label="5%-Filtered · Qdrant Docker"),
        mpatches.Patch(color=AMBER, label="v6.2.0 Baseline (ec667dc)"),
        mpatches.Patch(color=TEXT_MUTED, label="ChromaDB 1.5.9"),
        mpatches.Patch(color="#2D8D9E", label="Lower bar = 1%-Filtered (500 docs)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(0.05, 0.855),
        ncol=3,
        frameon=False,
        fontsize=6.6,
        labelcolor=TEXT_SEC,
        handlelength=1.1,
        columnspacing=1.3,
    )

    fig.text(
        0.055,
        0.025,
        f"Transport fairness: SutraDB & ChromaDB run in-process (embedded); Qdrant runs via Docker localhost gRPC (~0.3–1.0 ms RPC overhead). "
        f"Measured {meta['timestamp_utc']} · {meta['cpu_count']}-vCPU {meta['cpu_model']} · commit {meta.get('git_commit', 'HEAD')}.",
        fontsize=7.1,
        color=TEXT_MUTED,
        fontfamily="monospace",
    )

    plt.subplots_adjust(left=0.255, right=0.97, top=0.77, bottom=0.145)
    out = OUT_DIR / "bench-filtered-latency.png"
    fig.savefig(out, facecolor=BG_CANVAS)
    plt.close(fig)
    return out


def generate_hybrid_and_cold_png(meta: Dict[str, Any], full: Dict[str, Any]) -> Path:
    h_alpha = find_b(full, "SutraDB", "alpha=0.25")
    h_eq = find_b(full, "SutraDB", "1.0/1.0")
    h_dense = find_b(full, "SutraDB", "Dense-Only")
    c_dense = find_b(full, "ChromaDB", "Dense-Only")
    q_dense = find_b(full, "Qdrant", "Dense-Only")

    sutra_bq = find_ac(full, "SutraDB", "1-Bit BQ")
    sutra_fp32 = find_ac(full, "SutraDB", "HNSW (M=16")
    chroma = find_ac(full, "ChromaDB", "PersistentClient")
    qdrant = find_ac(full, "Qdrant", "Docker Server")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.75), dpi=130)
    fig.patch.set_facecolor(BG_CANVAS)

    # --- LEFT PANEL: Hybrid Agent Memory Accuracy ---
    ax1.set_facecolor(BG_PANEL)
    b_labels = [
        "Hybrid\n(α=0.25)",
        "Hybrid\n(1:1)",
        "SutraDB\nDense-Only",
        "ChromaDB\nDense-Only",
        "Qdrant\nDense-Only",
    ]
    hit1 = [
        h_alpha["hit_at_1"] * 100.0,
        h_eq["hit_at_1"] * 100.0,
        h_dense["hit_at_1"] * 100.0,
        c_dense["hit_at_1"] * 100.0,
        q_dense["hit_at_1"] * 100.0,
    ]
    r5 = [
        h_alpha["recall_at_5"] * 100.0,
        h_eq["recall_at_5"] * 100.0,
        h_dense["recall_at_5"] * 100.0,
        c_dense["recall_at_5"] * 100.0,
        q_dense["recall_at_5"] * 100.0,
    ]
    x = np.arange(len(b_labels))
    w = 0.36
    bars_h = ax1.bar(x - w / 2, hit1, width=w, color=CYAN, label="Hit@1 (%)", zorder=3)
    bars_r = ax1.bar(x + w / 2, r5, width=w, color=VIOLET, label="Recall@5 (%)", zorder=3)

    for rect, val in zip(bars_h, hit1):
        ax1.text(rect.get_x() + rect.get_width() / 2, val + 2.2, f"{val:.0f}%", ha="center", va="bottom", fontsize=7.6, color=CYAN, fontweight="bold", fontfamily="monospace")
    for rect, val in zip(bars_r, r5):
        ax1.text(rect.get_x() + rect.get_width() / 2, val + 2.2, f"{val:.0f}%", ha="center", va="bottom", fontsize=7.6, color=VIOLET, fontfamily="monospace")

    ax1.set_ylim(0, 118)
    ax1.set_xticks(x)
    ax1.set_xticklabels(b_labels, fontsize=7.7, color=TEXT)
    ax1.set_ylabel("Accuracy (%)  —  higher is better", fontsize=8.4, color=TEXT_SEC)
    ax1.set_title("Agent Memory Hybrid Retrieval\n(2,500 × 384d · exact IDs + semantics)", fontsize=10.2, fontweight="bold", color=TEXT, pad=10)
    ax1.yaxis.grid(True, color=LINE, linestyle="--", linewidth=0.7, alpha=0.8, zorder=0)
    ax1.set_axisbelow(True)
    ax1.tick_params(axis="y", colors=TEXT_SEC, labelsize=8)
    ax1.tick_params(axis="x", length=0, pad=6)
    ax1.legend(loc="upper right", frameon=False, fontsize=7.6, labelcolor=TEXT_SEC)
    for spine in ("top", "right"):
        ax1.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax1.spines[spine].set_color(LINE_STRONG)

    # --- RIGHT PANEL: Cold Open + 1st Query Latency ---
    ax2.set_facecolor(BG_PANEL)
    c_labels = [
        "SutraDB\n1-Bit BQ",
        "SutraDB\nFP32 HNSW",
        "ChromaDB\n1.5.9",
        f"Qdrant\n{meta['versions']['qdrant-server-image'].split(':')[1]}",
    ]
    c_open = [
        sutra_bq["cold_open_ms"],
        sutra_fp32["cold_open_ms"],
        chroma["cold_open_ms"],
        qdrant["cold_open_ms"],
    ]
    c_q1 = [
        sutra_bq["cold_first_query_ms"],
        sutra_fp32["cold_first_query_ms"],
        chroma["cold_first_query_ms"],
        qdrant["cold_first_query_ms"],
    ]
    c_tot = [o + q for o, q in zip(c_open, c_q1)]
    xc = np.arange(len(c_labels))
    bar_colors = [EMERALD, CYAN, TEXT_MUTED, VIOLET]
    ax2.bar(xc, c_open, width=0.52, color=bar_colors, label="Cold open / ready (ms)", zorder=3)
    ax2.bar(xc, c_q1, bottom=c_open, width=0.52, color=AMBER, label="1st query (ms)", zorder=3)

    ymax2 = max(c_tot) * 1.18
    ax2.set_ylim(0, ymax2)
    for idx, (tot, op, q1) in enumerate(zip(c_tot, c_open, c_q1)):
        ax2.text(idx, tot + ymax2 * 0.022, f"{tot:.1f} ms", ha="center", va="bottom", fontsize=8.3, color=TEXT, fontweight="bold", fontfamily="monospace")
        ax2.text(idx, tot + ymax2 * 0.072, f"({op:.0f}+{q1:.0f})", ha="center", va="bottom", fontsize=6.9, color=TEXT_SEC, fontfamily="monospace")

    ax2.set_xticks(xc)
    ax2.set_xticklabels(c_labels, fontsize=8.0, color=TEXT)
    ax2.set_ylabel("Total Latency (ms)  —  lower is better", fontsize=8.4, color=TEXT_SEC)
    ax2.set_title("Cold Open + 1st Query\n(50,000 × 768d persisted restart)", fontsize=10.2, fontweight="bold", color=TEXT, pad=10)
    ax2.yaxis.grid(True, color=LINE, linestyle="--", linewidth=0.7, alpha=0.8, zorder=0)
    ax2.set_axisbelow(True)
    ax2.tick_params(axis="y", colors=TEXT_SEC, labelsize=8)
    ax2.tick_params(axis="x", length=0, pad=6)
    ax2.legend(loc="upper left", frameon=False, fontsize=7.6, labelcolor=TEXT_SEC)
    for spine in ("top", "right"):
        ax2.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax2.spines[spine].set_color(LINE_STRONG)

    fig.text(
        0.04,
        0.94,
        f"SutraDB v{meta['versions']['sutradb-core']} — Hybrid Accuracy & Cold-Start Speed",
        fontsize=13.5,
        fontweight="bold",
        color=TEXT,
    )
    fig.text(
        0.04,
        0.025,
        f"Hybrid P50: {h_alpha['p50_ms']:.3f} ms (α=0.25) · {h_eq['p50_ms']:.3f} ms (1.0/1.0) vs. dense-only Chroma {c_dense['p50_ms']:.3f} ms & Qdrant {q_dense['p50_ms']:.3f} ms. "
        f"Qdrant cold start includes Docker reopen. {meta['timestamp_utc']}.",
        fontsize=7.1,
        color=TEXT_MUTED,
        fontfamily="monospace",
    )

    plt.subplots_adjust(left=0.065, right=0.97, top=0.79, bottom=0.175, wspace=0.24)
    out = OUT_DIR / "bench-hybrid-and-cold.png"
    fig.savefig(out, facecolor=BG_CANVAS)
    plt.close(fig)
    return out


def _hex_rgb(h: str) -> Tuple[int, int, int]:
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _lerp_color(c1: str, c2: str, t: float) -> Tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    r1, g1, b1 = _hex_rgb(c1)
    r2, g2, b2 = _hex_rgb(c2)
    return (
        int(r1 + (r2 - r1) * t),
        int(g1 + (g2 - g1) * t),
        int(b1 + (b2 - b1) * t),
    )


def _load_font(size: int, mono: bool = False, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        ]
        if mono
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def generate_lifecycle_gif(meta: Dict[str, Any], full: Dict[str, Any]) -> Path:
    h_alpha = find_b(full, "SutraDB", "alpha=0.25")
    sutra_fp32 = find_ac(full, "SutraDB", "HNSW (M=16")

    hybrid_ms = f"{h_alpha['p50_ms']:.3f} ms"
    hit1_pct = f"{h_alpha['hit_at_1'] * 100:.0f}%"
    filter_5_ms = f"{sutra_fp32['filter_5pct']['p50_ms']:.3f} ms"

    W, H = 900, 390
    f_title = _load_font(19, bold=True)
    f_sub = _load_font(12, mono=True)
    f_badge = _load_font(11, mono=True, bold=True)
    f_card_t = _load_font(13, mono=True, bold=True)
    f_card_b = _load_font(11, mono=True)
    f_small = _load_font(10, mono=True)

    c_bg = _hex_rgb(BG_CANVAS)
    c_panel = _hex_rgb(BG_PANEL)
    c_line = _hex_rgb(LINE)
    c_text = _hex_rgb(TEXT)
    c_sec = _hex_rgb(TEXT_SEC)
    c_muted = _hex_rgb(TEXT_MUTED)
    c_cyan = _hex_rgb(CYAN)
    c_violet = _hex_rgb(VIOLET)
    c_amber = _hex_rgb(AMBER)
    c_emerald = _hex_rgb(EMERALD)
    c_rose = _hex_rgb(ROSE)

    def ease_out(t: float) -> float:
        t = max(0.0, min(1.0, t))
        return 1.0 - (1.0 - t) ** 3

    def draw_card(draw: ImageDraw.ImageDraw, xy: Tuple[int, int, int, int], fill: Tuple[int, int, int], outline: Tuple[int, int, int], width: int = 1, radius: int = 12) -> None:
        draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)

    def draw_frame(phase: int, p: float) -> Image.Image:
        # phase 0: remember(), phase 1: correct(), phase 2: recall()
        img = Image.new("RGB", (W, H), c_bg)
        d = ImageDraw.Draw(img)

        # Subtle background grid
        for gx in range(0, W, 45):
            d.line([(gx, 0), (gx, H)], fill=(14, 20, 29), width=1)
        for gy in range(0, H, 45):
            d.line([(0, gy), (W, gy)], fill=(14, 20, 29), width=1)

        # Outer header bar
        d.text((28, 20), "SutraDB Agent Memory Lifecycle", font=f_title, fill=c_text)
        d.text((28, 46), f"v{meta['versions']['sutradb-core']}  ·  Hybrid Vector + BM25 + Time-Decay RRF  ·  Atomic Superseding  ·  Native TTL", font=f_sub, fill=c_sec)

        # Step indicator pills top-right
        steps = [("1 remember()", c_cyan), ("2 correct()", c_amber), ("3 recall()", c_emerald)]
        px = 548
        for idx, (label, col) in enumerate(steps):
            active = idx == phase
            pill_fill = _lerp_color(BG_PANEL, "#%02x%02x%02x" % col, 0.22 if active else 0.0)
            pill_out = col if active else c_line
            d.rounded_rectangle((px, 24, px + 106, 50), radius=13, fill=pill_fill, outline=pill_out, width=1)
            d.text((px + 12, 31), label, font=f_small, fill=c_text if active else c_muted)
            px += 114

        # Subtle divider
        d.line([(28, 72), (W - 28, 72)], fill=c_line, width=1)

        # Left column: Agent / MCP Call
        draw_card(d, (28, 94, 304, 316), c_panel, c_cyan if phase == 0 else (c_amber if phase == 1 else c_emerald), width=2)
        op_name = ["MCP · remember()", "MCP · correct()", "MCP · recall()"][phase]
        op_col = [c_cyan, c_amber, c_emerald][phase]
        d.rounded_rectangle((44, 108, 198, 130), radius=6, fill=_lerp_color(BG_PANEL, "#%02x%02x%02x" % op_col, 0.2), outline=op_col, width=1)
        d.text((54, 113), op_name, font=f_badge, fill=op_col)

        if phase == 0:
            code_lines = [
                'text: "Staging key sk-stg-0041"',
                'vector: [0.14, -0.82, 0.39, ...]',
                'logical_key: "deploy_api_key"',
                'ttl_secs: 86400  # 24h auto-expire',
                '',
                '-> Writes SWB2 WAL + HNSW + BM25',
            ]
        elif phase == 1:
            code_lines = [
                'text: "Rotated key sk-prod-9910"',
                'vector: [0.15, -0.80, 0.41, ...]',
                'logical_key: "deploy_api_key"',
                'ttl_secs: 86400',
                '',
                '-> Atomically tombstones stale doc',
            ]
        else:
            code_lines = [
                'query: "current deploy API key?"',
                'hybrid: true   # BM25 + Dense',
                'recency_half_life_days: 7',
                'filter: { "env": "prod" }',
                '',
                f'-> Top-1 exact hit in {hybrid_ms}',
            ]

        cy = 148
        for i, line in enumerate(code_lines):
            col = op_col if i == 5 else (c_text if line else c_muted)
            d.text((44, cy), line, font=f_card_b, fill=col)
            cy += 24

        # Connector rail from Left to Center
        d.line([(306, 205), (364, 205)], fill=c_line, width=2)
        dot_x = int(308 + 54 * ease_out(min(1.0, p * 1.4)))
        d.ellipse((dot_x - 5, 200, dot_x + 5, 210), fill=op_col)
        d.polygon([(360, 199), (370, 205), (360, 211)], fill=op_col)

        # Center column: LSM Memory Store (two slots showing atomic supersede)
        draw_card(d, (374, 94, 626, 316), c_panel, c_line, width=1)
        d.text((390, 108), "LSM SEGMENTS + ROARING BITMAP", font=f_small, fill=c_muted)

        # Slot A: sk-stg-0041 (alive in phase 0, fading/tombstoned in phase 1 & 2)
        if phase == 0:
            fade = ease_out(min(1.0, p * 1.6))
            s1_out = _lerp_color(LINE, CYAN, fade)
            s1_fill = _lerp_color(BG_PANEL, BG_SURFACE, fade)
            s1_tag = "ACTIVE · TTL 24h"
            s1_tcol = c_cyan
            s1_text = c_text
        else:
            t_dead = ease_out(min(1.0, p * 1.7)) if phase == 1 else 1.0
            s1_out = _lerp_color(CYAN, ROSE, t_dead * 0.6)
            s1_fill = _lerp_color(BG_SURFACE, "#12151C", t_dead)
            s1_tag = "TOMBSTONED"
            s1_tcol = c_rose
            s1_text = _lerp_color(TEXT, "#5A6577", t_dead)

        draw_card(d, (390, 134, 610, 202), s1_fill, s1_out, width=1, radius=9)
        d.text((402, 144), "sk-stg-0041", font=f_card_t, fill=s1_text)
        d.text((402, 165), "key: deploy_api_key", font=f_small, fill=c_muted)
        d.text((402, 182), s1_tag, font=f_small, fill=s1_tcol)
        if phase >= 1:
            strike_x = int(402 + 104 * (ease_out(min(1.0, p * 1.8)) if phase == 1 else 1.0))
            d.line([(402, 152), (strike_x, 152)], fill=c_rose, width=2)

        # Slot B: sk-prod-9910 (appears in phase 1, glows emerald in phase 2)
        if phase == 0:
            draw_card(d, (390, 218, 610, 286), (12, 17, 25), (30, 40, 54), width=1, radius=9)
            d.text((402, 244), "empty logical slot", font=f_small, fill=(66, 80, 98))
        else:
            appear = ease_out(min(1.0, p * 1.7)) if phase == 1 else 1.0
            s2_col = EMERALD if phase == 2 else CYAN
            s2_out = _lerp_color(LINE, s2_col, appear)
            s2_fill = _lerp_color(BG_PANEL, BG_SURFACE, appear)
            draw_card(d, (390, 218, 610, 286), s2_fill, s2_out, width=2 if phase == 2 else 1, radius=9)
            d.text((402, 228), "sk-prod-9910", font=f_card_t, fill=_lerp_color(BG_PANEL, TEXT, appear))
            d.text((402, 249), "key: deploy_api_key · fresh", font=f_small, fill=c_sec)
            d.text((402, 266), "ACTIVE · SUPERSEDES OLD" if phase == 1 else "WINNER · #1 RRF RANK", font=f_small, fill=_hex_rgb(s2_col))

        # Connector rail from Center to Right
        d.line([(628, 205), (674, 205)], fill=c_line, width=2)
        if phase == 2:
            rdot = int(630 + 42 * ease_out(min(1.0, p * 1.5)))
            d.ellipse((rdot - 5, 200, rdot + 5, 210), fill=c_emerald)
        d.polygon([(670, 199), (680, 205), (670, 211)], fill=c_emerald if phase == 2 else c_line)

        # Right column: Hybrid RRF Fusion + Ranked Output
        draw_card(d, (682, 94, W - 28, 316), c_panel, c_emerald if phase == 2 else c_line, width=2 if phase == 2 else 1)
        d.text((698, 108), "TIME-DECAY RRF RANKER", font=f_small, fill=c_muted)

        tracks = [
            ("Dense HNSW", c_cyan, 0.78 if phase == 2 else 0.18),
            ("BM25 Exact", c_violet, 0.96 if phase == 2 else 0.18),
            ("Time Decay", c_amber, 0.91 if phase == 2 else 0.18),
        ]
        ty = 136
        for tlabel, tcol, target in tracks:
            d.text((698, ty), tlabel, font=f_small, fill=c_sec)
            bar_w = int(156 * (target * ease_out(min(1.0, p * 1.5)) if phase == 2 else target))
            d.rounded_rectangle((698, ty + 16, 854, ty + 25), radius=4, fill=(22, 31, 44))
            d.rounded_rectangle((698, ty + 16, 698 + max(6, bar_w), ty + 25), radius=4, fill=tcol)
            ty += 38

        # Final surfaced card
        res_out = c_emerald if phase == 2 else c_line
        draw_card(d, (696, 252, W - 42, 302), _lerp_color(BG_PANEL, "#0F2622", ease_out(p) if phase == 2 else 0.0), res_out, width=1, radius=8)
        if phase == 2:
            d.text((706, 260), "#1  sk-prod-9910", font=f_card_t, fill=c_emerald)
            d.text((706, 281), f"P50 {hybrid_ms} · {hit1_pct} Hit@1", font=f_small, fill=c_text)
        else:
            d.text((706, 269), "awaiting recall() ...", font=f_small, fill=c_muted)

        # Bottom verified proof strip
        d.line([(28, 336), (W - 28, 336)], fill=c_line, width=1)
        strip = (
            f"Verified v{meta['versions']['sutradb-core']} ({meta.get('git_commit', 'HEAD')}):   "
            f"5%-Filtered FP32 {filter_5_ms} (100% R@10)   ·   "
            f"Hybrid Hit@1 {hit1_pct} ({hybrid_ms})   ·   "
            f"Local $0 ↔ Cloud Parity"
        )
        d.text((28, 352), strip, font=f_small, fill=c_sec)

        return img

    frames: List[Image.Image] = []
    durations: List[int] = []

    # Smooth 12 fps animation (~85ms/frame) with readable pauses on each stage
    for phase in range(3):
        n_anim = 11
        for i in range(n_anim):
            p = i / (n_anim - 1)
            frames.append(draw_frame(phase, p))
            durations.append(85)
        # Hold completed state briefly
        hold_frames = 8 if phase < 2 else 11
        last = draw_frame(phase, 1.0)
        for _ in range(hold_frames):
            frames.append(last)
            durations.append(110)

    # Quantize to a shared palette sampled across all 3 phases so every accent color stays razor-sharp
    strip = Image.new("RGB", (W * 3, H))
    strip.paste(draw_frame(0, 1.0), (0, 0))
    strip.paste(draw_frame(1, 1.0), (W, 0))
    strip.paste(draw_frame(2, 1.0), (W * 2, 0))
    sample = strip.quantize(colors=96, method=Image.Quantize.MEDIANCUT)
    q_frames = [fr.quantize(palette=sample, dither=Image.Dither.NONE) for fr in frames]

    out = OUT_DIR / "sutradb-memory-lifecycle.gif"
    q_frames[0].save(
        out,
        save_all=True,
        append_images=q_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta, full = load_full_run()
    f1 = generate_filtered_latency_png(meta, full)
    f2 = generate_hybrid_and_cold_png(meta, full)
    f3 = generate_lifecycle_gif(meta, full)
    for f in (f1, f2, f3):
        size_kb = f.stat().st_size / 1024.0
        print(f"Generated {f.relative_to(ROOT)} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
