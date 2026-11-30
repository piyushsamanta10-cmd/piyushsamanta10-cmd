#!/usr/bin/env python3
"""Computer-vision portrait segmentation & Emerald Nexus ASCII SVG generator.

Supports generating four calibrated preview candidates (A, B, C, D) for inspection
as well as updating production ASCII portrait and Neofetch terminal SVGs.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

import cv2
import numpy as np
from PIL import Image, ImageOps

# 12-tier Emerald Nexus tonal palette (Section 7)
EMERALD_PALETTE_12 = (
    "#0D1117",  # 0: background / deepest shadow
    "#022C22",  # 1: deepest shadow detail (eyes/hair base)
    "#064E3B",  # 2: dark shadow
    "#065F46",  # 3: shadow midtone
    "#047857",  # 4: low midtone
    "#059669",  # 5: midtone
    "#10B981",  # 6: primary emerald midtone
    "#34D399",  # 7: bright skin midtone
    "#6EE7B7",  # 8: upper skin highlight
    "#A7F3D0",  # 9: bright facial highlight
    "#D1FAE5",  # 10: specular highlight
    "#ECFDF5",  # 11: peak highlight
)

# Empirically calibrated Consolas glyph ramps (lowest -> highest ink density)
RAMP_CLASSIC = " .,-:;+=*#%NW@"
RAMP_BALANCED_20 = " .,-:;+=*coaeuO0#%NW@"
RAMP_EXTENDED_28 = " .,-:;~!*+?rcvt1nuaeokO#%NW0Q@"

# Empirically measured Consolas advance-width / line-height ratio (adv=0.542, lh=0.98)
DEFAULT_CHAR_ASPECT = 0.553

MONO_FONT_STACK = (
    "Consolas, 'JetBrains Mono', 'Fira Code', 'SFMono-Regular', "
    "'Liberation Mono', Menlo, monospace"
)


@dataclass(frozen=True)
class CandidatePreset:
    key: str
    title: str
    cols: int
    ramp: str
    clahe_clip: float
    gamma: float
    sharp_amount: float
    edge_weight: float
    shirt_cap: float
    face_lift: float
    bottom_mult: float
    shadow_floor: float


CANDIDATE_PRESETS: dict[str, CandidatePreset] = {
    "A": CandidatePreset(
        key="A",
        title="Candidate A — Natural Emerald ASCII (100 cols)",
        cols=100,
        ramp=RAMP_CLASSIC,
        clahe_clip=1.5,
        gamma=0.84,
        sharp_amount=0.85,
        edge_weight=0.05,
        shirt_cap=0.62,
        face_lift=1.08,
        bottom_mult=1.54,
        shadow_floor=0.09,
    ),
    "B": CandidatePreset(
        key="B",
        title="Candidate B — High Definition Emerald ASCII (180 cols)",
        cols=180,
        ramp=RAMP_EXTENDED_28,
        clahe_clip=2.2,
        gamma=0.80,
        sharp_amount=1.25,
        edge_weight=0.10,
        shirt_cap=0.58,
        face_lift=1.12,
        bottom_mult=1.54,
        shadow_floor=0.08,
    ),
    "C": CandidatePreset(
        key="C",
        title="Candidate C — Portrait-Focused Emerald ASCII (220 cols)",
        cols=220,
        ramp=RAMP_BALANCED_20,
        clahe_clip=2.1,
        gamma=0.72,
        sharp_amount=1.05,
        edge_weight=0.06,
        shirt_cap=0.50,
        face_lift=1.22,
        bottom_mult=1.38,
        shadow_floor=0.14,
    ),
    "D": CandidatePreset(
        key="D",
        title="Candidate D — Premium Neofetch ASCII (150 cols)",
        cols=150,
        ramp=RAMP_BALANCED_20,
        clahe_clip=1.8,
        gamma=0.74,
        sharp_amount=1.0,
        edge_weight=0.06,
        shirt_cap=0.52,
        face_lift=1.20,
        bottom_mult=1.46,
        shadow_floor=0.13,
    ),
}


def resolve_input_path(requested: str | None) -> Path:
    """Resolve portrait input path, falling back to existing local portrait JPEGs."""
    repo_root = Path(__file__).resolve().parent.parent
    if requested:
        candidate = Path(requested)
        if not candidate.is_absolute():
            candidate = repo_root / candidate
        if candidate.exists():
            return candidate
        raise FileNotFoundError(f"Portrait image not found: {candidate}")

    default_portrait = repo_root / "assets" / "portrait.jpg"
    if default_portrait.exists():
        return default_portrait

    assets_dir = repo_root / "assets"
    for pattern in ("IMG_*.jpg", "IMG_*.jpeg", "*.jpg", "*.jpeg", "*.png"):
        matches = sorted(assets_dir.glob(pattern))
        if matches:
            return matches[0]

    raise FileNotFoundError(
        "No portrait image found. Place your photo at assets/portrait.jpg "
        "or pass --input <path>."
    )


def detect_face_box(rgb: np.ndarray) -> tuple[int, int, int, int]:
    """Locate primary face bounding box via YCrCb+RGB skin chrominance clustering."""
    h, w = rgb.shape[:2]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    top_rgb = rgb[: int(h * 0.55), :].astype(np.int16)
    ycrcb = cv2.cvtColor(bgr[: int(h * 0.55), :], cv2.COLOR_BGR2YCrCb)

    skin = (
        (ycrcb[:, :, 1] >= 140)
        & (ycrcb[:, :, 1] <= 175)
        & (ycrcb[:, :, 2] >= 78)
        & (ycrcb[:, :, 2] <= 124)
        & (top_rgb[:, :, 0] - top_rgb[:, :, 1] >= 12)
        & (top_rgb[:, :, 0] - top_rgb[:, :, 2] >= 25)
    ).astype(np.uint8) * 255

    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, np.ones((21, 21), np.uint8))
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8))

    num_l, _, stats, _ = cv2.connectedComponentsWithStats(skin)
    if num_l <= 1:
        return (int(w * 0.35), int(h * 0.12), int(w * 0.32), int(h * 0.32))

    best_id = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    fx, fy, fw, fh, _ = stats[best_id]
    fh_face = min(int(fh), int(fw * 1.18))
    return (int(fx), int(fy), int(fw), int(fh_face))


def crop_and_segment(
    image_path: Path,
    bottom_mult: float = 1.48,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    """EXIF-orient, face-crop, and GrabCut-segment portrait onto #0D1117.

    Returns (crop_bgr, segmented_bgr, alpha_mask_float, face_box_in_crop).
    """
    with Image.open(image_path) as raw_img:
        rgb = np.array(ImageOps.exif_transpose(raw_img).convert("RGB"))

    h, w = rgb.shape[:2]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    fx, fy, fw, fh = detect_face_box(rgb)

    cx = fx + fw * 0.45
    x1 = max(0, int(cx - fw * 1.32))
    x2 = min(w, int(cx + fw * 0.96))
    y1 = max(0, int(fy - fh * 0.36))
    y2 = min(h, int(fy + fh * bottom_mult))

    crop_bgr = bgr[y1:y2, x1:x2]
    ch, cw = crop_bgr.shape[:2]
    rfx, rfy = fx - x1, fy - y1

    # GrabCut at normalized 800px height
    scale = 800.0 / ch
    sw, sh = max(64, int(round(cw * scale))), 800
    small = cv2.resize(crop_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    sfx, sfy, sfw, sfh = rfx * scale, rfy * scale, fw * scale, fh * scale

    mask = np.full((sh, sw), cv2.GC_PR_BGD, dtype=np.uint8)
    mask[:, : max(1, int(sw * 0.02))] = cv2.GC_BGD
    mask[:, min(sw - 1, int(sw * 0.97)) :] = cv2.GC_BGD
    mask[: max(1, int(sfy - sfh * 0.36)), :] = cv2.GC_BGD

    head_cx, head_cy = int(sfx + sfw * 0.46), int(sfy + sfh * 0.34)
    cv2.ellipse(
        mask,
        (head_cx, head_cy),
        (int(sfw * 0.72), int(sfh * 0.88)),
        0,
        0,
        360,
        int(cv2.GC_PR_FGD),
        -1,
    )
    pts_pr = np.array(
        [
            [int(sw * 0.03), sh],
            [int(sw * 0.08), int(sfy + sfh * 1.12)],
            [int(sfx + sfw * 0.04), int(sfy + sfh * 0.88)],
            [int(sfx + sfw * 0.88), int(sfy + sfh * 0.94)],
            [int(sw * 0.96), int(sfy + sfh * 1.25)],
            [int(sw * 0.97), sh],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(mask, [pts_pr], int(cv2.GC_PR_FGD))

    cv2.ellipse(
        mask,
        (int(sfx + sfw * 0.50), int(sfy + sfh * 0.44)),
        (int(sfw * 0.35), int(sfh * 0.45)),
        0,
        0,
        360,
        int(cv2.GC_FGD),
        -1,
    )
    pts_fg = np.array(
        [
            [int(sw * 0.18), sh],
            [int(sw * 0.24), int(sfy + sfh * 1.32)],
            [int(sfx + sfw * 0.18), int(sfy + sfh * 0.94)],
            [int(sfx + sfw * 0.74), int(sfy + sfh * 0.98)],
            [int(sw * 0.82), int(sfy + sfh * 1.38)],
            [int(sw * 0.84), sh],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(mask, [pts_fg], int(cv2.GC_FGD))

    # Color cues: cream wall & outdoor green foliage outside face/hair zone
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    wall_cue = (
        (hsv[:, :, 0] >= 15)
        & (hsv[:, :, 0] <= 38)
        & (hsv[:, :, 1] >= 35)
        & (hsv[:, :, 2] >= 135)
    )
    face_protect = np.zeros((sh, sw), dtype=np.uint8)
    cv2.ellipse(
        face_protect,
        (head_cx, head_cy),
        (int(sfw * 0.65), int(sfh * 0.84)),
        0,
        0,
        360,
        1,
        -1,
    )
    mask[wall_cue & (face_protect == 0)] = cv2.GC_BGD

    b_ch = small[:, :, 0].astype(np.int16)
    g_ch = small[:, :, 1].astype(np.int16)
    r_ch = small[:, :, 2].astype(np.int16)
    foliage_cue = (g_ch > r_ch + 3) & (g_ch > b_ch + 6)
    mask[foliage_cue & (face_protect == 0)] = cv2.GC_BGD

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(small, mask, None, bgd_model, fgd_model, 7, cv2.GC_INIT_WITH_MASK)

    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    num_l, labels, stats_fg, _ = cv2.connectedComponentsWithStats(fg)
    if num_l > 1:
        largest = 1 + int(np.argmax(stats_fg[1:, cv2.CC_STAT_AREA]))
        fg = np.where(labels == largest, 255, 0).astype(np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)
    fg_full = cv2.resize(fg, (cw, ch), interpolation=cv2.INTER_LINEAR)
    fg_blur = cv2.GaussianBlur(fg_full, (9, 9), 2.4)
    alpha = (fg_blur.astype(np.float32) / 255.0).clip(0.0, 1.0)

    bg_col = np.array([0x17, 0x11, 0x0D], dtype=np.float32)
    comp = (
        crop_bgr.astype(np.float32) * alpha[..., None]
        + bg_col * (1.0 - alpha[..., None])
    ).astype(np.uint8)

    return crop_bgr, comp, alpha, (rfx, rfy, fw, fh)


def enhance_portrait_luminance(
    seg_bgr: np.ndarray,
    alpha: np.ndarray,
    face_box: tuple[int, int, int, int],
    preset: CandidatePreset,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply face-selective tonal enhancement & white-shirt highlight compression."""
    rfx, rfy, fw, fh = face_box
    ch, cw = seg_bgr.shape[:2]

    # Luminance from LAB L-channel for perceptually accurate brightness
    lab = cv2.cvtColor(seg_bgr, cv2.COLOR_BGR2LAB)
    l_raw = lab[:, :, 0]

    # Edge-preserving smoothing on face skin while retaining crisp eyes/brows/lips
    l_smooth = cv2.bilateralFilter(l_raw, d=7, sigmaColor=24, sigmaSpace=24)

    # Controlled CLAHE for facial feature separation
    clahe = cv2.createCLAHE(clipLimit=preset.clahe_clip, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l_smooth)

    # Blend raw smoothed luminance + CLAHE (avoids harsh artifacts)
    l_mix = cv2.addWeighted(l_smooth, 0.48, l_clahe, 0.52, 0)

    # Moderate unsharp masking for facial features
    blur = cv2.GaussianBlur(l_mix, (0, 0), sigmaX=3.0)
    l_sharp = cv2.addWeighted(
        l_mix, 1.0 + preset.sharp_amount * 0.45, blur, -preset.sharp_amount * 0.45, 0
    )

    norm = l_sharp.astype(np.float32) / 255.0

    # Smooth elliptical weight mask for face & hair region (1.0 inside head, 0.0 on shirt/blazer)
    head_mask = np.zeros((ch, cw), dtype=np.float32)
    cv2.ellipse(
        head_mask,
        (int(rfx + fw * 0.48), int(rfy + fh * 0.44)),
        (int(fw * 0.60), int(fh * 0.72)),
        0,
        0,
        360,
        1.0,
        -1,
    )
    head_mask = cv2.GaussianBlur(head_mask, (0, 0), sigmaX=fw * 0.14)

    # Face-specific lift & gamma + shadow floor (prevents crushed dark eyes/cheeks)
    face_tone = np.power(np.clip(norm * preset.face_lift, 0.0, 1.0), preset.gamma)
    face_tone = preset.shadow_floor + face_tone * (1.0 - preset.shadow_floor)

    # Clothing tone: soft-knee highlight compression so white shirt never dominates face
    cloth_norm = np.power(np.clip(norm, 0.0, 1.0), 0.90)
    cap = preset.shirt_cap
    cloth_tone = np.where(
        cloth_norm <= cap,
        cloth_norm * 0.92,
        cap * 0.92 + (cloth_norm - cap) * 0.25,
    )
    cloth_tone = np.clip(cloth_tone, 0.08, 0.76)

    blended = head_mask * face_tone + (1.0 - head_mask) * cloth_tone

    # Gentle local contrast boost on facial landmarks (eyes, brows, nose, lips)
    grad_x = cv2.Sobel(norm, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(norm, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = np.sqrt(grad_x * grad_x + grad_y * grad_y)
    edge_mag = np.clip(edge_mag / (edge_mag.max() + 1e-6), 0.0, 1.0)

    # Darken fine dark feature creases slightly & brighten bright edges slightly
    dark_creases = np.where(norm < 0.36, edge_mag * preset.edge_weight * head_mask, 0.0)
    light_edges = np.where(norm >= 0.36, edge_mag * (preset.edge_weight * 0.5), 0.0)
    final_tone = np.clip(blended + light_edges - dark_creases, 0.0, 1.0)

    # Zero out background strictly where alpha == 0
    final_tone = np.where(alpha > 0.12, final_tone, 0.0)
    return final_tone, alpha


def sample_ascii_grid(
    tone_map: np.ndarray,
    alpha_map: np.ndarray,
    preset: CandidatePreset,
    aspect: float = DEFAULT_CHAR_ASPECT,
) -> list[list[tuple[str, str]]]:
    """Antialiased area-resampling of enhanced luminance & alpha into colored ASCII runs."""
    ch, cw = tone_map.shape
    cols = preset.cols
    rows = max(24, int(round((ch / cw) * cols * aspect)))

    tone_s = cv2.resize(tone_map, (cols, rows), interpolation=cv2.INTER_AREA)
    alpha_s = cv2.resize(alpha_map, (cols, rows), interpolation=cv2.INTER_AREA)

    ramp = preset.ramp
    ramp_len = len(ramp)
    pal = EMERALD_PALETTE_12
    pal_len = len(pal)

    grid: list[list[tuple[str, str]]] = []
    for r in range(rows):
        runs: list[tuple[str, str]] = []
        cur_col: str | None = None
        cur_chars: list[str] = []

        for c in range(cols):
            if alpha_s[r, c] < 0.25:
                ch_out = " "
                col_out = pal[0]
            else:
                v = float(np.clip(tone_s[r, c], 0.0, 1.0))
                # Ensure foreground hair/blazer still gets a visible low-emerald glyph
                c_idx = 1 + int(round(v * (ramp_len - 2)))
                c_idx = max(1, min(ramp_len - 1, c_idx))
                p_idx = 1 + int(round(v * (pal_len - 2)))
                p_idx = max(1, min(pal_len - 1, p_idx))
                ch_out = ramp[c_idx]
                col_out = pal[p_idx]

            if col_out == cur_col:
                cur_chars.append(ch_out)
            else:
                if cur_col is not None:
                    runs.append((cur_col, "".join(cur_chars)))
                cur_col = col_out
                cur_chars = [ch_out]

        if cur_col is not None:
            runs.append((cur_col, "".join(cur_chars)))
        grid.append(runs)

    return grid


def render_portrait_svg(
    grid: list[list[tuple[str, str]]],
    cols: int,
    label: str,
    target_display_width: float = 540.0,
    include_scanline: bool = True,
) -> str:
    """Render calibrated ASCII grid into a self-contained SVG sized for clean GitHub display."""
    pad_x = 16.0
    pad_y = 16.0
    inner_w = target_display_width - pad_x * 2
    char_advance = inner_w / cols
    font_size = round(char_advance / 0.542, 3)
    line_height = round(font_size * 0.98, 3)
    art_h = len(grid) * line_height
    svg_w = round(target_display_width, 1)
    svg_h = round(art_h + pad_y * 2 + 18.0, 1)

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {svg_w} {svg_h}" '
        f'width="{svg_w}" height="{svg_h}" role="img" '
        f'aria-label="{escape(label)}">',
        "  <defs>",
        '    <linearGradient id="pBorder" x1="0%" y1="0%" x2="100%" y2="100%">',
        '      <stop offset="0%" stop-color="#30363D"/>',
        '      <stop offset="50%" stop-color="#10B981" stop-opacity="0.65"/>',
        '      <stop offset="100%" stop-color="#34D399" stop-opacity="0.5"/>',
        "    </linearGradient>",
        '    <linearGradient id="thinScan" x1="0%" y1="0%" x2="0%" y2="100%">',
        '      <stop offset="0%" stop-color="#34D399" stop-opacity="0"/>',
        '      <stop offset="50%" stop-color="#34D399" stop-opacity="0.08"/>',
        '      <stop offset="100%" stop-color="#34D399" stop-opacity="0"/>',
        "    </linearGradient>",
        '    <clipPath id="pClip">',
        f'      <rect x="2" y="2" width="{svg_w - 4}" height="{svg_h - 4}" rx="12" ry="12"/>',
        "    </clipPath>",
        "  </defs>",
        '  <g clip-path="url(#pClip)">',
        f'    <rect x="2" y="2" width="{svg_w - 4}" height="{svg_h - 4}" fill="#0D1117"/>',
        f'    <g font-family="{MONO_FONT_STACK}" font-size="{font_size}" style="white-space:pre" xml:space="preserve">',
    ]

    for r_idx, runs in enumerate(grid):
        y = round(pad_y + (r_idx + 0.85) * line_height, 2)
        # Compute column offset of first visible foreground character so browsers never collapse leading spaces
        col_cursor = 0
        visible_runs: list[tuple[str, str]] = []
        started = False
        for col_hex, txt in runs:
            if not started:
                stripped = txt.lstrip(" ")
                leading = len(txt) - len(stripped)
                col_cursor += leading
                if not stripped:
                    continue
                started = True
                visible_runs.append((col_hex, stripped))
            else:
                visible_runs.append((col_hex, txt))

        if not visible_runs:
            continue

        row_x = round(pad_x + col_cursor * char_advance, 2)
        # Preserve any internal spaces using non-breaking space so layout never shifts
        tspans = "".join(
            f'<tspan fill="{col}">{escape(txt).replace(" ", "&#160;")}</tspan>'
            for col, txt in visible_runs
            if txt
        )
        lines.append(f'      <text x="{row_x}" y="{y}">{tspans}</text>')

    lines.append("    </g>")

    if include_scanline:
        scan_h = 8.0
        lines.extend(
            [
                f'    <rect x="2" y="-{scan_h}" width="{svg_w - 4}" height="{scan_h}" fill="url(#thinScan)">',
                f'      <animate attributeName="y" from="-{scan_h}" to="{svg_h}" dur="7.5s" repeatCount="indefinite"/>',
                "    </rect>",
            ]
        )

    lines.extend(
        [
            f'    <text x="{round(svg_w / 2, 1)}" y="{round(svg_h - 8, 2)}" text-anchor="middle" '
            f'fill="#8B949E" font-family="{MONO_FONT_STACK}" font-size="9">'
            f"{escape(label)} ({cols}x{len(grid)})</text>",
            "  </g>",
            f'  <rect x="2" y="2" width="{svg_w - 4}" height="{svg_h - 4}" rx="12" ry="12" '
            f'fill="none" stroke="url(#pBorder)" stroke-width="1.3"/>',
            "</svg>",
        ]
    )
    return "\n".join(lines) + "\n"


def render_terminal_svg(
    grid: list[list[tuple[str, str]]],
    cols: int,
) -> str:
    """Render two-column Neofetch terminal SVG embedding the calibrated ASCII portrait."""
    width = 1160
    height = 612

    panel_x = 22
    panel_y = 82
    panel_w = 514
    panel_h = 490

    pad_x = 12.0
    pad_y = 5.0
    inner_w = panel_w - pad_x * 2
    char_advance = inner_w / cols
    font_size = round(char_advance / 0.542, 3)
    line_height = round(font_size * 0.98, 3)
    art_h = len(grid) * line_height
    art_top = panel_y + max(pad_y, (panel_h - art_h) / 2.0)

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" '
        f'aria-label="Piyush Samanta Neofetch-inspired Emerald Nexus Developer Terminal">',
        "  <defs>",
        '    <linearGradient id="termBg" x1="0%" y1="0%" x2="100%" y2="100%">',
        '      <stop offset="0%" stop-color="#0D1117"/>',
        '      <stop offset="72%" stop-color="#0D1117"/>',
        '      <stop offset="100%" stop-color="#081C16"/>',
        "    </linearGradient>",
        '    <linearGradient id="termHeader" x1="0%" y1="0%" x2="100%" y2="0%">',
        '      <stop offset="0%" stop-color="#161B22"/>',
        '      <stop offset="100%" stop-color="#111C1B"/>',
        "    </linearGradient>",
        '    <linearGradient id="termBorder" x1="0%" y1="0%" x2="100%" y2="100%">',
        '      <stop offset="0%" stop-color="#30363D"/>',
        '      <stop offset="50%" stop-color="#10B981" stop-opacity="0.65"/>',
        '      <stop offset="100%" stop-color="#34D399" stop-opacity="0.55"/>',
        "    </linearGradient>",
        '    <linearGradient id="portraitScan" x1="0%" y1="0%" x2="0%" y2="100%">',
        '      <stop offset="0%" stop-color="#34D399" stop-opacity="0"/>',
        '      <stop offset="50%" stop-color="#34D399" stop-opacity="0.07"/>',
        '      <stop offset="100%" stop-color="#34D399" stop-opacity="0"/>',
        "    </linearGradient>",
        '    <filter id="termGlow" x="-25%" y="-25%" width="150%" height="150%">',
        '      <feGaussianBlur stdDeviation="2.5" result="blur"/>',
        "      <feMerge>",
        '        <feMergeNode in="blur"/>',
        '        <feMergeNode in="SourceGraphic"/>',
        "      </feMerge>",
        "    </filter>",
        '    <clipPath id="termClip">',
        f'      <rect x="4" y="4" width="{width - 8}" height="{height - 8}" rx="14" ry="14"/>',
        "    </clipPath>",
        '    <clipPath id="panelClip">',
        f'      <rect x="{panel_x}" y="{panel_y}" width="{panel_w}" height="{panel_h}" rx="10" ry="10"/>',
        "    </clipPath>",
        "  </defs>",
        "",
        '  <g clip-path="url(#termClip)">',
        f'    <rect x="4" y="4" width="{width - 8}" height="{height - 8}" fill="url(#termBg)"/>',
        "",
        "    <!-- Titlebar -->",
        f'    <rect x="4" y="4" width="{width - 8}" height="38" fill="url(#termHeader)"/>',
        f'    <line x1="4" y1="42" x2="{width - 4}" y2="42" stroke="#30363D" stroke-width="1"/>',
        '    <circle cx="28" cy="23" r="6" fill="#FF5F56"/>',
        '    <circle cx="48" cy="23" r="6" fill="#FFBD2E"/>',
        '    <circle cx="68" cy="23" r="6" fill="#27C93F"/>',
        f'    <text x="{width // 2}" y="27" text-anchor="middle" fill="#E6EDF3" font-family="{MONO_FONT_STACK}" font-size="12.5" font-weight="700" letter-spacing="1">PIYUSH@GITHUB ~ NEOFETCH</text>',
        '    <rect x="1002" y="12" width="136" height="22" rx="5" fill="#0D1117" stroke="#065F46" stroke-width="1"/>',
        '    <text x="1070" y="27" text-anchor="middle" fill="#34D399" font-family="{MONO_FONT_STACK}" font-size="10.5" font-weight="600">EMERALD NEXUS 2.0</text>',
        "",
        "    <!-- Command Line -->",
        f'    <text x="26" y="66" font-family="{MONO_FONT_STACK}" font-size="13">'
        '<tspan fill="#34D399" font-weight="700">piyush@github</tspan>'
        '<tspan fill="#8B949E">:</tspan>'
        '<tspan fill="#10B981" font-weight="700">~</tspan>'
        '<tspan fill="#8B949E">$ </tspan>'
        '<tspan fill="#E6EDF3" font-weight="600">neofetch</tspan>'
        "</text>",
        "",
        "    <!-- Left Column: Calibrated High-Definition Emerald ASCII Portrait -->",
        f'    <rect x="{panel_x}" y="{panel_y}" width="{panel_w}" height="{panel_h}" rx="10" fill="#0D1117" stroke="#065F46" stroke-width="1.1"/>',
        '    <g clip-path="url(#panelClip)">',
        f'      <g font-family="{MONO_FONT_STACK}" font-size="{font_size}" style="white-space:pre" xml:space="preserve">',
    ]

    for r_idx, runs in enumerate(grid):
        y = round(art_top + (r_idx + 0.85) * line_height, 2)
        col_cursor = 0
        visible_runs: list[tuple[str, str]] = []
        started = False
        for col_hex, txt in runs:
            if not started:
                stripped = txt.lstrip(" ")
                col_cursor += len(txt) - len(stripped)
                if not stripped:
                    continue
                started = True
                visible_runs.append((col_hex, stripped))
            else:
                visible_runs.append((col_hex, txt))

        if not visible_runs:
            continue

        row_x = round(panel_x + pad_x + col_cursor * char_advance, 2)
        tspans = "".join(
            f'<tspan fill="{col}">{escape(txt).replace(" ", "&#160;")}</tspan>'
            for col, txt in visible_runs
            if txt
        )
        lines.append(f'        <text x="{row_x}" y="{y}">{tspans}</text>')

    scan_h = 7.0
    lines.extend(
        [
            "      </g>",
            "      <!-- Subtle thin portrait scanline (7% opacity) -->",
            f'      <rect x="{panel_x}" y="{panel_y - scan_h}" width="{panel_w}" height="{scan_h}" fill="url(#portraitScan)">',
            f'        <animate attributeName="y" from="{panel_y - scan_h}" to="{panel_y + panel_h}" dur="7.5s" repeatCount="indefinite"/>',
            "      </rect>",
            "    </g>",
            "",
            "    <!-- Right Column: Neofetch System and Development Info -->",
            f'    <g font-family="{MONO_FONT_STACK}">',
            '      <text x="562" y="106" font-size="16" font-weight="700">'
            '<tspan fill="#34D399">piyush</tspan>'
            '<tspan fill="#8B949E" font-weight="400">@</tspan>'
            '<tspan fill="#10B981">github</tspan>'
            "</text>",
            '      <line x1="562" y1="117" x2="1134" y2="117" stroke="#30363D" stroke-width="1"/>',
            '      <line x1="562" y1="117" x2="704" y2="117" stroke="#10B981" stroke-width="1.6"/>',
            "",
            "      <!-- System Information Section -->",
            '      <text x="562" y="143" fill="#34D399" font-size="12" font-weight="700" letter-spacing="1.2">SYSTEM INFORMATION</text>',
            '      <line x1="562" y1="150" x2="1134" y2="150" stroke="#161B22" stroke-width="1"/>',
        ]
    )

    sys_rows = [
        ("OS", "Windows 11"),
        ("Host", "HP EliteBook 6 G1a"),
        ("CPU", "AMD Ryzen AI 7 350"),
        ("GPU", "AMD Radeon 860M Graphics"),
        ("Memory", "32 GB RAM"),
        ("IDE", "Visual Studio Code / Antigravity"),
    ]
    y_cursor = 172
    for key, val in sys_rows:
        lines.extend(
            [
                f'      <text x="562" y="{y_cursor}" fill="#10B981" font-size="13" font-weight="700">{escape(key)}</text>',
                f'      <text x="664" y="{y_cursor}" fill="#8B949E" font-size="13">:</text>',
                f'      <text x="680" y="{y_cursor}" fill="#E6EDF3" font-size="13">{escape(val)}</text>',
            ]
        )
        y_cursor += 23

    lines.extend(
        [
            "",
            "      <!-- Development Section -->",
            '      <text x="562" y="324" fill="#34D399" font-size="12" font-weight="700" letter-spacing="1.2">DEVELOPMENT</text>',
            '      <line x1="562" y1="331" x2="1134" y2="331" stroke="#161B22" stroke-width="1"/>',
        ]
    )

    dev_rows = [
        ("Languages", "C, Python, JavaScript"),
        ("Frontend", "HTML5, CSS3, React, Tailwind CSS"),
        ("Backend", "Node.js"),
        ("Database", "MySQL, MongoDB"),
        ("Tools", "Git, GitHub, VS Code, Antigravity, Vercel"),
        ("Education", "B.Tech CSE · KIIT University"),
        ("Graduation", "2029"),
        ("Focus", "Full Stack Development · DSA"),
    ]
    y_cursor = 353
    for key, val in dev_rows:
        lines.extend(
            [
                f'      <text x="562" y="{y_cursor}" fill="#10B981" font-size="13" font-weight="700">{escape(key)}</text>',
                f'      <text x="664" y="{y_cursor}" fill="#8B949E" font-size="13">:</text>',
                f'      <text x="680" y="{y_cursor}" fill="#E6EDF3" font-size="13">{escape(val)}</text>',
            ]
        )
        y_cursor += 23

    lines.extend(
        [
            f'      <text x="562" y="{y_cursor}" fill="#10B981" font-size="13" font-weight="700">Status</text>',
            f'      <text x="664" y="{y_cursor}" fill="#8B949E" font-size="13">:</text>',
            f'      <circle cx="686" cy="{y_cursor - 4}" r="4.2" fill="#34D399" filter="url(#termGlow)">',
            '        <animate attributeName="opacity" values="1;0.3;1" dur="1.9s" repeatCount="indefinite"/>',
            "      </circle>",
            f'      <text x="699" y="{y_cursor}" fill="#A7F3D0" font-size="13" font-weight="600">Learning &amp; Building</text>',
        ]
    )

    swatches = ["#0D1117", "#161B22", "#065F46", "#10B981", "#34D399", "#A7F3D0", "#E6EDF3"]
    lines.append('      <g transform="translate(562, 558)">')
    for idx, col in enumerate(swatches):
        lines.append(
            f'        <rect x="{idx * 34}" y="0" width="28" height="13" rx="3" fill="{col}" stroke="#30363D" stroke-width="0.8"/>'
        )
    lines.append("      </g>")
    lines.append("    </g>")

    lines.extend(
        [
            "",
            "    <!-- Footer Prompt and GitHub Handle -->",
            f'    <line x1="4" y1="578" x2="{width - 4}" y2="578" stroke="#161B22" stroke-width="1"/>',
            f'    <g font-family="{MONO_FONT_STACK}" font-size="12">',
            '      <text x="26" y="598">'
            '<tspan fill="#34D399" font-weight="700">piyush@github</tspan>'
            '<tspan fill="#8B949E">:</tspan>'
            '<tspan fill="#10B981" font-weight="700">~</tspan>'
            '<tspan fill="#8B949E">$ </tspan>'
            "</text>",
            '      <rect x="148" y="586" width="8.5" height="14" rx="1.5" fill="#34D399">',
            '        <animate attributeName="opacity" values="1;1;0;0;1" dur="1.1s" repeatCount="indefinite"/>',
            "      </rect>",
            '      <text x="1134" y="598" text-anchor="end" fill="#8B949E">github.com/piyushsamanta10-cmd</text>',
            "    </g>",
            "  </g>",
            f'  <rect x="4" y="4" width="{width - 8}" height="{height - 8}" rx="14" ry="14" fill="none" stroke="url(#termBorder)" stroke-width="1.4"/>',
            "</svg>",
        ]
    )
    return "\n".join(lines) + "\n"


def generate_candidates(
    src_path: Path,
    preview_dir: Path,
) -> dict[str, tuple[Path, int, int, int]]:
    """Generate cropped/segmented PNGs and all 4 candidate SVGs (A, B, C, D)."""
    preview_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, tuple[Path, int, int, int]] = {}

    # Save cropped & background-removed PNG previews using Candidate D crop framing
    crop_bgr, seg_bgr, _, _ = crop_and_segment(src_path, bottom_mult=1.48)
    cv2.imwrite(str(preview_dir / "cropped_original.png"), crop_bgr)
    cv2.imwrite(str(preview_dir / "cropped_segmented.png"), seg_bgr)

    for key in ("A", "B", "C", "D"):
        preset = CANDIDATE_PRESETS[key]
        _, s_bgr, alpha, fbox = crop_and_segment(src_path, bottom_mult=preset.bottom_mult)
        tone_map, alpha_map = enhance_portrait_luminance(s_bgr, alpha, fbox, preset)
        grid = sample_ascii_grid(tone_map, alpha_map, preset)
        svg_str = render_portrait_svg(
            grid=grid,
            cols=preset.cols,
            label=preset.title,
            target_display_width=540.0,
            include_scanline=True,
        )
        out_svg = preview_dir / f"candidate_{key.lower()}.svg"
        out_svg.write_text(svg_str, encoding="utf-8")
        results[key] = (out_svg, preset.cols, len(grid), len(svg_str))
        print(
            f"Candidate {key}: {out_svg.name} | {preset.cols}x{len(grid)} | {len(svg_str)} B"
        )

    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Emerald Nexus ASCII portrait candidates and SVGs."
    )
    parser.add_argument("--input", default=None, help="Source portrait path")
    parser.add_argument(
        "--candidates-dir",
        default=None,
        help="Generate all 4 candidate SVGs + segmented previews into directory",
    )
    parser.add_argument(
        "--preset",
        choices=("A", "B", "C", "D"),
        default="B",
        help="Preset variant when generating production assets (default: B)",
    )
    parser.add_argument("--output", default=None, help="Production ascii-portrait.svg path")
    parser.add_argument(
        "--terminal-out",
        default=None,
        help="Optional Neofetch terminal.svg output path (e.g. assets/terminal.svg)",
    )
    args = parser.parse_args()

    src_path = resolve_input_path(args.input)
    repo_root = Path(__file__).resolve().parent.parent

    if args.candidates_dir:
        out_dir = Path(args.candidates_dir)
        if not out_dir.is_absolute():
            out_dir = repo_root / out_dir
        generate_candidates(src_path, out_dir)
        return

    preset = CANDIDATE_PRESETS[args.preset]
    _, s_bgr, alpha, fbox = crop_and_segment(src_path, bottom_mult=preset.bottom_mult)
    tone_map, alpha_map = enhance_portrait_luminance(s_bgr, alpha, fbox, preset)
    grid = sample_ascii_grid(tone_map, alpha_map, preset)

    out_path = Path(args.output) if args.output else repo_root / "assets" / "ascii-portrait.svg"
    if not out_path.is_absolute():
        out_path = repo_root / out_path
    svg_str = render_portrait_svg(
        grid=grid,
        cols=preset.cols,
        label="PIYUSH SAMANTA // EMERALD ASCII",
        target_display_width=540.0,
        include_scanline=True,
    )
    out_path.write_text(svg_str, encoding="utf-8")
    print(f"Generated {out_path} ({preset.cols}x{len(grid)}, {len(svg_str)} B)")

    if args.terminal_out:
        term_path = Path(args.terminal_out)
        if not term_path.is_absolute():
            term_path = repo_root / term_path
        term_svg = render_terminal_svg(grid=grid, cols=preset.cols)
        term_path.write_text(term_svg, encoding="utf-8")
        print(f"Generated {term_path} ({preset.cols}x{len(grid)}, {len(term_svg)} B)")


if __name__ == "__main__":
    main()
