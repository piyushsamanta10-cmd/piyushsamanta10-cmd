#!/usr/bin/env python3
"""Generate a self-contained, multi-shade Emerald Nexus ASCII portrait SVG.

Usage:
    python scripts/generate_ascii_portrait.py
    python scripts/generate_ascii_portrait.py --input assets/portrait.jpg --cols 120
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable
from xml.sax.saxutils import escape

from PIL import Image, ImageEnhance, ImageFilter, ImageOps

# Ordered from darkest to brightest (positive luminance on #0D1117 background)
ASCII_RAMP = " .,:;-=+*#%@W"

# 6-tier Emerald Nexus shade palette (dark -> bright highlight)
EMERALD_PALETTE = (
    "#064E3B",
    "#065F46",
    "#059669",
    "#10B981",
    "#34D399",
    "#A7F3D0",
)

MONO_FONT_STACK = (
    "'JetBrains Mono', 'Fira Code', 'SFMono-Regular', "
    "Consolas, 'Liberation Mono', Menlo, monospace"
)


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

    # Fallback to user-provided local camera portrait if portrait.jpg is absent
    assets_dir = repo_root / "assets"
    for pattern in ("IMG_*.jpg", "IMG_*.jpeg", "*.jpg", "*.jpeg", "*.png"):
        matches = sorted(assets_dir.glob(pattern))
        if matches:
            return matches[0]

    raise FileNotFoundError(
        "No portrait image found. Place your photo at assets/portrait.jpg "
        "or pass --input <path>."
    )


def _get_pixels(image: Image.Image) -> list[int]:
    """Return flattened grayscale pixel list compatible with Pillow 12–14+."""
    if hasattr(image, "get_flattened_data"):
        return list(image.get_flattened_data())
    return list(image.getdata())


def build_ascii_rows(
    image_path: Path,
    cols: int = 120,
    aspect: float = 0.47,
    crop_box: tuple[float, float, float, float] = (0.24, 0.04, 0.85, 0.56),
    contrast: float = 1.4,
    sharpness: float = 1.8,
    gamma: float = 0.82,
) -> list[list[tuple[str, str]]]:
    """Load, EXIF-orient, crop, enhance, and map an image to colored ASCII runs."""
    with Image.open(image_path) as raw_img:
        img = ImageOps.exif_transpose(raw_img).convert("RGB")

    width, height = img.size
    left_f, top_f, right_f, bottom_f = crop_box
    cropped = img.crop(
        (
            int(width * left_f),
            int(height * top_f),
            int(width * right_f),
            int(height * bottom_f),
        )
    )

    gray = ImageOps.grayscale(cropped)
    # Blend gentle histogram equalization with local contrast so facial midtones read smoothly
    eq = ImageOps.equalize(gray)
    gray = Image.blend(ImageOps.autocontrast(gray, cutoff=1.5), eq, 0.35)
    gray = gray.filter(ImageFilter.UnsharpMask(radius=8, percent=80, threshold=3))
    gray = gray.filter(ImageFilter.UnsharpMask(radius=1.5, percent=110, threshold=2))
    gray = ImageEnhance.Contrast(gray).enhance(contrast)
    gray = ImageEnhance.Sharpness(gray).enhance(sharpness)

    c_w, c_h = gray.size
    rows_count = max(24, int(round((c_h / c_w) * cols * aspect)))
    resized = gray.resize((cols, rows_count), Image.Resampling.LANCZOS)
    edges = resized.filter(ImageFilter.FIND_EDGES)

    pixels = _get_pixels(resized)
    edge_pixels = _get_pixels(edges)
    ramp_len = len(ASCII_RAMP)
    pal_len = len(EMERALD_PALETTE)

    grid: list[list[tuple[str, str]]] = []
    for r in range(rows_count):
        row_offset = r * cols
        # Group adjacent characters with identical hex color into <tspan> runs
        runs: list[tuple[str, str]] = []
        current_color: str | None = None
        current_chars: list[str] = []

        for c in range(cols):
            val = pixels[row_offset + c]
            edge_val = edge_pixels[row_offset + c]

            # Center-weighted elliptical portrait focus suppresses noisy outer background
            dx = (c / max(1, cols - 1)) * 2.0 - 1.0
            dy = (r / max(1, rows_count - 1)) * 2.0 - 1.0
            dist = (dx * dx * 0.95) + ((dy - 0.05) * (dy - 0.05) * 0.65)

            norm = (val / 255.0) ** gamma
            # Subtle edge definition without breaking facial skin gradients
            norm = min(1.0, norm + (edge_val / 255.0) * 0.08)

            # Attenuate outer background so head & shoulders remain the clear focal point
            if dist > 0.52:
                atten = max(0.18, 1.0 - (dist - 0.52) * 1.15)
                norm *= atten

            norm = max(0.0, min(1.0, norm))
            char_idx = min(ramp_len - 1, int(norm * (ramp_len - 1) + 0.35))
            color_idx = min(pal_len - 1, int(norm * (pal_len - 1) + 0.35))

            ch = ASCII_RAMP[char_idx]
            color = EMERALD_PALETTE[color_idx]

            if color == current_color:
                current_chars.append(ch)
            else:
                if current_color is not None:
                    runs.append((current_color, "".join(current_chars)))
                current_color = color
                current_chars = [ch]

        if current_color is not None:
            runs.append((current_color, "".join(current_chars)))
        grid.append(runs)

    return grid


def render_svg(
    grid: list[list[tuple[str, str]]],
    cols: int,
    font_size: float = 8.2,
    line_height: float = 9.4,
    padding_x: float = 20.0,
    padding_y: float = 22.0,
    include_scanline: bool = True,
) -> str:
    """Render colored ASCII runs into a self-contained XML-valid SVG document."""
    char_advance = font_size * 0.602
    art_width = cols * char_advance
    art_height = len(grid) * line_height
    svg_width = round(art_width + padding_x * 2, 1)
    svg_height = round(art_height + padding_y * 2 + 18, 1)

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {svg_width} {svg_height}" '
        f'width="{svg_width}" height="{svg_height}" role="img" '
        f'aria-label="Emerald Nexus ASCII portrait of Piyush Samanta">',
        "  <defs>",
        '    <linearGradient id="portraitBorder" x1="0%" y1="0%" x2="100%" y2="100%">',
        '      <stop offset="0%" stop-color="#30363D"/>',
        '      <stop offset="50%" stop-color="#10B981" stop-opacity="0.65"/>',
        '      <stop offset="100%" stop-color="#34D399" stop-opacity="0.5"/>',
        "    </linearGradient>",
        '    <linearGradient id="scanGrad" x1="0%" y1="0%" x2="0%" y2="100%">',
        '      <stop offset="0%" stop-color="#34D399" stop-opacity="0"/>',
        '      <stop offset="50%" stop-color="#34D399" stop-opacity="0.18"/>',
        '      <stop offset="100%" stop-color="#34D399" stop-opacity="0"/>',
        "    </linearGradient>",
        '    <clipPath id="portraitClip">',
        f'      <rect x="2" y="2" width="{svg_width - 4}" height="{svg_height - 4}" rx="12" ry="12"/>',
        "    </clipPath>",
        "  </defs>",
        '  <g clip-path="url(#portraitClip)">',
        f'    <rect x="2" y="2" width="{svg_width - 4}" height="{svg_height - 4}" fill="#0D1117"/>',
        f'    <g font-family="{MONO_FONT_STACK}" font-size="{font_size}" xml:space="preserve">',
    ]

    for row_idx, runs in enumerate(grid):
        y = round(padding_y + (row_idx + 0.85) * line_height, 2)
        tspans = "".join(
            f'<tspan fill="{color}">{escape(text)}</tspan>'
            for color, text in runs
            if text
        )
        lines.append(f'      <text x="{padding_x}" y="{y}">{tspans}</text>')

    lines.append("    </g>")

    if include_scanline:
        scan_h = 26
        lines.extend(
            [
                f'    <rect x="2" y="-{scan_h}" width="{svg_width - 4}" height="{scan_h}" fill="url(#scanGrad)">',
                f'      <animate attributeName="y" from="-{scan_h}" to="{svg_height}" dur="6.5s" repeatCount="indefinite"/>',
                "    </rect>",
            ]
        )

    footer_y = round(svg_height - 10, 2)
    lines.extend(
        [
            f'    <text x="{round(svg_width / 2, 1)}" y="{footer_y}" text-anchor="middle" '
            f'fill="#8B949E" font-family="{MONO_FONT_STACK}" font-size="9.5">'
            f"PIYUSH SAMANTA // ASCII MATRIX RENDER ({cols}x{len(grid)})</text>",
            "  </g>",
            f'  <rect x="2" y="2" width="{svg_width - 4}" height="{svg_height - 4}" rx="12" ry="12" '
            f'fill="none" stroke="url(#portraitBorder)" stroke-width="1.3"/>',
            "</svg>",
        ]
    )
    return "\n".join(lines) + "\n"


def render_terminal_svg(
    grid: list[list[tuple[str, str]]],
    cols: int,
) -> str:
    """Render the full 2-column Neofetch terminal SVG embedding the real ASCII portrait."""
    width = 1100
    height = 540
    font_size = 6.9
    line_height = 8.1
    char_adv = font_size * 0.602
    art_w = cols * char_adv
    panel_x = 24
    panel_y = 84
    panel_w = 468
    panel_h = 412
    art_x = round(panel_x + (panel_w - art_w) / 2, 1)
    art_start_y = 98.0

    # Faint decorative digital rain columns behind outer edges of portrait panel
    rain_cols = [
        (36, 9, "10110010", "7.5s", "0s"),
        (58, 8.5, "0x50{}[]", "9.2s", "-3s"),
        (442, 8.5, "01001101", "8.4s", "-1.5s"),
        (466, 9, "$>_10101", "7.8s", "-4s"),
    ]

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" '
        f'aria-label="Piyush Samanta Neofetch-inspired Emerald Nexus Developer Terminal">',
        "  <defs>",
        '    <linearGradient id="termBg" x1="0%" y1="0%" x2="100%" y2="100%">',
        '      <stop offset="0%" stop-color="#0D1117"/>',
        '      <stop offset="70%" stop-color="#0D1117"/>',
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
        '      <stop offset="50%" stop-color="#34D399" stop-opacity="0.16"/>',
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
        f'    <rect x="942" y="12" width="136" height="22" rx="5" fill="#0D1117" stroke="#065F46" stroke-width="1"/>',
        f'    <text x="1010" y="27" text-anchor="middle" fill="#34D399" font-family="{MONO_FONT_STACK}" font-size="10.5" font-weight="600">EMERALD NEXUS 2.0</text>',
        "",
        "    <!-- Command Line -->",
        f'    <text x="26" y="68" font-family="{MONO_FONT_STACK}" font-size="13">'
        '<tspan fill="#34D399" font-weight="700">piyush@github</tspan>'
        '<tspan fill="#8B949E">:</tspan>'
        '<tspan fill="#10B981" font-weight="700">~</tspan>'
        '<tspan fill="#8B949E">$ </tspan>'
        '<tspan fill="#E6EDF3" font-weight="600">neofetch</tspan>'
        "</text>",
        "",
        "    <!-- Left Column: Personalized Emerald ASCII Portrait -->",
        f'    <rect x="{panel_x}" y="{panel_y}" width="{panel_w}" height="{panel_h}" rx="10" fill="#0A0F14" stroke="#065F46" stroke-width="1.1"/>',
        '    <g clip-path="url(#panelClip)">',
        "      <!-- Faint ambient digital rain at outer portrait edges -->",
    ]

    for rx_pos, r_size, glyphs, dur, begin in rain_cols:
        lines.append(
            f'      <text x="{rx_pos}" y="90" fill="#065F46" opacity="0.32" font-family="{MONO_FONT_STACK}" font-size="{r_size}">'
            f'{escape(glyphs)}'
            f'<animate attributeName="y" from="75" to="505" dur="{dur}" begin="{begin}" repeatCount="indefinite"/>'
            f"</text>"
        )

    lines.append(f'      <g font-family="{MONO_FONT_STACK}" font-size="{font_size}" xml:space="preserve">')
    for row_idx, runs in enumerate(grid):
        y = round(art_start_y + row_idx * line_height, 2)
        tspans = "".join(
            f'<tspan fill="{color}">{escape(text)}</tspan>'
            for color, text in runs
            if text
        )
        lines.append(f'        <text x="{art_x}" y="{y}">{tspans}</text>')
    lines.append("      </g>")

    lines.extend(
        [
            "      <!-- Subtle portrait scanline -->",
            f'      <rect x="{panel_x}" y="{panel_y - 24}" width="{panel_w}" height="24" fill="url(#portraitScan)">',
            f'        <animate attributeName="y" from="{panel_y - 24}" to="{panel_y + panel_h}" dur="7s" repeatCount="indefinite"/>',
            "      </rect>",
            "    </g>",
            "",
            "    <!-- Right Column: Neofetch System and Development Info -->",
            f'    <g font-family="{MONO_FONT_STACK}">',
            '      <text x="518" y="102" font-size="15.5" font-weight="700">'
            '<tspan fill="#34D399">piyush</tspan>'
            '<tspan fill="#8B949E" font-weight="400">@</tspan>'
            '<tspan fill="#10B981">github</tspan>'
            "</text>",
            '      <line x1="518" y1="112" x2="1072" y2="112" stroke="#30363D" stroke-width="1"/>',
            '      <line x1="518" y1="112" x2="660" y2="112" stroke="#10B981" stroke-width="1.6"/>',
            "",
            "      <!-- System Information Section -->",
            '      <text x="518" y="134" fill="#34D399" font-size="11.5" font-weight="700" letter-spacing="1.2">SYSTEM INFORMATION</text>',
            '      <line x1="518" y1="140" x2="1072" y2="140" stroke="#161B22" stroke-width="1"/>',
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
    y_cursor = 158
    for key, val in sys_rows:
        lines.extend(
            [
                f'      <text x="518" y="{y_cursor}" fill="#10B981" font-size="12.5" font-weight="700">{escape(key)}</text>',
                f'      <text x="614" y="{y_cursor}" fill="#8B949E" font-size="12.5">:</text>',
                f'      <text x="630" y="{y_cursor}" fill="#E6EDF3" font-size="12.5">{escape(val)}</text>',
            ]
        )
        y_cursor += 20

    lines.extend(
        [
            "",
            "      <!-- Development Section -->",
            '      <text x="518" y="286" fill="#34D399" font-size="11.5" font-weight="700" letter-spacing="1.2">DEVELOPMENT</text>',
            '      <line x1="518" y1="292" x2="1072" y2="292" stroke="#161B22" stroke-width="1"/>',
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
    y_cursor = 310
    for key, val in dev_rows:
        lines.extend(
            [
                f'      <text x="518" y="{y_cursor}" fill="#10B981" font-size="12.5" font-weight="700">{escape(key)}</text>',
                f'      <text x="614" y="{y_cursor}" fill="#8B949E" font-size="12.5">:</text>',
                f'      <text x="630" y="{y_cursor}" fill="#E6EDF3" font-size="12.5">{escape(val)}</text>',
            ]
        )
        y_cursor += 20

    # Status row with pulsing green indicator
    lines.extend(
        [
            f'      <text x="518" y="{y_cursor}" fill="#10B981" font-size="12.5" font-weight="700">Status</text>',
            f'      <text x="614" y="{y_cursor}" fill="#8B949E" font-size="12.5">:</text>',
            f'      <circle cx="636" cy="{y_cursor - 4}" r="4" fill="#34D399" filter="url(#termGlow)">',
            '        <animate attributeName="opacity" values="1;0.3;1" dur="1.9s" repeatCount="indefinite"/>',
            "      </circle>",
            f'      <text x="648" y="{y_cursor}" fill="#A7F3D0" font-size="12.5" font-weight="600">Learning &amp; Building</text>',
        ]
    )

    # Color swatches
    swatches = ["#0D1117", "#161B22", "#065F46", "#10B981", "#34D399", "#A7F3D0", "#E6EDF3"]
    lines.append('      <g transform="translate(518, 484)">')
    for idx, col in enumerate(swatches):
        lines.append(
            f'        <rect x="{idx * 32}" y="0" width="26" height="12" rx="3" fill="{col}" stroke="#30363D" stroke-width="0.8"/>'
        )
    lines.append("      </g>")
    lines.append("    </g>")

    # Terminal Footer Bar
    lines.extend(
        [
            "",
            "    <!-- Footer Prompt and GitHub Handle -->",
            f'    <line x1="4" y1="504" x2="{width - 4}" y2="504" stroke="#161B22" stroke-width="1"/>',
            f'    <g font-family="{MONO_FONT_STACK}" font-size="12">',
            '      <text x="26" y="525">'
            '<tspan fill="#34D399" font-weight="700">piyush@github</tspan>'
            '<tspan fill="#8B949E">:</tspan>'
            '<tspan fill="#10B981" font-weight="700">~</tspan>'
            '<tspan fill="#8B949E">$ </tspan>'
            "</text>",
            '      <rect x="148" y="513" width="8.5" height="14" rx="1.5" fill="#34D399">',
            '        <animate attributeName="opacity" values="1;1;0;0;1" dur="1.1s" repeatCount="indefinite"/>',
            "      </rect>",
            f'      <text x="1072" y="525" text-anchor="end" fill="#8B949E">github.com/piyushsamanta10-cmd</text>',
            "    </g>",
            "  </g>",
            f'  <rect x="4" y="4" width="{width - 8}" height="{height - 8}" rx="14" ry="14" fill="none" stroke="url(#termBorder)" stroke-width="1.4"/>',
            "</svg>",
        ]
    )
    return "\n".join(lines) + "\n"


def parse_crop(value: str) -> tuple[float, float, float, float]:
    """Parse comma-separated normalized crop box (left,top,right,bottom)."""
    parts = [float(p.strip()) for p in value.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("Crop must have 4 comma-separated floats.")
    return (parts[0], parts[1], parts[2], parts[3])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate an Emerald Nexus ASCII portrait SVG from a local photograph."
    )
    parser.add_argument("--input", default=None, help="Path to source photograph (default: assets/portrait.jpg)")
    parser.add_argument("--output", default="assets/ascii-portrait.svg", help="Output SVG path")
    parser.add_argument("--cols", type=int, default=116, help="Number of ASCII character columns (100-150)")
    parser.add_argument("--aspect", type=float, default=0.47, help="Monospace width/height ratio correction")
    parser.add_argument("--crop", type=parse_crop, default=(0.24, 0.04, 0.85, 0.56), help="Normalized crop box")
    parser.add_argument("--contrast", type=float, default=1.4, help="Contrast multiplier")
    parser.add_argument("--sharpness", type=float, default=1.8, help="Sharpness multiplier")
    parser.add_argument("--gamma", type=float, default=0.78, help="Luminance gamma")
    parser.add_argument("--no-scanline", action="store_true", help="Disable animated scanline overlay")
    parser.add_argument("--terminal-out", default=None, help="Optional path to regenerate Neofetch terminal SVG (e.g. assets/terminal.svg)")
    parser.add_argument("--terminal-cols", type=int, default=102, help="ASCII column width embedded inside terminal.svg")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    src_path = resolve_input_path(args.input)
    out_path = Path(args.output)
    if not out_path.is_absolute():
        out_path = repo_root / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    grid = build_ascii_rows(
        image_path=src_path,
        cols=args.cols,
        aspect=args.aspect,
        crop_box=args.crop,
        contrast=args.contrast,
        sharpness=args.sharpness,
        gamma=args.gamma,
    )
    svg_content = render_svg(
        grid=grid,
        cols=args.cols,
        include_scanline=not args.no_scanline,
    )
    out_path.write_text(svg_content, encoding="utf-8")
    print(f"Generated {out_path} from {src_path.name} ({args.cols}x{len(grid)}, {len(svg_content)} bytes)")

    if args.terminal_out:
        term_path = Path(args.terminal_out)
        if not term_path.is_absolute():
            term_path = repo_root / term_path
        term_grid = build_ascii_rows(
            image_path=src_path,
            cols=args.terminal_cols,
            aspect=args.aspect,
            crop_box=args.crop,
            contrast=args.contrast,
            sharpness=args.sharpness,
            gamma=args.gamma,
        )
        term_svg = render_terminal_svg(grid=term_grid, cols=args.terminal_cols)
        term_path.write_text(term_svg, encoding="utf-8")
        print(f"Generated {term_path} ({args.terminal_cols}x{len(term_grid)}, {len(term_svg)} bytes)")


if __name__ == "__main__":
    main()
