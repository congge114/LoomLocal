"""Generate macOS AppIcon.iconset PNGs for LoomLocal.app using Pillow."""
from __future__ import annotations

import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw


def draw_icon(size: int) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    pad = int(size * 0.08)
    radius = int(size * 0.22)
    box = [pad, pad, size - pad, size - pad]

    # Deep Slate Observatory rounded squircle base
    draw.rounded_rectangle(box, radius=radius, fill=(17, 25, 40, 255))

    # Subtle top sheen gradient band
    inner = [pad + 2, pad + 2, size - pad - 2, size - pad - 2]
    draw.rounded_rectangle(
        inner,
        radius=max(1, radius - 2),
        outline=(96, 165, 250, 110),
        width=max(2, size // 64),
    )

    cx = size * 0.50
    cy = size * 0.50

    # Cross-modal constellation edges (Code, Markdown, PDF, Image)
    ring_r = size * 0.255
    nodes = [
        (0, (59, 130, 246, 255)),     # Code - Cobalt
        (90, (20, 184, 166, 255)),    # Markdown - Teal
        (180, (234, 88, 12, 255)),    # PDF - Rust
        (270, (139, 92, 246, 255)),   # Image - Iris
    ]
    edge_w = max(2, int(size * 0.022))

    pts = []
    for deg, color in nodes:
        rad = math.radians(deg - 45)
        nx = cx + math.cos(rad) * ring_r
        ny = cy + math.sin(rad) * ring_r
        pts.append((nx, ny, color))
        draw.line([(cx, cy), (nx, ny)], fill=(148, 163, 184, 175), width=edge_w)

    # Outer orbital ring
    orbit = [cx - ring_r, cy - ring_r, cx + ring_r, cy + ring_r]
    draw.ellipse(orbit, outline=(96, 165, 250, 75), width=max(1, size // 96))

    # Draw 4 satellite modality nodes
    sat_r = size * 0.072
    for nx, ny, color in pts:
        draw.ellipse(
            [nx - sat_r, ny - sat_r, nx + sat_r, ny + sat_r],
            fill=color,
            outline=(237, 242, 251, 230),
            width=max(1, size // 80),
        )

    # Central magnifying lens / knowledge core
    core_r = size * 0.115
    draw.ellipse(
        [cx - core_r * 1.45, cy - core_r * 1.45, cx + core_r * 1.45, cy + core_r * 1.45],
        fill=(59, 130, 246, 55),
    )
    draw.ellipse(
        [cx - core_r, cy - core_r, cx + core_r, cy + core_r],
        fill=(59, 130, 246, 255),
        outline=(255, 255, 255, 240),
        width=max(2, size // 48),
    )
    inner_dot = size * 0.036
    draw.ellipse(
        [cx - inner_dot, cy - inner_dot, cx + inner_dot, cy + inner_dot],
        fill=(255, 255, 255, 255),
    )
    return img


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: generate_app_icon.py <output_iconset_dir>")
        sys.exit(1)
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    master = draw_icon(1024)
    specs = [
        ("icon_16x16.png", 16),
        ("icon_16x16@2x.png", 32),
        ("icon_32x32.png", 32),
        ("icon_32x32@2x.png", 64),
        ("icon_128x128.png", 128),
        ("icon_128x128@2x.png", 256),
        ("icon_256x256.png", 256),
        ("icon_256x256@2x.png", 512),
        ("icon_512x512.png", 512),
        ("icon_512x512@2x.png", 1024),
    ]
    for name, px in specs:
        resized = master.resize((px, px), Image.Resampling.LANCZOS)
        resized.save(out_dir / name, format="PNG")
    print(f"Generated iconset in {out_dir}")


if __name__ == "__main__":
    main()
