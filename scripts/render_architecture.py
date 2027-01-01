"""Render the animated architecture GIF in the emerald and gold palette."""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H = 1200, 480
FRAMES = 48
BG = (9, 13, 18)
EMERALD = (16, 185, 129)
GOLD = (245, 158, 11)
CREAM = (248, 250, 252)
MUTED = (167, 196, 184)

STAGES = [
    ("01", "Ingestion", "Seeded synthetic\nenterprise data"),
    ("02", "Ranking / Forecast", "Pairwise LTR and\nwalk-forward ensemble"),
    ("03", "Drift & Anomaly", "Isolation Forest, MAD\nPSI, KS, KL, Wasserstein"),
    ("04", "FastAPI / Metrics", "Typed inference and\nPrometheus counters"),
]


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
            if bold
            else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
        ),
        (
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
            if bold
            else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"
        ),
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def ease(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return 0.5 - 0.5 * math.cos(math.pi * t)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def mix(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    return tuple(int(round(lerp(a, b, t))) for a, b in zip(c1, c2, strict=True))  # type: ignore[return-value]


def stage_boxes() -> list[tuple[int, int, int, int]]:
    boxes = []
    width, height = 230, 168
    gap = 58
    total = 4 * width + 3 * gap
    x0 = (W - total) // 2
    y0 = 168
    for i in range(4):
        x = x0 + i * (width + gap)
        boxes.append((x, y0, x + width, y0 + height))
    return boxes


def draw_arrow(draw: ImageDraw.ImageDraw, x1: int, x2: int, y: int, glow: float) -> None:
    color = mix((20, 70, 58), EMERALD, 0.35 + 0.65 * glow)
    draw.line((x1, y, x2 - 12, y), fill=color, width=3)
    head = [
        (x2 - 14, y - 7),
        (x2, y),
        (x2 - 14, y + 7),
    ]
    draw.polygon(head, fill=mix(GOLD, (253, 211, 77), glow))


def render() -> None:
    boxes = stage_boxes()
    title = font(28, bold=True)
    subtitle = font(16)
    label = font(18, bold=True)
    small = font(14)
    tiny = font(13)
    frames: list[Image.Image] = []

    for i in range(FRAMES):
        phase = i / FRAMES
        img = Image.new("RGB", (W, H), BG)
        draw = ImageDraw.Draw(img, "RGBA")

        # Ambient emerald wash and gold hairline.
        draw.ellipse((760, -160, 1320, 280), fill=(16, 185, 129, 28))
        draw.ellipse((-180, 260, 360, 640), fill=(245, 158, 11, 18))
        draw.rounded_rectangle((18, 16, W - 18, H - 16), radius=24, outline=(16, 185, 129, 90), width=2)
        draw.rounded_rectangle((28, 26, W - 28, H - 26), radius=18, outline=(245, 158, 11, 55), width=1)

        draw.text((56, 42), "ARCHITECTURE  ·  DATA FLOW", font=subtitle, fill=GOLD)
        draw.text(
            (56, 68),
            "From seeded data to ranked, forecast, and monitored decisions",
            font=title,
            fill=CREAM,
        )
        draw.text(
            (56, 112),
            "Pairwise NDCG@10 0.9415    Ensemble MAE 3.7227    "
            "Anomaly PR-AUC 0.9907    Drift gates OK / CRITICAL",
            font=tiny,
            fill=MUTED,
        )

        # Active stage sweeps across the loop with eased highlight.
        cycle = phase * 4.0
        active = int(cycle) % 4
        local = cycle - int(cycle)
        highlight = ease(local)

        centers = []
        for idx, box in enumerate(boxes):
            x1, y1, x2, y2 = box
            centers.append(((x1 + x2) / 2, (y1 + y2) / 2))
            dist = min((idx - active) % 4, (active - idx) % 4)
            if idx == active:
                glow = 0.45 + 0.55 * math.sin(math.pi * local)
            elif idx == (active + 1) % 4:
                glow = 0.25 * highlight
            else:
                glow = 0.08
            glow_alpha = int(30 + 110 * glow)
            pad = 8 + int(6 * glow)
            draw.rounded_rectangle(
                (x1 - pad, y1 - pad, x2 + pad, y2 + pad),
                radius=22,
                fill=(16, 185, 129, int(18 + 40 * glow)),
            )
            border = mix(EMERALD, GOLD, 0.15 + 0.75 * glow if idx == active else 0.1)
            fill = mix((12, 22, 20), (16, 48, 38), glow)
            draw.rounded_rectangle((x1, y1, x2, y2), radius=18, fill=fill, outline=border, width=2)
            num, name, detail = STAGES[idx]
            draw.text((x1 + 18, y1 + 16), num, font=subtitle, fill=GOLD if glow > 0.35 else EMERALD)
            draw.text((x1 + 18, y1 + 46), name, font=label, fill=CREAM)
            for line_i, line in enumerate(detail.split("\n")):
                draw.text((x1 + 18, y1 + 86 + line_i * 22), line, font=small, fill=MUTED)
            _ = dist
            _ = glow_alpha

        # Arrows and traveling pulses between stages, plus a return pulse for a seamless loop.
        for idx in range(3):
            left = boxes[idx]
            right = boxes[idx + 1]
            y = (left[1] + left[3]) // 2
            segment_glow = 1.0 if idx == active or idx + 1 == active else 0.25
            draw_arrow(draw, left[2] + 6, right[0] - 6, y, segment_glow)

            travel = (phase * 4.0 - idx) % 4.0
            if 0.0 <= travel <= 1.0:
                t = ease(travel)
                px = lerp(left[2] + 8, right[0] - 16, t)
                radius = 5 + 3 * math.sin(math.pi * t)
                draw.ellipse(
                    (px - radius - 4, y - radius - 4, px + radius + 4, y + radius + 4),
                    fill=(245, 158, 11, 50),
                )
                draw.ellipse((px - radius, y - radius, px + radius, y + radius), fill=GOLD)

        # Loop cue along the bottom, easing back to ingestion.
        x_start = boxes[-1][2] - 20
        x_end = boxes[0][0] + 20
        draw.arc((x_end, 350, x_start, 450), start=10, end=170, fill=(16, 185, 129, 140), width=2)
        loop_t = ease(phase)
        # Parametric point on the lower arc.
        angle = math.pi * (0.08 + 0.84 * loop_t)
        cx = (x_start + x_end) / 2
        cy = 400
        rx = (x_start - x_end) / 2
        ry = 42
        px = cx + rx * math.cos(angle)
        py = cy + ry * math.sin(angle)
        draw.ellipse((px - 6, py - 6, px + 6, py + 6), fill=(245, 158, 11, 230))
        draw.text((W // 2 - 78, 430), "seamless monitoring loop", font=tiny, fill=GOLD)

        frames.append(img.convert("P", palette=Image.Palette.ADAPTIVE, colors=128))

    out = Path(__file__).resolve().parent / "docs" / "architecture.gif"
    frames[0].save(
        out,
        save_all=True,
        append_images=frames[1:],
        duration=70,
        loop=0,
        optimize=False,
        disposal=2,
    )
    print(out, out.stat().st_size)


if __name__ == "__main__":
    render()
