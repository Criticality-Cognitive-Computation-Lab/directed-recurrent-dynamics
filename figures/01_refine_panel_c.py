#!/usr/bin/env python3
"""Make the small requested refinement to Panel C of the graphical summary."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import fitz


# Coordinates are in PDF points on the 517.2 x 175.2 point graphical-summary page.
BEFORE_INTERIOR = fitz.Rect(216.0, 53.0, 258.0, 140.4)
AFTER_INTERIOR = fitz.Rect(265.0, 53.0, 309.0, 140.4)

# These vertices reproduce the visual rhythm of Fig. 3A's before-training
# spontaneous paths.  They are joined into one continuous trajectory here to
# match the graphical summary's simpler, monochrome visual language.
FIG3_SPONTANEOUS_POINTS = (
    (0.08, 0.82), (0.72, 0.18), (0.18, 0.42), (0.88, 0.70), (0.35, 0.12), (0.62, 0.91),
    (0.15, 0.15), (0.80, 0.35), (0.28, 0.88), (0.55, 0.24), (0.92, 0.55), (0.40, 0.68),
    (0.86, 0.12), (0.44, 0.82), (0.12, 0.54), (0.76, 0.76), (0.58, 0.10), (0.22, 0.26),
    (0.10, 0.70), (0.48, 0.18), (0.90, 0.88), (0.30, 0.48), (0.70, 0.40), (0.52, 0.72),
)


def refine(source: Path, output: Path) -> None:
    document = fitz.open(source)
    if len(document) != 1:
        raise ValueError(f"Expected a one-page graphical summary, found {len(document)} pages")
    page = document[0]

    # Opaque inset erases the former star-marked rightward arrows while leaving
    # the original rounded frame and labels untouched.
    page.draw_rect(BEFORE_INTERIOR, color=None, fill=(0.985, 0.985, 0.985), overlay=True)

    path = [
        fitz.Point(217.2 + x * 39.6, 55.0 + (1.0 - y) * 82.5)
        for x, y in FIG3_SPONTANEOUS_POINTS
    ]
    gray = (0.56, 0.56, 0.56)
    page.draw_polyline(
        path, color=gray, width=0.72, lineCap=1, lineJoin=1, overlay=True,
    )
    for point in path:
        page.draw_circle(point, 0.62, color=None, fill=gray, overlay=True)

    # Rebuild the after-training field in explicit back-to-front order: faint
    # spontaneous path first, learned red sequence second.
    page.draw_rect(AFTER_INTERIOR, color=None, fill=(0.985, 0.985, 0.985), overlay=True)
    after_path = [
        fitz.Point(266.0 + x * 41.4, 55.0 + (1.0 - y) * 82.5)
        for x, y in FIG3_SPONTANEOUS_POINTS
    ]
    faint_gray = (0.88, 0.88, 0.88)
    page.draw_polyline(
        after_path,
        color=faint_gray,
        width=0.48,
        lineCap=1,
        lineJoin=1,
        overlay=True,
    )
    for point in after_path:
        page.draw_circle(point, 0.38, color=None, fill=faint_gray, overlay=True)

    red = (1.0, 0.08, 0.08)
    centers = (
        fitz.Point(274.0, 71.0),
        fitz.Point(285.0, 87.0),
        fitz.Point(295.3, 104.5),
        fitz.Point(302.0, 121.0),
    )
    radius = 4.55
    for start, end in zip(centers[:-1], centers[1:]):
        dx, dy = end.x - start.x, end.y - start.y
        length = math.hypot(dx, dy)
        ux, uy = dx / length, dy / length
        line_start = fitz.Point(start.x + ux * radius, start.y + uy * radius)
        tip = fitz.Point(end.x - ux * radius, end.y - uy * radius)
        base = fitz.Point(tip.x - ux * 2.5, tip.y - uy * 2.5)
        px, py = -uy, ux
        page.draw_line(line_start, base, color=red, width=1.25, overlay=True)
        page.draw_polyline(
            [
                fitz.Point(base.x + px * 1.45, base.y + py * 1.45),
                tip,
                fitz.Point(base.x - px * 1.45, base.y - py * 1.45),
            ],
            color=red,
            fill=red,
            width=0.6,
            closePath=True,
            overlay=True,
        )

    for number, center in enumerate(centers, start=1):
        page.draw_circle(center, radius, color=red, fill=(0.985, 0.985, 0.985), width=0.75, overlay=True)
        page.insert_text(
            fitz.Point(center.x - 1.65, center.y + 2.05),
            str(number),
            fontname="helv",
            fontsize=6.0,
            color=(0.08, 0.08, 0.08),
            overlay=True,
        )

    # Keep Panel E's in-figure summary as precise as its manuscript caption.
    page.draw_rect(
        fitz.Rect(427.0, 151.0, 517.0, 175.0),
        color=None,
        fill=(1.0, 1.0, 1.0),
        overlay=True,
    )
    e_summary = (
        ("Different epochs can recruit", 157.8),
        ("different neuronal subsets into", 164.8),
        ("distinct, reliable firing orders", 171.8),
    )
    for line, baseline in e_summary:
        fontsize = 4.55
        width = fitz.get_text_length(line, fontname="helv", fontsize=fontsize)
        page.insert_text(
            fitz.Point(472.0 - width / 2.0, baseline),
            line,
            fontname="helv",
            fontsize=fontsize,
            color=(0.08, 0.08, 0.08),
            overlay=True,
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    document.save(output, garbage=4, deflate=True)
    document.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    refine(args.source, args.output)


if __name__ == "__main__":
    main()
