#!/usr/bin/env python3
"""Reflow the archived main-figure artwork at the AAAI full-width size.

The repository only ships summary statistics. Reuse the published plot layers
for seed-level data and redraw the labels at their final print size.
Requires PyMuPDF, pypdf, and ReportLab.
"""

import argparse
import os
from io import BytesIO
from pathlib import Path

import pymupdf as pdf
from pypdf import PdfReader, PdfWriter
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

WIDTH = 504
SIZE = 9.0
INK = (0.08, 0.08, 0.08)
BLUE = (0.12, 0.21, 0.90)
RED = (0.92, 0.08, 0.08)
GRAY = (0.50, 0.50, 0.50)
PALE = (0.94, 0.94, 0.94)
FONT_DIR = Path(os.environ.get("WINDIR", "/usr/share")) / ("Fonts" if os.name == "nt" else "fonts/truetype/liberation2")
pdfmetrics.registerFont(TTFont("Label", str(FONT_DIR / (
    "arial.ttf" if os.name == "nt" else "LiberationSans-Regular.ttf"
))))
pdfmetrics.registerFont(TTFont("LabelBold", str(FONT_DIR / (
    "arialbd.ttf" if os.name == "nt" else "LiberationSans-Bold.ttf"
))))


def text(page, x, y, label, *, align=0, size=SIZE, bold=False, rotate=0, color=INK):
    # ReportLab embeds simple TrueType subsets without CID/Identity-H encoding.
    font = "LabelBold" if bold else "Label"
    offset = pdfmetrics.stringWidth(label, font, size) * align
    labels = page.label_canvas
    labels.saveState()
    labels.translate(x, page.rect.height - y)
    labels.rotate(rotate)
    labels.setFont(font, size)
    labels.setFillColorRGB(*color)
    labels.drawString(-offset, 0, label)
    labels.restoreState()


def title(page, letter, x, y, label=None, center=None):
    text(page, x, y, letter, size=12, bold=True)
    if label:
        text(page, center, y, label, align=.5, size=10, bold=True)


def crop(page, source, src, dst):
    scale = source[0].rect.width / WIDTH
    clip = pdf.Rect(*(value * scale for value in src))
    page.show_pdf_page(pdf.Rect(dst), source, 0, clip=clip, keep_proportion=False)


def strip_text(path):
    reader = PdfReader(path)
    writer = PdfWriter()
    writer.add_page(reader.pages[0])
    writer.remove_text()
    # The archived artwork is text-free now. Drop its unused font resources,
    # including the resources of nested artwork forms.
    pending = [writer.pages[0]]
    visited = set()
    while pending:
        owner = pending.pop()
        if id(owner) in visited or "/Resources" not in owner:
            continue
        visited.add(id(owner))
        resources = owner["/Resources"]
        resources.pop("/Font", None)
        if "/XObject" in resources:
            pending.extend(ref.get_object() for ref in resources["/XObject"].values())
    buffer = BytesIO()
    writer.write(buffer)
    return pdf.open(stream=buffer.getvalue(), filetype="pdf")


def ticks(start, end, entries):
    return tuple(((position - start) / (end - start), label) for position, label in entries)


def plot(page, source, src, dst, *, xs=(), ys=(), xlabel=None, ylabel=None):
    # The normalized tick locations are measured on the archived axes.
    crop(page, source, src, dst)
    x0, y0, x1, y1 = dst
    for fraction, label in xs:
        text(page, x0 + fraction * (x1 - x0), y1 + 13, label, align=.5)
    for fraction, label in ys:
        text(page, x0 - 4, y0 + fraction * (y1 - y0) + 3, label, align=1)
    if xlabel:
        text(page, (x0 + x1) / 2, y1 + 26, xlabel, align=.5)
    if ylabel:
        text(page, x0 - 31, (y0 + y1) / 2, ylabel, align=.5, rotate=90)


def legend_item(page, x, y, label, color):
    page.draw_line((x, y - 3), (x + 9, y - 3), color=color, width=1.1)
    page.draw_circle((x + 4.5, y - 3), 1.5, color=None, fill=color)
    text(page, x + 12, y, label)


def completion(page, source):
    title(page, "A", 4, 12)
    for x, name, start in (
        (37, ("Raw",), 25.68),
        (100, ("Plasticity", "only"), 109.65),
        (163, ("Trajectory", "trained"), 193.61),
    ):
        for index, line in enumerate(name):
            text(page, x + 22.5, 15 + 10 * index, line, align=.5)
        for row, (top, original_top) in enumerate(((30, 12.07), (85.5, 86.32))):
            plot(page, source, (start, original_top, start + 64.01, original_top + 64.01),
                 (x, top, x + 45, top + 45),
                 ys=((0, "250"), (1, "0")) if x == 37 else ())
        for tick_x, label in ((x, "0"), (x + 45, "250")):
            text(page, tick_x, 141, label, align=.5)
    for y, label in ((52.5, "Cue on"), (108, "Cue off")):
        text(page, 11, y, label, align=.5, rotate=90)
    text(page, 123, 151, "Cortical position", align=.5)
    page.show_pdf_page(pdf.Rect(215, 30, 221, 126), source, 0,
                       keep_proportion=False, clip=pdf.Rect(270.58, 12.07, 275.26, 150.33)
                       * (source[0].rect.width / WIDTH))
    for y, label in ((33, "1"), (81, "0.5"), (129, "0")):
        text(page, 224, y, label)
    text(page, 213, 153, "Firing order", align=.5)

    title(page, "B", 246, 12)
    title(page, "C", 370, 12)
    for x, heading in ((310, ("Early\u2013late", "alignment")),
                       (443, ("Local displacement", "alignment"))):
        for index, line in enumerate(heading):
            text(page, x, 14 + 11 * index, line, align=.5, size=10, bold=True)
    ratios = tuple((.0588 + .2941 * index, f"{index + 1}/5") for index in range(4))
    plot(page, source, (315.07, 12.07, 393.14, 150.33), (274, 30, 359, 108),
         xs=ratios, ys=((0, "1.0"), (.25, "0.5"), (.5, "0.0"), (.75, "\u22120.5"), (1, "\u22121.0")))
    plot(page, source, (422.8, 12.07, 500.86, 150.33), (407, 30, 496, 108),
         xs=ratios, ys=((0, "0.30"), (1/3, "0.20"), (2/3, "0.10"), (1, "0.00")))
    # Cover the line samples of the original in-axis legend. The shared legend
    # below uses the original condition colors.
    page.draw_rect((431.5, 30.5, 445, 41), color=None, fill=(1, 1, 1))
    text(page, 385, 135, "Cue-on ratio", align=.5)
    legend_item(page, 252, 152, "Raw", (.56, .57, .58))
    legend_item(page, 296, 152, "Plasticity only", (.35, .50, .72))
    legend_item(page, 389, 152, "Trajectory trained", (1, .65, .0))


def connectivity(page, source):
    title(page, "A", 4, 12)
    for index, (start, name) in enumerate(zip((21.1, 103.76, 186.43),
                                              ("Before", "After", "Change \u0394W"))):
        x = 33 + 63 * index
        text(page, x + 25, 16, name, align=.5, bold=True)
        plot(page, source, (start, 26.53, start + 71.26, 97.79), (x, 21, x + 50, 71),
             xs=((.008, "1"), (.507, "34"), (.992, "66")),
             ys=((.008, "66"), (.492, "34"), (.992, "1")) if index == 0 else ())
    text(page, 10, 58, "Postsynaptic", align=.5, rotate=90)
    text(page, 127, 97, "Presynaptic population", align=.5)
    for src, dst, labels, words in (
        ((21.1, 127.3, 175.02, 133.22), (33, 102, 99, 107),
         ((21.1, "0"), (81.87, "20"), (173.03, "50")), ("Recurrent", "weight (nS)")),
        ((186.43, 127.3, 257.69, 133.22), (131, 102, 209, 107),
         ((222.06, "0"), (235.99, "4"), (256.88, "10")), ("Weight change", "\u0394W (nS)")),
    ):
        crop(page, source, src, dst)
        for fraction, tick in ticks(src[0], src[2], labels):
            text(page, dst[0] + fraction * (dst[2] - dst[0]), 118, tick, align=.5)
        for index, word in enumerate(words):
            text(page, (dst[0] + dst[2]) / 2, 130 + 10 * index, word, align=.5)

    title(page, "B", 222, 12)
    title(page, "C", 365, 12)
    for x, lines in ((300, ("Selective forward", "potentiation")),
                     (445, ("Directional", "plasticity"))):
        for y, line in zip((13, 24), lines):
            text(page, x, y, line, align=.5, size=10, bold=True)
    plot(page, source, (297.17, 12.48, 376.26, 137.32), (250, 35, 356, 118),
         ys=ticks(12.48, 137.32, ((36.59, "15"), (61.79, "10"), (87, "5"), (112.2, "0"))))
    text(page, 228, 78, "Weight change (nS)", align=.5, rotate=90)
    for x, label in ((264, "Forward"), (303, "Reverse"), (341, "Off-path")):
        text(page, x, 132, label, align=.5)
    plot(page, source, (415.74, 12.48, 494.84, 137.32), (402, 35, 500, 118),
         ys=ticks(12.48, 137.32, ((26.05, "1.0"), (53.19, "0.5"), (80.33, "0.0"),
                               (107.47, "\u22120.5"), (134.61, "\u22121.0"))))
    text(page, 371, 78, "Directional alignment", align=.5, rotate=90)
    for x, lines in ((423, ("Plasticity", "only")), (479, ("Trajectory", "trained"))):
        text(page, x, 130, lines[0], align=.5)
        text(page, x, 140, lines[1], align=.5)
    for x, y in ((284, 57), (303, 43), (451, 38)):
        text(page, x, y, "****  p < 0.0001", align=.5)


def dynamics(page, source):
    title(page, "A", 4, 12)
    for x, src, heading in ((5, 6.21, "Before"), (67, 63.95, "After")):
        text(page, x + 27, 18, heading, align=.5, bold=True)
        crop(page, source, (src - .2, 16.68, src + 47.34, 58.96), (x, 36, x + 54, 70))
        crop(page, source, (src - .2, 64.68, src + 47.34, 106.96), (x, 86, x + 54, 120))
    text(page, 63, 31, "Evoked patterns", align=.5)
    text(page, 63, 82, "Spontaneous patterns", align=.5)
    arrow(page, (60, 105), (66, 105), INK)

    for x, letter, center, lines in (
        (126, "B", 193, ("Alignment", "through time")),
        (254, "C", 326, ("Spontaneous-", "evoked alignment")),
        (384, "D", 454, ("Ordered", "replay events")),
    ):
        title(page, letter, x, 12)
        for y, line in zip((13, 25), lines):
            text(page, center, y, line, align=.5, size=10, bold=True)
    plot(page, source, (141.27, 23.86, 264.23, 93.66), (152, 34, 246, 111),
         xs=ticks(141.27, 264.23, ((141.27, "10"), (176.4, "50"), (220.32, "100"), (264.23, "150"))),
         ys=ticks(23.86, 93.66, ((24.7, "0.7"), (44.61, "0.5"), (64.52, "0.3"), (84.44, "0.1"))),
         xlabel="Rounds")
    text(page, 129, 78, "FV", align=.5, rotate=90)
    page.draw_rect((153.8, 36, 161, 47), color=None, fill=(1, 1, 1))
    legend_item(page, 154, 44, "Baseline", (.35, .50, .72))
    legend_item(page, 154, 56, "Trained", (1, .65, .0))

    for src, dst, centers, labels, ylabel in (
        ((293.88, 10.29, 377.12, 107.23), (280, 34, 375, 111),
         (299.90, 335.46, 371.03),
         ((26.13, "1.0"), (41.98, "0.8"), (57.82, "0.6"), (73.67, "0.4"), (89.51, "0.2"), (105.36, "0.0")), "FV"),
        ((406.77, 10.29, 490.01, 107.23), (411, 34, 493, 111),
         (412.42, 448.35, 484.28),
         ((26.44, "35"), (49.53, "25"), (72.61, "15"), (95.69, "5"), (107.23, "0")), "Replay (Hz)"),
    ):
        plot(page, source, src, dst, ys=ticks(src[1], src[3], labels))
        text(page, dst[0] - 25, 78, ylabel, align=.5, rotate=90)
        positions = [dst[0] + fraction * (dst[2] - dst[0])
                     for fraction, _ in ticks(src[0], src[2], zip(centers, range(3)))]
        text(page, positions[0], 123, "Raw", align=.5)
        # Leave room between the longer category labels on the replay panel.
        plasticity_x = positions[1] - (4 if ylabel == "Replay (Hz)" else 0)
        text(page, plasticity_x, 123, "Plasticity", align=.5)
        text(page, plasticity_x, 134, "only", align=.5)
        text(page, positions[2], 123, "Trained", align=.5)
    for x, y in ((327, 39), (347, 45), (453, 46), (470, 52)):
        text(page, x, y, "****", bold=True, align=.5)


def arrow(page, start, end, color, width=1):
    origin, tip = pdf.Point(start), pdf.Point(end)
    forward = (tip - origin) / abs(tip - origin)
    normal = pdf.Point(-forward.y, forward.x)
    base = tip - forward * 4
    page.draw_line(origin, base, color=color, width=width)
    page.draw_polyline([base + normal * 2, tip, base - normal * 2], color=color,
                       fill=color, width=.5, closePath=True)


def sequence(page, points, color, numbers=(), radius=5, *, reciprocal=False):
    points = [pdf.Point(point) for point in points]
    for start, end in zip(points, points[1:]):
        forward = (end - start) / abs(end - start)
        origin = start + forward * radius
        tip = end - forward * radius
        arrow(page, origin, tip, color)
        if reciprocal:
            arrow(page, tip, origin, color)
    for index, point in enumerate(points):
        fill = (1, 1, 1) if numbers else color
        page.draw_circle(point, radius, color=color, fill=fill, width=.75)
        if numbers:
            text(page, point.x, point.y + 3.2, str(numbers[index]), align=.5, color=color)


def summary(page, source):
    def lines(x, y, labels, *, bold=False):
        for index, label in enumerate(labels):
            text(page, x, y + 11 * index, label, align=.5, bold=bold)

    for x, letter, center, heading in (
        (3, "A", 44, ("Predicting", "occluded", "motion")),
        (90, "B", 141, ("Experience", "builds forward", "connections")),
        (188, "C", 234, ("Training", "reshapes", "spontaneous activity")),
        (283, "D", 329, ("Learned", "dynamics complete", "the hidden path")),
        (377, "E", 445, ("Biological", "correspondence")),
    ):
        title(page, letter, x, 12)
        lines(center, 13, heading, bold=True)
    for x in (88, 186, 281, 375):
        page.draw_line((x, 2), (x, 140), color=PALE, width=.7)

    text(page, 24, 53, "input on", align=.5, color=BLUE)
    text(page, 66, 53, "input off", align=.5, color=(.42, .42, .42))
    page.draw_rect((30, 65, 82, 137), color=GRAY, fill=(.985, .985, .985), width=.55)
    visible = [(7, 77), (17, 84), (27, 91)]
    hidden = [(37 + 13 * i, 98 + 9 * i) for i in range(4)]
    page.draw_polyline([pdf.Point(point) for point in visible], color=BLUE, width=.7)
    page.draw_polyline([pdf.Point(point) for point in (visible[-1], *hidden)],
                       color=GRAY, width=.65, dashes="[2 2] 0")
    for x, y in visible:
        page.draw_circle((x, y), 2.3, color=BLUE, fill=BLUE, width=.5)
    for x, y in hidden:
        page.draw_circle((x, y), 2.3, color=GRAY, fill=(.985, .985, .985), width=.55)
        text(page, x, y - 5, "?", align=.5)

    lines(138, 47, ("Stimulus drives", "sequential activity"))
    order = (1, 2, 3, 4)
    node_x = (102, 126, 150, 174)
    sequence(page, [(x, 68) for x in node_x], BLUE, order, 5.3)

    dark_gray = (.36, .36, .36)
    text(page, 138, 85, "Before · reciprocal", align=.5, color=dark_gray)
    sequence(page, [(x, 97) for x in node_x], dark_gray, order, 5.3, reciprocal=True)

    arrow(page, (138, 101), (138, 109), INK, .65)
    text(page, 138, 121, "Local STDP", align=.5)
    text(page, 138, 136, "After · forward bias", align=.5, color=(.73, .08, .08))
    sequence(page, [(x, 148) for x in node_x], RED, order, 5.3)

    for x, label in ((212, "before"), (259, "after")):
        lines(x, 51, ("no input", label))
    crop(page, source, (209, 50, 252.5, 139.5), (191, 66, 233, 139))
    crop(page, source, (257, 50, 302.5, 139.5), (236, 66, 279, 139))
    nodes = [(246.0, 81.7), (256.2, 94.9), (265.8, 109.2), (272.2, 122.7)]
    for x, y in nodes:
        page.draw_circle((x, y), 7.3, color=None, fill=(.985, .985, .985))
    sequence(page, nodes, RED, (1, 2, 3, 4), 5.4)

    text(page, 306, 53, "input ON", align=.5, color=BLUE)
    text(page, 352, 53, "input OFF", align=.5, color=RED)
    for y, label in ((65, "trained"), (109, "untrained")):
        text(page, 286, y, label)
    for y, x, color in ((77, 289, BLUE), (77, 336, RED), (118, 289, BLUE)):
        sequence(page, [(x + 10 * index, y + 7 * index) for index in range(4)], color, radius=2.3)
    crop(page, source, (366, 110, 403, 144), (331, 114, 371, 141))

    crop(page, source, (427, 12.5, 467, 44), (398, 31, 430, 57))
    crop(page, source, (467, 15, 504, 44), (444, 31, 477, 57))
    page.draw_rect((467, 31, 477, 35.8), color=None, fill=(1, 1, 1))
    text(page, 475.5, 43, "dMFC")
    for x, label, color in ((421, "input ON", BLUE), (476, "input OFF", RED)):
        text(page, x, 63, label, align=.5, color=color)
    text(page, 386, 90, "Macaque", align=.5, rotate=90, color=(.0, .35, .43))
    text(page, 386, 135, "SNN", align=.5, rotate=90, color=(.35, .10, .45))
    for y, top, bottom in ((70, 67.2, 90.1), (115, 112.3, 135)):
        for x, color, numbers, original_left, original_right in (
            (397, BLUE, (0, 2, 3, 4, 5, 6), 438.6, 465),
            (452, RED, (0, 1, 3, 2, 5, 6), 472.4, 501.9),
        ):
            page.draw_rect((x, y - 3, x + 50, y + 39), color=color, width=.5)
            for i, number in enumerate(numbers):
                node = (x + 5.2 + 7.9 * i, y + 4)
                page.draw_circle(node, 3.7, color=color, fill=(1, 1, 1), width=.5)
                text(page, node[0], node[1] + 3.1, str(number), align=.5, color=color)
            crop(page, source, (original_left, top, original_right, bottom),
                 (x + 3, y + 12, x + 47, y + 27))
            text(page, x + 25, y + 37, "Time", align=.5)
        text(page, 395, y + 21, "Neurons", align=.5, rotate=90)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera-ready", type=Path,
                        default=Path(__file__).resolve().parents[2] / "camera-ready")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output_dir = args.output_dir or args.camera_ready / "paper" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures = (
        ("fig0_graphic_summary", 159, summary),
        ("fig1_partial_cue_completion", 157, completion),
        ("fig2_directed_connectivity", 145, connectivity),
        ("fig3_dynamics", 141, dynamics),
    )
    for stem, height, render in figures:
        reference = args.camera_ready / "figure_reference" / f"{stem}.pdf"
        with strip_text(reference) as source, pdf.open() as document:
            page = document.new_page(width=WIDTH, height=height)
            labels = BytesIO()
            page.label_canvas = Canvas(labels, pagesize=(WIDTH, height), initialFontName="Label")
            render(page, source)
            page.label_canvas.save()
            with pdf.open(stream=labels.getvalue(), filetype="pdf") as label_page:
                page.show_pdf_page(page.rect, label_page, 0)
            document.save(output_dir / reference.name, garbage=4, deflate=True)


if __name__ == "__main__":
    main()
