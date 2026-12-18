#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Qwen2.5-Omni-7B 神經元消融專案交接簡報。

從 repo 根目錄執行：

    /tmp/claude-1000/s/792283047672/scratchpad/deckenv/bin/python \
        doc/handoff/build_deck.py

輸出：

    doc/handoff/handoff.pptx
    doc/handoff/講稿.md
    doc/handoff/fig/*.png

本程式只讀取 repo 內的示範素材，不會執行模型、連線伺服器或下載資料。
所有實驗數字均直接寫在程式中。負數代表相對隨機對照的下降。

另可在 repo 根目錄手動執行：

    soffice --headless --convert-to pdf \
        --outdir doc/handoff doc/handoff/handoff.pptx

    mkdir -p doc/handoff/preview
    pdftoppm -r 60 -png doc/handoff/handoff.pdf doc/handoff/preview/page

資料來源：

    docs/site/index.html
    docs/site/demos.json
    docs/site/describe.json
    docs/results-report.md
    docs/test-plan.md
    doc/codex/
    results/runs/t26_report.md
    results/runs/t26/summary.json
    AGENTS.md
    adl/
    專案負責人提供的伺服器規則及交接資訊
"""

from __future__ import annotations

import json
import math
import os
import re
import struct
import tempfile
import unicodedata
import warnings
from pathlib import Path


# ---------------------------------------------------------------------------
# 路徑及環境
# ---------------------------------------------------------------------------

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent.parent
FIG = OUT / "fig"
SITE = ROOT / "docs" / "site"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

# 避免 matplotlib 將快取寫入家目錄。
os.environ["MPLCONFIGDIR"] = str(OUT / ".matplotlib")
os.environ["XDG_CACHE_HOME"] = str(OUT / ".cache")
os.environ["MPLBACKEND"] = "Agg"

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np

from matplotlib.patches import FancyBboxPatch, Rectangle
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml import parse_xml
from pptx.oxml.ns import nsdecls
from pptx.util import Inches, Pt


# ---------------------------------------------------------------------------
# 字型
# ---------------------------------------------------------------------------

FONT = "Noto Sans CJK TC"


def ttc_face_names(data: bytes, face_offset: int) -> list[str]:
    """讀取 TTC 中指定字型的 family name，不需要 fontTools。"""
    names = []
    num_tables = struct.unpack_from(">H", data, face_offset + 4)[0]

    for i in range(num_tables):
        entry = face_offset + 12 + i * 16
        tag, _, offset, _ = struct.unpack_from(">4sIII", data, entry)

        if tag != b"name":
            continue

        _, count, strings_offset = struct.unpack_from(">HHH", data, offset)

        for j in range(count):
            record = offset + 6 + j * 12
            platform, _, _, name_id, length, relative = struct.unpack_from(
                ">HHHHHH", data, record
            )

            if name_id not in (1, 16):
                continue

            start = offset + strings_offset + relative
            raw = data[start : start + length]

            try:
                value = raw.decode(
                    "utf-16-be" if platform in (0, 3) else "mac_roman"
                )
            except UnicodeDecodeError:
                continue

            names.append(value)

        break

    return names


def extract_tc_font(collection: Path, destination: Path) -> bool:
    """
    部分 Linux 發行版將 Noto Sans CJK 包在 TTC 裡。
    matplotlib 的部分版本只會認出第一個字型。
    在 handoff 資料夾內取出 TC 字面供 matplotlib 使用。
    """
    raw = collection.read_bytes()

    if raw[:4] != b"ttcf":
        return False

    face_count = struct.unpack_from(">I", raw, 8)[0]
    offsets = struct.unpack_from(f">{face_count}I", raw, 12)

    for face_offset in offsets:
        if FONT not in ttc_face_names(raw, face_offset):
            continue

        num_tables = struct.unpack_from(">H", raw, face_offset + 4)[0]
        directory_size = 12 + 16 * num_tables
        header = bytearray(raw[face_offset : face_offset + 12])
        directory = bytearray()
        table_data = bytearray()
        head_offset = None

        for i in range(num_tables):
            entry = face_offset + 12 + 16 * i
            tag, checksum, old_offset, length = struct.unpack_from(
                ">4sIII", raw, entry
            )

            new_offset = directory_size + len(table_data)
            chunk = bytearray(raw[old_offset : old_offset + length])

            if tag == b"head":
                head_offset = new_offset
                chunk[8:12] = b"\0\0\0\0"

            directory.extend(
                struct.pack(">4sIII", tag, checksum, new_offset, length)
            )
            table_data.extend(chunk)
            table_data.extend(b"\0" * ((-length) % 4))

        result = header + directory + table_data

        if head_offset is not None:
            padded = result + b"\0" * ((-len(result)) % 4)
            checksum = sum(x[0] for x in struct.iter_unpack(">I", padded))
            adjustment = (0xB1B0AFBA - checksum) & 0xFFFFFFFF
            struct.pack_into(">I", result, head_offset + 8, adjustment)

        destination.write_bytes(result)
        return True

    return False


def configure_font():
    found = []

    for entry in fm.fontManager.ttflist:
        if entry.name == FONT:
            found.append(entry)

    if found:
        regular = min(
            found,
            key=lambda item: (
                item.style != "normal",
                str(item.weight) not in ("normal", "400"),
            ),
        )
        return fm.FontProperties(fname=regular.fname)

    font_cache = OUT / ".matplotlib"
    font_cache.mkdir(parents=True, exist_ok=True)
    local_font = font_cache / "NotoSansCJKTC-Regular.otf"

    if local_font.exists():
        fm.fontManager.addfont(str(local_font))
        return fm.FontProperties(fname=str(local_font))

    candidates = []

    search_roots = [
        Path("/usr/share/fonts"),
        Path("/usr/local/share/fonts"),
        Path.home() / ".local" / "share" / "fonts",
        Path.home() / ".fonts",
    ]

    for directory in search_roots:
        if not directory.is_dir():
            continue

        for pattern in (
            "**/NotoSansCJK-Regular.ttc",
            "**/NotoSansCJKtc-Regular.otf",
            "**/NotoSansCJKTC-Regular.otf",
            "**/NotoSansCJK*.ttc",
        ):
            candidates.extend(directory.glob(pattern))

    for candidate in dict.fromkeys(candidates):
        try:
            if candidate.suffix.lower() == ".ttc":
                if extract_tc_font(candidate, local_font):
                    fm.fontManager.addfont(str(local_font))
                    return fm.FontProperties(fname=str(local_font))
            else:
                fm.fontManager.addfont(str(candidate))
                return fm.FontProperties(fname=str(candidate))
        except (OSError, ValueError, struct.error, RuntimeError):
            continue

    raise RuntimeError(
        "找不到 Noto Sans CJK TC。請先檢查本機已安裝的 Noto CJK 字型。"
    )


CHART_FONT = configure_font()

matplotlib.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": [FONT],
        "axes.unicode_minus": True,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "text.color": "#172A3A",
        "axes.labelcolor": "#172A3A",
        "xtick.color": "#536779",
        "ytick.color": "#536779",
        "font.size": 13,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


# ---------------------------------------------------------------------------
# 視覺系統
# ---------------------------------------------------------------------------

C = {
    "paper": "F5F7F8",
    "white": "FFFFFF",
    "ink": "132D3E",
    "navy": "102B3D",
    "navy2": "1B4155",
    "muted": "506878",
    "light_text": "C9DCE5",
    "line": "D9E3E7",
    "teal": "087D76",
    "teal_dark": "055D59",
    "teal_pale": "E3F3EF",
    "blue": "285B98",
    "blue_pale": "EAF0F9",
    "orange": "B35A20",
    "orange_pale": "FFF0E3",
    "red": "B4403F",
    "red_pale": "FCE9E7",
    "purple": "70518C",
    "purple_pale": "F1EBF7",
    "lime": "A9E4BC",
    "gray_pale": "EEF2F4",
    "yellow": "F6C777",
}

A_COLOR = C["teal"]
B_COLOR = C["blue"]
C_COLOR = C["orange"]
E_COLOR = C["purple"]

SW = 13.3333333333
SH = 7.5

prs = Presentation()
prs.slide_width = Inches(SW)
prs.slide_height = Inches(SH)

prs.core_properties.title = "Qwen2.5-Omni-7B 神經元消融專案交接"
prs.core_properties.subject = "T0–T26 方法、結果、限制與實驗接手指南"
prs.core_properties.author = "MAI Final ADL"
prs.core_properties.keywords = (
    "Qwen2.5-Omni, Thinker, 神經元消融, CREMA-D, RAVDESS"
)

records = []
layout_warnings = []


def rgb(value):
    return RGBColor.from_string(value.lstrip("#"))


def mpl(value):
    return "#" + value.lstrip("#")


def signed(x, digits=1):
    if abs(x) < 0.5 * 10 ** (-digits):
        return "0." + "0" * digits if digits else "0"
    return f"{x:+.{digits}f}".replace("-", "−")


def char_units(character):
    """保守估計字寬，中文為一單位。"""
    if character == "\t":
        return 2.0
    if character.isspace():
        return 0.31
    if unicodedata.east_asian_width(character) in ("W", "F"):
        return 1.0
    if character in "MW@%#&":
        return 0.88
    if character in "ilI|.,'`()[]":
        return 0.34
    if character.isupper():
        return 0.68
    if character.isdigit():
        return 0.57
    return 0.56


def text_units(value):
    return sum(char_units(ch) for ch in str(value))


def estimate_lines(value, width, size):
    capacity = max(1.0, width * 72 / size * 0.94)
    count = 0

    for line in str(value).split("\n"):
        count += max(1, math.ceil(text_units(line) / capacity - 0.01))

    return count


def fitted_size(
    value,
    width,
    height,
    preferred=20,
    minimum=12,
    single=False,
    line_factor=1.32,
):
    size = float(preferred)

    while size > minimum:
        lines = estimate_lines(value, width, size)
        line_ok = not single or lines == 1
        if line_ok and lines * size * line_factor <= height * 72:
            return size
        size -= 0.5

    return float(minimum)


def set_east_asian_font(run, family=FONT):
    run.font.name = family
    rpr = run._r.get_or_add_rPr()
    rpr.set("lang", "zh-TW")

    for kind in ("ea", "cs"):
        element = rpr.find(
            "{http://schemas.openxmlformats.org/drawingml/2006/main}" + kind
        )
        if element is None:
            element = parse_xml(
                f'<a:{kind} {nsdecls("a")} typeface="{family}"/>'
            )
            rpr.append(element)
        else:
            element.set("typeface", family)


def rect(
    slide,
    x,
    y,
    w,
    h,
    fill,
    line=None,
    rounded=False,
    line_width=0.8,
):
    kind = (
        MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    )
    shape = slide.shapes.add_shape(
        kind, Inches(x), Inches(y), Inches(w), Inches(h)
    )

    if rounded:
        try:
            shape.adjustments[0] = 0.09
        except (IndexError, AttributeError):
            pass

    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(fill)

    if line:
        shape.line.color.rgb = rgb(line)
        shape.line.width = Pt(line_width)
    else:
        shape.line.fill.background()

    return shape


def tx(
    slide,
    value,
    x,
    y,
    w,
    h,
    size=20,
    color=None,
    bold=False,
    align="left",
    valign="middle",
    min_size=None,
    single=False,
    margin=0.015,
    fit=True,
    line_factor=1.32,
):
    value = str(value)
    color = color or C["ink"]
    minimum = min_size if min_size is not None else max(10, size - 4)

    if fit:
        actual = fitted_size(
            value,
            max(w - margin * 2, 0.1),
            max(h - margin * 2, 0.1),
            size,
            minimum,
            single,
            line_factor,
        )
    else:
        actual = size

    if x < -0.01 or y < -0.01 or x + w > SW + 0.02 or y + h > SH + 0.02:
        layout_warnings.append(
            f"第 {len(prs.slides)} 頁有文字框超出頁面範圍：{value[:50]}"
        )

    box = slide.shapes.add_textbox(
        Inches(x), Inches(y), Inches(w), Inches(h)
    )
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.margin_left = Inches(margin)
    tf.margin_right = Inches(margin)
    tf.margin_top = Inches(margin)
    tf.margin_bottom = Inches(margin)
    tf.vertical_anchor = {
        "top": MSO_ANCHOR.TOP,
        "middle": MSO_ANCHOR.MIDDLE,
        "bottom": MSO_ANCHOR.BOTTOM,
    }[valign]

    align_value = {
        "left": PP_ALIGN.LEFT,
        "center": PP_ALIGN.CENTER,
        "right": PP_ALIGN.RIGHT,
    }[align]

    for i, line in enumerate(value.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align_value
        p.space_before = Pt(0)
        p.space_after = Pt(0)
        p.line_spacing = 1.08
        run = p.add_run()
        run.text = line
        set_east_asian_font(run)
        run.font.size = Pt(actual)
        run.font.bold = bold
        run.font.color.rgb = rgb(color)

    return box


def background(slide, color):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = rgb(color)


def chip(slide, label, x, y, w, color, pale=None, size=13):
    pale = pale or C["gray_pale"]
    rect(slide, x, y, w, 0.39, pale, rounded=True)
    tx(
        slide,
        label,
        x + 0.035,
        y + 0.005,
        w - 0.07,
        0.365,
        size=size,
        color=color,
        bold=True,
        align="center",
        single=True,
        min_size=10,
    )


def new_slide(section, title, source="", accent=None, eyebrow=None):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    background(slide, C["paper"])

    accent = accent or C["teal"]
    number = len(prs.slides)

    rect(slide, 0, 0, SW, 0.075, accent)
    tx(
        slide,
        section,
        0.62,
        0.20,
        8.9,
        0.31,
        size=13,
        color=accent,
        bold=True,
        single=True,
    )

    if eyebrow:
        chip(
            slide,
            eyebrow,
            10.67,
            0.19,
            2.03,
            accent,
            C["white"],
            size=12,
        )

    tx(
        slide,
        title,
        0.60,
        0.60,
        12.13,
        0.78,
        size=30,
        min_size=23,
        bold=True,
        single=True,
    )

    rect(slide, 0.62, 1.49, 12.09, 0.012, C["line"])
    rect(slide, 0.62, 6.97, 12.09, 0.012, C["line"])

    tx(
        slide,
        source,
        0.63,
        7.055,
        10.65,
        0.245,
        size=10.1,
        min_size=8.6,
        color=C["muted"],
        single=True,
    )
    tx(
        slide,
        f"{number:02d}  /  44",
        11.38,
        7.025,
        1.32,
        0.30,
        size=12,
        min_size=11,
        color=accent,
        bold=True,
        align="right",
        single=True,
    )

    slide._handoff_title = title
    slide._handoff_section = section
    slide._handoff_source = source

    return slide


def finish(slide, notes):
    notes = re.sub(r"[ \t]+", " ", notes.strip())
    notes = re.sub(r"\n\s*\n", "\n\n", notes)

    frame = slide.notes_slide.notes_text_frame
    frame.clear()

    for i, paragraph in enumerate(notes.split("\n\n")):
        p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        p.space_after = Pt(6)
        run = p.add_run()
        run.text = paragraph.strip()
        set_east_asian_font(run)
        run.font.size = Pt(12)

    length = len(re.sub(r"\s+", "", notes))

    if not 150 <= length <= 400:
        layout_warnings.append(
            f"第 {len(prs.slides)} 頁講稿為 {length} 字，建議檢查。"
        )

    records.append(
        {
            "number": len(prs.slides),
            "section": slide._handoff_section,
            "title": slide._handoff_title,
            "source": slide._handoff_source,
            "notes": notes,
            "length": length,
        }
    )


def banner(slide, message, color=None, pale=None, y=5.91, h=0.80):
    color = color or C["teal_dark"]
    pale = pale or C["teal_pale"]

    rect(slide, 0.65, y, 12.03, h, pale, rounded=True)
    rect(slide, 0.65, y + 0.08, 0.055, h - 0.16, color)

    tx(
        slide,
        message,
        0.90,
        y + 0.055,
        11.55,
        h - 0.11,
        size=18,
        min_size=14,
        color=color,
        bold=True,
        align="center",
    )


def card(
    slide,
    x,
    y,
    w,
    h,
    title,
    body,
    accent=None,
    fill=None,
    title_size=19,
    body_size=17,
    center=False,
):
    accent = accent or C["teal"]
    fill = fill or C["white"]
    rect(slide, x, y, w, h, fill, C["line"], rounded=True)
    rect(slide, x + 0.17, y + 0.15, 0.49, 0.055, accent)

    tx(
        slide,
        title,
        x + 0.22,
        y + 0.27,
        w - 0.44,
        0.53,
        size=title_size,
        min_size=max(13, title_size - 4),
        color=accent,
        bold=True,
        align="center" if center else "left",
    )
    tx(
        slide,
        body,
        x + 0.22,
        y + 0.91,
        w - 0.44,
        h - 1.08,
        size=body_size,
        min_size=max(12, body_size - 4),
        color=C["ink"],
        valign="middle",
        align="center" if center else "left",
    )


def three_cards(slide, items, y=1.83, h=3.63):
    gap = 0.20
    card_width = (12.03 - 2 * gap) / 3

    for i, item in enumerate(items):
        title, body, accent = item[:3]
        fill = item[3] if len(item) > 3 else C["white"]
        card(
            slide,
            0.65 + i * (card_width + gap),
            y,
            card_width,
            h,
            title,
            body,
            accent,
            fill,
            title_size=19,
            body_size=18,
        )


def two_cards(slide, items, y=1.82, h=3.66):
    width = 5.91

    for i, item in enumerate(items):
        title, body, accent = item[:3]
        fill = item[3] if len(item) > 3 else C["white"]
        card(
            slide,
            0.65 + i * 6.12,
            y,
            width,
            h,
            title,
            body,
            accent,
            fill,
            title_size=20,
            body_size=18,
        )


def metric_card(
    slide,
    x,
    y,
    w,
    h,
    label,
    value,
    detail,
    accent,
    pale=None,
):
    rect(
        slide,
        x,
        y,
        w,
        h,
        pale or C["white"],
        C["line"],
        rounded=True,
    )

    tx(
        slide,
        label,
        x + 0.17,
        y + 0.16,
        w - 0.34,
        0.45,
        size=17,
        min_size=14,
        color=accent,
        bold=True,
        align="center",
    )
    tx(
        slide,
        value,
        x + 0.12,
        y + 0.70,
        w - 0.24,
        0.83,
        size=34,
        min_size=23,
        color=accent,
        bold=True,
        align="center",
        single=True,
    )
    tx(
        slide,
        detail,
        x + 0.16,
        y + 1.65,
        w - 0.32,
        h - 1.79,
        size=15.7,
        min_size=12,
        color=C["muted"],
        align="center",
    )


def table(
    slide,
    headers,
    rows,
    widths,
    x=0.65,
    y=1.78,
    w=12.03,
    h=3.82,
    header_height=0.62,
    font_size=17,
    header_size=15.8,
    highlight_rows=None,
    highlight_cells=None,
    alignments=None,
    first_bold=True,
    header_fill=None,
):
    highlight_rows = highlight_rows or {}
    highlight_cells = highlight_cells or {}
    header_fill = header_fill or C["navy"]

    widths = [v / sum(widths) * w for v in widths]
    ncol = len(headers)
    nrow = len(rows)

    if not all(len(row) == ncol for row in rows):
        raise ValueError(f"表格欄位數不一致：{headers}")

    if alignments is None:
        alignments = ["left"] + ["center"] * (ncol - 1)

    current_x = x
    for col, label in enumerate(headers):
        cw = widths[col]

        rect(
            slide,
            current_x,
            y,
            cw,
            header_height,
            header_fill,
            C["paper"],
            line_width=0.45,
        )

        tx(
            slide,
            label,
            current_x + 0.10,
            y + 0.035,
            cw - 0.20,
            header_height - 0.07,
            size=header_size,
            min_size=11.5,
            color=C["white"],
            bold=True,
            align=alignments[col],
        )
        current_x += cw

    row_h = (h - header_height) / nrow

    for row_index, row in enumerate(rows):
        cy = y + header_height + row_index * row_h
        current_x = x

        for col, value in enumerate(row):
            cw = widths[col]
            fill = C["white"] if row_index % 2 == 0 else C["gray_pale"]
            color = C["ink"]
            bold = first_bold and col == 0

            if row_index in highlight_rows:
                fill, color = highlight_rows[row_index]
                bold = True

            if (row_index, col) in highlight_cells:
                fill, color = highlight_cells[(row_index, col)]
                bold = True

            rect(
                slide,
                current_x,
                cy,
                cw,
                row_h,
                fill,
                C["line"],
                line_width=0.55,
            )

            padding = 0.13 if col == 0 else 0.08

            tx(
                slide,
                str(value),
                current_x + padding,
                cy + 0.035,
                cw - 2 * padding,
                row_h - 0.07,
                size=font_size,
                min_size=max(11.3, font_size - 4.7),
                color=color,
                bold=bold,
                align=alignments[col],
            )
            current_x += cw


def flow(slide, items, y=2.04, h=2.70):
    count = len(items)
    gap = 0.37
    width = (12.03 - gap * (count - 1)) / count

    for i, item in enumerate(items):
        title, body, accent, fill = item
        x = 0.65 + i * (width + gap)

        rect(slide, x, y, width, h, fill, C["line"], rounded=True)
        rect(slide, x + 0.14, y + 0.15, width - 0.28, 0.055, accent)

        tx(
            slide,
            title,
            x + 0.09,
            y + 0.35,
            width - 0.18,
            0.62,
            size=20,
            min_size=15,
            bold=True,
            color=accent,
            align="center",
        )
        tx(
            slide,
            body,
            x + 0.11,
            y + 1.08,
            width - 0.22,
            h - 1.25,
            size=17,
            min_size=13,
            align="center",
        )

        if i < count - 1:
            tx(
                slide,
                "→",
                x + width + 0.005,
                y + h / 2 - 0.25,
                gap - 0.01,
                0.50,
                size=19,
                min_size=15,
                color=C["muted"],
                bold=True,
                align="center",
            )


def code_panel(
    slide,
    label,
    lines,
    x=0.65,
    y=1.78,
    w=12.03,
    h=3.88,
    size=16,
):
    rect(slide, x, y, w, h, C["navy"], rounded=True)

    tx(
        slide,
        label,
        x + 0.22,
        y + 0.14,
        w - 0.44,
        0.39,
        size=14,
        min_size=12,
        bold=True,
        color=C["lime"],
        single=True,
    )

    content_y = y + 0.65
    content_h = h - 0.78
    row_h = content_h / len(lines)

    for i, line in enumerate(lines):
        tx(
            slide,
            line,
            x + 0.23,
            content_y + i * row_h,
            w - 0.46,
            row_h,
            size=size,
            min_size=11.5,
            color=C["white"],
            single=True,
            margin=0.005,
        )


def picture_fit(slide, path, x, y, w, h):
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"找不到圖片：{path}")

    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y))
    ratio = pic.width / pic.height
    box_ratio = w / h

    if ratio >= box_ratio:
        pw = w
        ph = w / ratio
    else:
        ph = h
        pw = h * ratio

    pic.width = Inches(pw)
    pic.height = Inches(ph)
    pic.left = Inches(x + (w - pw) / 2)
    pic.top = Inches(y + (h - ph) / 2)

    return pic


def chart_panel(slide, path, x=0.65, y=1.72, w=12.03, h=3.99):
    rect(slide, x, y, w, h, C["white"], C["line"], rounded=True)
    picture_fit(slide, path, x + 0.11, y + 0.10, w - 0.22, h - 0.20)


# ---------------------------------------------------------------------------
# matplotlib 圖表
# ---------------------------------------------------------------------------

def chart_text(ax, x, y, value, size=13, color=None, weight="normal", **kwargs):
    return ax.text(
        x,
        y,
        value,
        fontsize=size,
        fontproperties=CHART_FONT,
        color=mpl(color or C["ink"]),
        fontweight=weight,
        **kwargs,
    )


def save_chart(fig, name):
    path = FIG / name
    fig.savefig(path, dpi=220, facecolor="white", pad_inches=0.03)
    plt.close(fig)
    return path


def make_heatmap():
    # 網頁 final 表。舊報表 G 反號後的數字。
    values = np.array(
        [
            [-6.4, 0.0, +1.5, +0.2, -1.1, +1.1, 0.0, 0.0, -0.4],
            [+0.9, 0.0, -20.8, -2.2, -0.7, -2.0, 0.0, -1.8, -1.8],
            [-1.3, 0.0, -0.8, -14.0, 0.0, +1.1, 0.0, -0.7, -1.7],
        ]
    )

    columns = [
        "場景",
        "物體",
        "看臉\n情緒",
        "聽聲\n情緒",
        "看臉\n性別",
        "聽聲\n性別",
        "聽懂\n句子",
        "看臉\n年齡",
        "聽聲\n年齡",
    ]
    rows = ["A  場景", "B  看臉", "C  聽聲"]
    own = [0, 2, 3]

    fig = plt.figure(figsize=(12.0, 3.77))
    ax = fig.add_axes([0.015, 0.035, 0.97, 0.94])
    ax.set_xlim(-1.42, 9.02)
    ax.set_ylim(-0.35, 4.32)
    ax.axis("off")

    for i, label in enumerate(columns):
        chart_text(
            ax,
            i + 0.50,
            3.62,
            label,
            size=13,
            color=C["muted"],
            ha="center",
            va="center",
            linespacing=1.18,
        )

    for r, label in enumerate(rows):
        y = 2.13 - r * 0.91

        chart_text(
            ax,
            -0.12,
            y + 0.405,
            label,
            size=14,
            color=[A_COLOR, B_COLOR, C_COLOR][r],
            ha="right",
            va="center",
        )

        for col in range(9):
            value = values[r, col]

            if value <= -15:
                fill, color = "1C477D", C["white"]
            elif value <= -10:
                fill, color = "3266A0", C["white"]
            elif value <= -5:
                fill, color = "A6C6E5", C["ink"]
            elif value < -0.01:
                fill, color = "E6EEF7", C["ink"]
            elif value > 0.01:
                fill, color = "E1F2ED", C["teal_dark"]
            else:
                fill, color = "F1F4F5", C["muted"]

            border = [A_COLOR, B_COLOR, C_COLOR][r] if col == own[r] else "FFFFFF"

            ax.add_patch(
                Rectangle(
                    (col + 0.025, y),
                    0.95,
                    0.81,
                    facecolor=mpl(fill),
                    edgecolor=mpl(border),
                    linewidth=2.5 if col == own[r] else 0.8,
                )
            )

            chart_text(
                ax,
                col + 0.50,
                y + 0.405,
                signed(value),
                size=14,
                color=color,
                ha="center",
                va="center",
            )

    chart_text(
        ax,
        -1.30,
        -0.17,
        "單位為百分點     深藍表示下降較多     綠色表示進步     粗框表示目標能力",
        size=11.3,
        color=C["muted"],
        ha="left",
        va="center",
    )

    return save_chart(fig, "01_九項能力熱圖.png")


def make_av_chart():
    groups = [
        ("CREMA-D", "關 B", -20.8, -23.4),
        ("RAVDESS", "關 B", -36.5, -45.9),
        ("CREMA-D", "關 C", -13.9, -3.7),
        ("RAVDESS", "關 C", -12.8, -2.4),
    ]

    fig = plt.figure(figsize=(12.0, 3.78))
    ax = fig.add_axes([0.02, 0.06, 0.96, 0.91])
    ax.set_xlim(-69, 5)
    ax.set_ylim(-0.65, 5.1)
    ax.axis("off")

    for tick in (-50, -40, -30, -20, -10, 0):
        ax.plot(
            [tick, tick],
            [-0.15, 4.15],
            color=mpl(C["line"] if tick else C["muted"]),
            linewidth=0.8 if tick else 1.3,
            zorder=0,
        )
        chart_text(
            ax,
            tick,
            -0.36,
            str(tick).replace("-", "−"),
            size=10.8,
            color=C["muted"],
            ha="center",
            va="center",
        )

    for i, (dataset, group, single, both) in enumerate(groups):
        y = 3.65 - i * 1.08
        accent = B_COLOR if group == "關 B" else C_COLOR

        chart_text(
            ax,
            -68.5,
            y,
            f"{group}  {dataset}",
            size=13,
            color=accent,
            ha="left",
            va="center",
        )

        for dy, value, fill in (
            (+0.185, single, "B8CEDF"),
            (-0.185, both, accent),
        ):
            ax.barh(
                y + dy,
                value,
                height=0.29,
                color=mpl(fill),
                edgecolor="none",
                zorder=2,
            )

            chart_text(
                ax,
                value - 0.75,
                y + dy,
                signed(value),
                size=12.4,
                color=C["ink"],
                ha="right",
                va="center",
            )

    ax.plot([-68.5, 1.5], [2.03, 2.03], color=mpl(C["line"]), linewidth=1)

    ax.add_patch(Rectangle((-49.6, 4.55), 2.1, 0.23, color=mpl("B8CEDF")))
    chart_text(
        ax,
        -46.8,
        4.67,
        "單一輸入",
        size=12.4,
        color=C["muted"],
        ha="left",
        va="center",
    )
    ax.add_patch(Rectangle((-32.4, 4.55), 2.1, 0.23, color=mpl(B_COLOR)))
    chart_text(
        ax,
        -29.6,
        4.67,
        "影音一起給",
        size=12.4,
        color=C["muted"],
        ha="left",
        va="center",
    )
    chart_text(
        ax,
        1.8,
        4.67,
        "正確率淨變化（點）",
        size=11.5,
        color=C["muted"],
        ha="right",
        va="center",
    )

    return save_chart(fig, "02_影音與單一輸入.png")


def make_auc_chart():
    data = [
        ("看臉，關 B", 0.725, 0.577, -0.146),
        ("聽聲，關 C", 0.788, 0.693, -0.094),
        ("看臉，關 C", 0.725, 0.724, -0.002),
        ("聽聲，關 B", 0.788, 0.785, +0.001),
    ]

    fig = plt.figure(figsize=(11.9, 3.74))
    ax = fig.add_axes([0.015, 0.05, 0.97, 0.91])
    ax.set_xlim(0.342, 0.98)
    ax.set_ylim(-0.6, 4.45)
    ax.axis("off")

    for tick in (0.5, 0.6, 0.7, 0.8):
        ax.plot(
            [tick, tick],
            [-0.12, 3.57],
            linestyle="--" if tick == 0.5 else "-",
            color=mpl(C["red"] if tick == 0.5 else C["line"]),
            linewidth=1.1,
        )
        chart_text(
            ax,
            tick,
            -0.34,
            f"{tick:.1f}",
            size=11.3,
            color=C["muted"],
            ha="center",
            va="center",
        )

    chart_text(
        ax,
        0.5,
        3.96,
        "亂猜",
        size=11.8,
        color=C["red"],
        ha="center",
        va="center",
    )
    chart_text(
        ax,
        0.655,
        3.96,
        "完整模型",
        size=12.1,
        color=C["muted"],
        ha="center",
        va="center",
    )
    ax.scatter([0.612], [3.96], color=mpl("9BAFBC"), s=68, zorder=4)

    chart_text(
        ax,
        0.793,
        3.96,
        "消融後",
        size=12.1,
        color=C["blue"],
        ha="center",
        va="center",
    )
    ax.scatter([0.758], [3.96], color=mpl(B_COLOR), s=68, zorder=4)

    chart_text(
        ax,
        0.917,
        3.96,
        "相對隨機",
        size=12.1,
        color=C["muted"],
        ha="center",
        va="center",
    )

    for i, (label, intact, lesion, change) in enumerate(data):
        y = 3.12 - i * 0.93

        chart_text(
            ax,
            0.35,
            y,
            label,
            size=13.2,
            color=C["ink"],
            ha="left",
            va="center",
        )

        ax.plot(
            [lesion, intact],
            [y, y],
            color=mpl("B4CADB"),
            linewidth=4.0,
            solid_capstyle="round",
            zorder=2,
        )
        ax.scatter(
            [intact],
            [y],
            color=mpl("9BAFBC"),
            s=85,
            zorder=3,
        )
        ax.scatter(
            [lesion],
            [y],
            color=mpl(B_COLOR),
            s=53,
            zorder=4,
        )

        chart_text(
            ax,
            intact,
            y + 0.23,
            f"{intact:.3f}",
            size=11.1,
            color=C["muted"],
            ha="center",
            va="center",
        )
        chart_text(
            ax,
            lesion,
            y - 0.25,
            f"{lesion:.3f}",
            size=11.1,
            color=B_COLOR,
            ha="center",
            va="center",
        )
        chart_text(
            ax,
            0.917,
            y,
            signed(change, 3),
            size=14,
            color=B_COLOR if change < -0.05 else C["muted"],
            ha="center",
            va="center",
        )

    return save_chart(fig, "03_AUROC比較.png")


def make_t26_chart():
    data = [
        ("看臉", -6.3, -10.1, -3.2),
        ("聽聲", -3.3, -8.4, +1.8),
        ("英文", -2.4, -7.1, +2.7),
        ("中文", +0.8, -3.7, +5.3),
    ]

    fig = plt.figure(figsize=(12.0, 3.73))
    ax = fig.add_axes([0.015, 0.05, 0.97, 0.91])
    ax.set_xlim(-16.4, 15.1)
    ax.set_ylim(-0.7, 4.38)
    ax.axis("off")

    for tick in (-10, -5, 0, 5):
        ax.plot(
            [tick, tick],
            [-0.1, 3.62],
            color=mpl(
                C["muted"] if tick == 0 else C["orange"] if tick == -5 else C["line"]
            ),
            linestyle="--" if tick == -5 else "-",
            linewidth=1.1,
        )
        chart_text(
            ax,
            tick,
            -0.37,
            str(tick).replace("-", "−"),
            size=11.3,
            color=C["muted"],
            ha="center",
            va="center",
        )

    chart_text(
        ax,
        -5,
        3.99,
        "門檻 −5 點",
        size=11.7,
        color=C["orange"],
        ha="center",
        va="center",
    )
    chart_text(
        ax,
        0,
        3.99,
        "無變化",
        size=11.7,
        color=C["muted"],
        ha="center",
        va="center",
    )
    chart_text(
        ax,
        10.85,
        3.99,
        "淨變化與 95% 區間",
        size=12.1,
        color=C["muted"],
        ha="center",
        va="center",
    )

    for i, (label, estimate, low, high) in enumerate(data):
        y = 3.14 - i * 0.94
        color = E_COLOR if i == 0 else C["muted"]

        chart_text(
            ax,
            -15.95,
            y,
            label + ("（描述）" if i == 3 else ""),
            size=13.4,
            color=color,
            ha="left",
            va="center",
        )
        ax.plot(
            [low, high],
            [y, y],
            linewidth=2.6,
            color=mpl(color),
            zorder=2,
        )
        ax.plot(
            [low, low],
            [y - 0.115, y + 0.115],
            linewidth=1.7,
            color=mpl(color),
        )
        ax.plot(
            [high, high],
            [y - 0.115, y + 0.115],
            linewidth=1.7,
            color=mpl(color),
        )
        ax.scatter([estimate], [y], s=90, color=mpl(color), zorder=3)

        chart_text(
            ax,
            10.85,
            y,
            f"{signed(estimate)}  [{signed(low)}, {signed(high)}]",
            size=12.7,
            color=color,
            ha="center",
            va="center",
        )

    return save_chart(fig, "04_T26移除中性選項.png")


def make_history_chart():
    data = [
        ("A  T13", -23.7, "全位置，波及其他能力", A_COLOR),
        ("A  T15", -6.4, "只關圖片位置", A_COLOR),
        ("B  T16", -20.8, "避開聽聲重要閘門", B_COLOR),
        ("C  T18", -23.9, "5% 主版本，年齡未過", C_COLOR),
        ("C  T19", -14.0, "1% 重測，仍列候選", C_COLOR),
    ]

    fig = plt.figure(figsize=(12.0, 3.73))
    ax = fig.add_axes([0.015, 0.05, 0.97, 0.91])
    ax.set_xlim(-40.5, 17)
    ax.set_ylim(-0.45, 5.1)
    ax.axis("off")

    for tick in (-25, -20, -15, -10, -5, 0):
        ax.plot(
            [tick, tick],
            [-0.05, 4.48],
            color=mpl(C["line"]),
            linewidth=0.8,
            zorder=0,
        )
        chart_text(
            ax,
            tick,
            -0.24,
            str(tick).replace("-", "−"),
            size=10.7,
            color=C["muted"],
            ha="center",
            va="center",
        )

    for i, (label, value, description, color) in enumerate(data):
        y = 4.08 - i * 0.91
        chart_text(
            ax,
            -40,
            y,
            label,
            size=13.5,
            color=color,
            ha="left",
            va="center",
        )
        ax.barh(y, value, height=0.47, color=mpl(color), zorder=2)
        chart_text(
            ax,
            value - 0.60,
            y,
            signed(value),
            size=12.2,
            color=C["ink"],
            ha="right",
            va="center",
        )
        chart_text(
            ax,
            0.88,
            y,
            description,
            size=12.3,
            color=C["muted"],
            ha="left",
            va="center",
        )

    chart_text(
        ax,
        -25,
        4.81,
        "目標能力的正確率淨變化（點）",
        size=11.7,
        color=C["muted"],
        ha="left",
        va="center",
    )

    return save_chart(fig, "05_不同版本的效果.png")


HEATMAP = make_heatmap()
AV_CHART = make_av_chart()
AUC_CHART = make_auc_chart()
T26_CHART = make_t26_chart()
HISTORY_CHART = make_history_chart()


# ---------------------------------------------------------------------------
# 示範素材
# ---------------------------------------------------------------------------

demo_path = SITE / "demos.json"
describe_path = SITE / "describe.json"

if not demo_path.is_file():
    raise FileNotFoundError(f"找不到示範資料：{demo_path}")

demos = json.loads(demo_path.read_text(encoding="utf-8"))
descriptions = (
    json.loads(describe_path.read_text(encoding="utf-8"))
    if describe_path.is_file()
    else []
)

LABELS = {
    "ANG": "生氣",
    "DIS": "厭惡",
    "FEA": "害怕",
    "HAP": "開心",
    "NEU": "中性",
    "SAD": "難過",
    "/f/fire_station": "消防局",
    "/h/house": "住宅",
}


def translated(value):
    return LABELS.get(value, str(value))


def get_demo(group, demo_id):
    for item in demos:
        if item["group"] == group and item["id"] == demo_id:
            return item
    raise KeyError(f"找不到示範題 {group} / {demo_id}")


def check_demo(item, expected):
    for key, value in expected.items():
        if item["answers"].get(key) != value:
            raise ValueError(
                f"{item['id']} 的 {key} 已和交接時核對的答案不同。"
                "請重新核對示範文字。"
            )


def demo_slide(
    title,
    item,
    question,
    condition,
    condition_label,
    accent,
    explanation,
    notes,
    square=False,
    second_line=None,
):
    slide = new_slide(
        "04  實際示範",
        title,
        f"docs/site/demos.json  ·  {item['id']}  ·  個案示範",
        accent=accent,
        eyebrow="個案，不代表平均",
    )

    answers = item["answers"]
    random_answers = answers[condition + "_random"]
    random_text = "、".join(translated(v) for v in random_answers)

    if square:
        rect(slide, 0.65, 1.78, 4.20, 3.93, C["white"], C["line"], rounded=True)
        picture_fit(slide, SITE / item["img"], 0.79, 1.90, 3.92, 3.68)

        tx(
            slide,
            question,
            5.08,
            1.80,
            7.51,
            0.66,
            size=20,
            min_size=16,
            bold=True,
        )

        x0 = 5.08
        width = 3.66

        metric_card(
            slide,
            x0,
            2.64,
            width,
            2.15,
            "原本回答",
            translated(answers["intact"]),
            "原模型答對",
            C["teal"],
            C["teal_pale"],
        )

        metric_card(
            slide,
            x0 + width + 0.19,
            2.64,
            width,
            2.15,
            condition_label,
            translated(answers[condition]),
            "同一張圖片",
            accent,
            C["orange_pale"],
        )

        tx(
            slide,
            f"隨機關 3 組　{random_text}",
            5.08,
            4.98,
            7.5,
            0.52,
            size=16.5,
            min_size=13,
            color=C["muted"],
            align="center",
        )

    else:
        tx(
            slide,
            question,
            0.68,
            1.62,
            11.98,
            0.50,
            size=19.5,
            min_size=16,
            bold=True,
            align="center",
        )

        rect(slide, 0.66, 2.21, 12.01, 1.97, C["white"], C["line"], rounded=True)
        picture_fit(slide, SITE / item["img"], 0.80, 2.30, 11.73, 1.79)

        rect(
            slide,
            0.68,
            4.35,
            5.66,
            0.79,
            C["teal_pale"],
            rounded=True,
        )
        tx(
            slide,
            f"原本　{translated(answers['intact'])}",
            0.78,
            4.39,
            5.46,
            0.71,
            size=23,
            min_size=18,
            color=C["teal_dark"],
            bold=True,
            align="center",
        )

        tx(
            slide,
            "→",
            6.36,
            4.39,
            0.59,
            0.70,
            size=24,
            min_size=20,
            color=C["muted"],
            bold=True,
            align="center",
        )

        rect(
            slide,
            6.97,
            4.35,
            5.66,
            0.79,
            C["orange_pale"] if condition != "B" else C["blue_pale"],
            rounded=True,
        )
        tx(
            slide,
            f"{condition_label}　{translated(answers[condition])}",
            7.06,
            4.39,
            5.47,
            0.71,
            size=23,
            min_size=17,
            color=accent,
            bold=True,
            align="center",
        )

        detail = second_line or f"隨機關 3 組　{random_text}"

        tx(
            slide,
            detail,
            0.69,
            5.25,
            11.95,
            0.43,
            size=15.5,
            min_size=12.5,
            color=C["muted"],
            align="center",
        )

    banner(slide, explanation)
    finish(slide, notes)


# ---------------------------------------------------------------------------
# 第一節 研究問題
# ---------------------------------------------------------------------------

# 01 ------------------------------------------------------------------------

slide = prs.slides.add_slide(prs.slide_layouts[6])
background(slide, C["navy"])

slide._handoff_title = "關掉一小群神經元，哪種能力會變差？"
slide._handoff_section = "01  研究問題"
slide._handoff_source = "docs/site/index.html · docs/results-report.md · T15–T26"

rect(slide, 0, 0, SW, 0.09, C["lime"])

tx(
    slide,
    "MAI FINAL ADL    /    專案交接    /    T0–T26",
    0.73,
    0.42,
    11.76,
    0.43,
    size=15.5,
    color=C["lime"],
    bold=True,
    single=True,
)

tx(
    slide,
    "關掉一小群神經元，\n哪種能力會變差？",
    0.69,
    1.06,
    11.97,
    1.73,
    size=36,
    min_size=31,
    bold=True,
    color=C["white"],
)

tx(
    slide,
    "Qwen2.5-Omni-7B 的場景辨識與情緒辨識實驗",
    0.74,
    2.99,
    11.68,
    0.49,
    size=19.5,
    min_size=16,
    color=C["light_text"],
)

cover_metrics = [
    ("A  場景", "−6.4 點", "通過", C["lime"]),
    ("B  看臉辨情緒", "−20.8 點", "通過", "B4D4FF"),
    ("C  聽聲辨情緒", "−14.0 點", "候選", C["yellow"]),
]

for i, (label, value, verdict, color) in enumerate(cover_metrics):
    x = 0.75 + 4.02 * i
    rect(slide, x, 3.82, 3.78, 1.72, C["navy2"], rounded=True)
    tx(
        slide,
        label,
        x + 0.15,
        3.97,
        3.48,
        0.39,
        size=16.2,
        min_size=14,
        color=C["white"],
        bold=True,
        align="center",
    )
    tx(
        slide,
        value,
        x + 0.12,
        4.43,
        3.54,
        0.59,
        size=26,
        min_size=22,
        color=color,
        bold=True,
        align="center",
        single=True,
    )
    tx(
        slide,
        verdict,
        x + 0.15,
        5.08,
        3.48,
        0.31,
        size=13.5,
        min_size=12,
        color=color,
        align="center",
    )

tx(
    slide,
    "跨臉、聲音和文字的情緒判斷，目前仍未找到可靠的神經元群。",
    0.76,
    5.95,
    11.77,
    0.63,
    size=19.5,
    min_size=16,
    color=C["white"],
    bold=True,
)

tx(
    slide,
    "負數代表比隨機關閉多掉的正確率百分點",
    0.76,
    6.83,
    10.12,
    0.34,
    size=12,
    color=C["light_text"],
)
tx(
    slide,
    "01  /  44",
    11.19,
    6.82,
    1.33,
    0.35,
    size=12,
    color=C["lime"],
    bold=True,
    align="right",
)

finish(
    slide,
    """想像一個人聽得懂你說了什麼，卻聽不出你在生氣。模型也會出現這種能力分離嗎？我們暫時把一小群神經元的輸出設成零，這叫消融。再用同一批題目，跟隨機關掉同樣數量的結果比較。場景和看臉兩組通過事先訂好的標準。聽聲這組重測也有清楚的效果，但原先指定的主要版本失敗，所以保留為候選。畫面上的負數表示比隨機多掉幾個百分點。接下來要分清楚，模型究竟漏讀了線索，還是拿到線索也不會判斷。""",
)


# 02 ------------------------------------------------------------------------

slide = new_slide(
    "01  研究問題",
    "先把「看得懂」拆成可以測的問題",
    "docs/site/index.html · docs/test-plan.md · 研究目標與對照任務",
)

three_cards(
    slide,
    [
        ("A　場景", "這張圖是哪裡？\n\n還認得圖中的物體嗎？", A_COLOR),
        ("B　看臉", "他臉上是什麼表情？\n\n還看得出性別和年齡嗎？", B_COLOR),
        ("C　聽聲", "他說話的語氣如何？\n\n還聽得懂他說哪句話嗎？", C_COLOR),
    ],
)

banner(slide, "再問一次，換成純文字，判斷情緒的能力會一起壞嗎？")

finish(
    slide,
    """想像你看到一張消防局的照片。你可能說得出畫面裡有什麼物體，卻認不出這個地方。這就是我們要測的選擇性，也就是某一種能力明顯變差，旁邊的能力還保留。看臉只給無聲影片，聽聲只給音軌，先讓模型不能偷用另一條線索。如果同一批神經元還負責判斷情緒，那麼讀一段生氣的文字也可能受到影響。這個問題值得做，因為同樣答錯一句話，可能發生在處理流程裡完全不同的地方。找出差異，可以讓我們更具體地了解模型如何使用各種輸入。""",
)


# 03 ------------------------------------------------------------------------

slide = new_slide(
    "01  研究問題",
    "在模型裡，哪裡可以暫時關掉？",
    "docs/results-report.md · 模型與介入點 · adl/lesion.py",
)

flow(
    slide,
    [
        ("圖片與聲音", "把外界資訊\n轉成模型的輸入", C["muted"], C["white"]),
        ("Thinker", "讀題、整合線索\n決定怎麼回答", C["teal"], C["teal_pale"]),
        ("MLP gate", "控制訊號的閘門\n本專案只動這裡", C["blue"], C["blue_pale"]),
        ("答案", "輸出選項編號\n或自由描述", C["muted"], C["white"]),
    ],
    y=1.89,
    h=2.55,
)

tx(
    slide,
    "28 層 × 每層 18,944 個閘門 = 530,432 個神經元",
    0.71,
    4.74,
    11.91,
    0.66,
    size=24,
    min_size=19,
    color=C["navy"],
    bold=True,
    align="center",
)

banner(slide, "5% 是 26,522 個。1% 是 5,304 個。影像和聲音編碼器都不動。")

finish(
    slide,
    """我們用的模型叫 Qwen2.5-Omni-7B。它能看圖、看影片，也能聽聲音。影像和聲音先各自轉成模型看得懂的形式。負責轉換的編碼器全部保留原狀。我們只動它的語言模型部分，叫作 Thinker。它每層都有一個處理訊息的小網路，簡稱 MLP。裡面每個神經元像一條有閘門的線。這個閘門叫 gate。它和另一條訊號相乘。閘門值設成零，乘出去的訊號也會是零。移除干預後就能照常使用，不必刪掉或重新訓練模型。""",
)


# 04 ------------------------------------------------------------------------

slide = new_slide(
    "01  研究問題",
    "先決定在哪一段關，再決定關誰",
    "docs/site/index.html · docs/results-report.md · adl/lesion.py",
)

flow(
    slide,
    [
        ("系統提示", "說明作答規則", C["muted"], C["white"]),
        ("媒體", "讀圖片、影片\n或聲音", C["teal"], C["teal_pale"]),
        ("問題與選項", "讀題、比較答案", C["muted"], C["white"]),
        ("回答", "寫出選項編號", C["muted"], C["white"]),
    ],
    y=1.98,
    h=2.38,
)

rect(slide, 3.75, 4.54, 2.73, 0.08, C["teal"])
tx(
    slide,
    "主實驗在這裡歸零",
    3.30,
    4.74,
    3.70,
    0.46,
    size=16.7,
    min_size=13.5,
    color=C["teal_dark"],
    bold=True,
    align="center",
)

tx(
    slide,
    "照常讀題與作答",
    7.31,
    4.74,
    4.60,
    0.46,
    size=16.7,
    min_size=13.5,
    color=C["muted"],
    align="center",
)

banner(slide, "token 是模型依序讀入的小單位。主實驗只在媒體那段歸零。")

finish(
    slide,
    """把一道題展開，會看到一長串小單位。文字會被拆成片段，影片和聲音也會被轉成許多小單位。這些都叫 token。模型一路往後讀，同一個閘門在不同位置可能做不同的事。讀影片的時候，後面的問題還沒出現。若這時關掉一條線，就比較容易研究模型從畫面讀到了什麼。接著讓模型照常讀問題、寫答案。後面會看到，若連回答的時候也一起關，很多原本想保留的能力會受影響。因此記錄一次消融時，除了神經元清單，也要記錄關閉的位置。""",
)


# ---------------------------------------------------------------------------
# 第二節 資料與方法
# ---------------------------------------------------------------------------

# 05 ------------------------------------------------------------------------

slide = new_slide(
    "02  資料與方法",
    "七套資料，各自回答不同的問題",
    "docs/site/index.html · docs/results-report.md · doc/codex/ · docs/test-plan.md",
)

table(
    slide,
    ["資料集", "內容", "在專案裡的用途"],
    [
        ["Places365", "20 類地方", "A 的場景辨識"],
        ["Caltech101", "20 類人造物體", "檢查一般看圖能力"],
        ["CREMA-D", "演員唸台詞，六種情緒", "B、C 的定位與主測試"],
        ["RAVDESS", "24 位新演員，有強度標籤", "換演員確認，再測表達強弱"],
        ["MELD", "英文影集台詞", "讀英文情緒、定位 E"],
        ["CPED", "中文電視劇台詞", "讀中文情緒"],
        ["TREC", "英文問句分類", "非情緒的文字比較對照"],
    ],
    [2.15, 4.27, 5.61],
    y=1.73,
    h=4.80,
    header_height=0.58,
    font_size=15.3,
    header_size=15.2,
    alignments=["left", "left", "left"],
    highlight_rows={
        2: (C["teal_pale"], C["teal_dark"]),
        3: (C["blue_pale"], C["blue"]),
    },
)

finish(
    slide,
    """場景和物體要一起看。若兩邊都壞，可能整體看圖就有問題。情緒主資料 CREMA-D 有九十一位演員，唸十二句台詞。題目分成生氣、厭惡、害怕、開心、中性和難過。另一套 RAVDESS 能讓我們換人重測，還能問表達有多強。英文 MELD 用影集《Friends》的台詞，中文 CPED 用中文電視劇台詞。最後的 TREC 用來問兩個問題想得到的答案類型是否相同。它幫忙檢查一般作答有沒有被波及。這七套資料有不同分工，不能把它們的正確率直接混在一起算。""",
)


# 06 ------------------------------------------------------------------------

slide = new_slide(
    "02  資料與方法",
    "同一位演員只能出現在一份資料裡",
    "docs/results-report.md · CREMA-D 資料更正 · docs/test-plan.md T2",
)

for i, (label, value, detail, color, pale) in enumerate(
    [
        ("定位集  loc", "46 位", "用來找神經元", A_COLOR, C["teal_pale"]),
        ("驗證集  val", "23 位", "選方法與關閉比例", B_COLOR, C["blue_pale"]),
        ("測試集  test", "22 位", "最後才拿來驗收", C_COLOR, C["orange_pale"]),
    ]
):
    metric_card(
        slide,
        0.65 + i * 4.09,
        1.94,
        3.85,
        2.65,
        label,
        value,
        detail,
        color,
        pale,
    )

tx(
    slide,
    "CREMA-D 共 91 位演員　｜　圖片也分開找、挑、測",
    0.73,
    4.91,
    11.88,
    0.54,
    size=20,
    min_size=16,
    align="center",
    bold=True,
)

banner(
    slide,
    "定位時共用片段。評測時各抽 600 題，臉與聲音只有 187 段重疊。",
)

finish(
    slide,
    """想像你準備考試。定位集是用來研究題目的教材。驗證集是模擬考，可以比較關掉多少個最合適。測試集是最後驗收，不能一邊看答案一邊換方法。這裡連演員也要分開，免得同一張臉反覆出現。定位時，臉和聲音用同一批片段。評測時分開抽題。依結果報告的更正，測試集兩邊各六百題，只有一百八十七段重疊。舊版曾把它寫成完全相同的片段。每個任務內，原模型和各種關法都用相同題目，所以主要的淨變化計算不受這項更正影響。""",
)


# 07 ------------------------------------------------------------------------

slide = new_slide(
    "02  資料與方法",
    "從找線索到實際關掉，分四步走",
    "adl/attribute.py · adl/select.py · adl/lesion.py · adl/evaluate.py",
)

flow(
    slide,
    [
        ("找", "估計正確答案\n依賴哪些閘門", A_COLOR, C["teal_pale"]),
        ("挑", "避開其他能力\n也很重要的閘門", B_COLOR, C["blue_pale"]),
        ("關", "在指定位置\n把輸出設成零", C_COLOR, C["orange_pale"]),
        ("量", "重做題目\n跟隨機組比較", E_COLOR, C["purple_pale"]),
    ],
    y=1.95,
    h=2.75,
)

tx(
    slide,
    "遮罩 mask ＝ 一張清單，記錄每一層要關哪些神經元",
    0.70,
    4.99,
    11.93,
    0.48,
    size=18.6,
    min_size=15,
    bold=True,
    align="center",
)

banner(slide, "同一張清單要配合關閉位置，才能完整重現一次消融。")

finish(
    slide,
    """我們先用定位資料，替每個神經元打重要度分數。接著把其他任務也很依賴的神經元扣分或排除。挑好的清單叫遮罩，就像在配電盤貼上要關哪些開關的標記。實驗時用 hook，也就是模型算到指定位置時會執行的一小段程式。它只把清單裡的輸出改成零。接著重做整套題目。除了看想研究的能力有沒有變差，也要逐項核對其他能力。只看目標題，很容易把整體受損誤當成找到專門功能。這四個步驟分別對應頁面下方列出的程式。""",
)


# 08 ------------------------------------------------------------------------

slide = new_slide(
    "02  資料與方法",
    "怎麼估計正確答案依賴誰？",
    "docs/site/index.html · docs/test-plan.md T11、T12 · adl/attribute.py",
)

rect(slide, 0.65, 1.78, 12.03, 1.16, C["navy"], rounded=True)
tx(
    slide,
    "重要度 ≈ 閘門輸出 × 分數對閘門的敏感度，再加總",
    0.84,
    1.90,
    11.65,
    0.89,
    size=23,
    min_size=18,
    color=C["white"],
    bold=True,
    align="center",
)

three_cards(
    slide,
    [
        ("歸因 attribution", "估計關掉閘門後，正解分數會變多少。", A_COLOR),
        ("反向傳播", "從正解分數往回算，找出敏感的訊號。", B_COLOR),
        ("跨題平均", "加總指定位置，再對 300 題定位題取平均。", C_COLOR),
    ],
    y=3.15,
    h=2.37,
)

banner(slide, "重要度只是估計。最後仍要真的關掉，再測一次。")

finish(
    slide,
    """如果每個神經元都單獨關一次，得重做非常多次推理。歸因是一種先估計再驗證的辦法。我們用正確選項的對數機率當分數。機率越高，這個分數也越高。反向傳播會告訴我們，稍微動一個閘門，分數往哪裡走，變多少。乘上閘門目前的輸出，就能估計歸零會損失多少。只加總要研究的位置，再對定位題取平均。主情緒任務各用三百題。這是一階近似，也就是只看眼前的一小段變化。很多閘門一起關時可能不準，所以最後一定要真的做消融。""",
)


# 09 ------------------------------------------------------------------------

slide = new_slide(
    "02  資料與方法",
    "扣掉隨機損失，才知道挑得準不準",
    "docs/results-report.md · docs/site/index.html · T26 使用目標減隨機",
)

two_cards(
    slide,
    [
        (
            "目標組",
            "照重要度挑出的清單\n\n每層關多少個，\n由挑選結果決定。",
            A_COLOR,
        ),
        (
            "隨機對照組",
            "隨機抽 3 組清單\n\n每一層都關同樣多，\n只換神經元的身分。",
            B_COLOR,
        ),
    ],
    y=1.80,
    h=2.74,
)

rect(slide, 0.68, 4.76, 11.97, 0.81, C["navy"], rounded=True)
tx(
    slide,
    "淨變化 ＝ 目標組正確率 − 3 組隨機的平均正確率",
    0.84,
    4.82,
    11.65,
    0.69,
    size=21,
    min_size=17,
    color=C["white"],
    bold=True,
    align="center",
)

banner(slide, "本簡報顯示舊報告的 −G。−20.8 點表示比隨機多掉 20.8 點。")

finish(
    slide,
    """就算閉著眼睛亂關，也可能讓模型退步。有些層特別脆弱，所以光是總數一樣還不夠。我們連每一層關幾個都配好。舊報告把目標組的掉分減掉隨機組的掉分，叫作 G。這裡跟著網頁，把舊 G 反號，讓退步一律是負數，進步一律是正數。區間也要一起反號，再把兩端的順序換過來。例如看臉的區間會寫成負二十三點八到負十八點一。T26 的摘要已經是目標減隨機，可以直接讀。原模型的正確率用來交代起點，不能直接當隨機對照。""",
)


# 10 ------------------------------------------------------------------------

slide = new_slide(
    "02  資料與方法",
    "T8 把「只傷自己」寫成驗收規則",
    "docs/test-plan.md T8 · docs/site/index.html · 事先登記的選擇性判準",
)

table(
    slide,
    ["檢查項目", "通過條件", "白話解釋"],
    [
        ["目標能力", "淨變化 ≤ −5 點\n且區間上限 < 0", "真的變差，而且幅度夠大"],
        ["每一項其他能力", "落在 ±5 點內\n或區間包含 0", "沒有超出規則允許的影響"],
        ["95% 區間", "重抽 2,000 次", "估計換一批樣本時的波動"],
    ],
    [2.8, 4.1, 5.13],
    y=1.86,
    h=3.52,
    header_height=0.63,
    font_size=17,
    alignments=["left", "center", "left"],
    highlight_rows={0: (C["teal_pale"], C["teal_dark"])},
)

banner(slide, "先寫好及格線，避免看過結果後才重新定義成功。")

finish(
    slide,
    """百分點就是把兩個百分比直接相減。每次換一批人，算出來的變化多少會不同。為了估計這個波動，我們從現有演員裡抽人，抽完放回去再抽，連同這個人的所有題目一起算。圖片則按張抽。這叫重抽法。中間百分之九十五的結果就是圖上的區間。如果它橫跨零，資料還不能確定方向。非目標題即使變好也要檢查，因為可能連作答方式都被改掉了。通過這條規則只代表符合目前容許的範圍，不能保證其他能力完全沒有改變。""",
)


# ---------------------------------------------------------------------------
# 第三節 方法演進
# ---------------------------------------------------------------------------

# 11 ------------------------------------------------------------------------

slide = new_slide(
    "03  方法演進",
    "T0–T10｜反應不同，未必左右答案",
    "docs/test-plan.md T0–T10 · docs/results-report.md 第一輪與排錯結果",
    accent=C["orange"],
    eyebrow="早期版本",
)

table(
    slide,
    ["階段", "做了什麼", "發現什麼問題"],
    [
        ["T0–T4", "檢查輸入、歸零與重現流程", "單一情緒的效果偏弱"],
        ["T5–T7", "比較兩組素材的平均反應", "反應差距未必代表答題依賴"],
        ["T8　A、B", "A 場景 −1.3，B 看臉 −0.2", "探索版 B 反而傷聽聲 −9.3"],
        ["T8　C", "聽聲情緒 −10.3", "聽聲猜年齡也有 −9.3"],
        ["T9、T10", "排錯、檢查片長與拒答", "音量等判讀檢查仍待做"],
    ],
    [2.00, 5.00, 5.03],
    y=1.76,
    h=3.95,
    header_height=0.57,
    font_size=15.8,
    alignments=["left", "left", "left"],
    highlight_rows={3: (C["orange_pale"], C["orange"])},
)

banner(
    slide,
    "下一步改問「正確答案依賴誰」，直接用答題分數找神經元。",
    C["orange"],
    C["orange_pale"],
)

finish(
    slide,
    """最早先確定模型看得到、聽得到。掛空清單要能得到相同輸出，真的關一層才會改變分數。T4 用既有的 ConAct 方法重現單一情緒實驗，方向相同但效果偏弱。接著用 Welch t 檢定，比較兩組平均差相對於雜訊有多大。場景跟物體比，有情緒的片段跟中性片段比。結果百分之五的探索版 B 主要影響聽聲。控制片長後仍有影響。早期 C 的年齡題有百分之二十七拒答。強迫從選項挑時，年齡淨變化變成正零點七點。這項事後檢查沒有改寫原本的驗收結果。""",
)


# 12 ------------------------------------------------------------------------

slide = new_slide(
    "03  方法演進",
    "T11–T13｜改追答案，卻連作答也改了",
    "docs/test-plan.md T11–T13 · T13 重跑結果優先於 T12 與舊摘要",
    accent=C["orange"],
    eyebrow="全位置版本",
)

table(
    slide,
    ["實驗", "新的挑法", "測試集結果"],
    [
        ["T11　看臉", "全位置看臉歸因，取 1%", "看臉 −21.1，場景 −8.6"],
        ["T12　場景", "場景扣物體，取 1%", "場景 −22.8"],
        ["T13　重測", "補齊其他能力的檢查", "場景 −23.7"],
    ],
    [2.40, 4.64, 4.99],
    y=1.79,
    h=2.62,
    header_height=0.58,
    font_size=16.6,
    alignments=["left", "left", "left"],
)

rect(slide, 0.66, 4.61, 12.02, 0.92, C["red_pale"], rounded=True)
tx(
    slide,
    "T13 同時改變聽句子 −7.5 點、聽聲辨性別 +6.7 點",
    0.82,
    4.70,
    11.70,
    0.73,
    size=19,
    min_size=15.5,
    color=C["red"],
    bold=True,
    align="center",
)

banner(
    slide,
    "大幅進步也超出界線。下一版改在讀取媒體時動手。",
    C["orange"],
    C["orange_pale"],
)

finish(
    slide,
    """這一輪直接問哪些閘門支撐正確答案。看臉終於明顯變差，但連場景都受到影響。場景組則先把兩項分數調成可比較的尺度，再用場景扣物體。第一輪只看部分對照，一度很有希望。補齊其他題才發現，聽懂句子和判斷性別都變了。報告摘要沿用 T12 的負二十二點八。這裡採實驗計畫 T13 重跑的負二十三點七。推論是讀題和輸出編號的共同過程也被碰到了。下一步要把位置限制得更精確。這個經驗也提醒我們，目標題掉得多並不等於方法成功。""",
)


# 13 ------------------------------------------------------------------------

slide = new_slide(
    "03  方法演進",
    "T15｜A 只在讀圖時關，場景小幅退步",
    "docs/test-plan.md T15 · docs/results-report.md · A_media_spec 5%",
    accent=A_COLOR,
    eyebrow="A　通過",
)

table(
    slide,
    ["測試集版本", "場景淨變化", "其他能力"],
    [
        ["只按場景挑 5%", "−12.8 點", "看臉猜年齡 −5.3，未通過"],
        ["場景扣物體 5%", "−6.4 點", "其他八項都在 ±1.5 點內"],
    ],
    [3.72, 3.1, 5.21],
    y=1.82,
    h=2.19,
    header_height=0.59,
    font_size=17,
    highlight_rows={1: (C["teal_pale"], C["teal_dark"])},
)

tx(
    slide,
    "26,522 個閘門　｜　95% 區間 [−9.4, −3.8]",
    0.74,
    4.27,
    11.85,
    0.58,
    size=21,
    min_size=17,
    color=A_COLOR,
    bold=True,
    align="center",
)

tx(
    slide,
    "原始正確率　0.86 → 0.79",
    0.74,
    4.96,
    11.85,
    0.46,
    size=18,
    min_size=15,
    color=C["muted"],
    align="center",
)

banner(slide, "A 通過，但模型仍然能認出多數場景。")

finish(
    slide,
    """這次只在圖片那一段算重要度，也只在那段關掉。先看單純按場景挑的版本。它傷場景比較多，卻讓看臉猜年齡超過門檻。最後選的是先把場景和物體的重要度各自除以標準差，也就是各自分數平常的起伏，再相減。這樣偏向挑出對場景比對物體更重要的閘門。請分清楚畫面下方原始正確率和表內的淨變化。淨變化還有扣掉隨機組的影響。這版效果比較小，換來其他題的穩定。它支持場景有偏向自己的神經元群，但不能說模型已經完全失去場景辨識。""",
)


# 14 ------------------------------------------------------------------------

slide = new_slide(
    "03  方法演進",
    "T14、T16｜B 先避開聽聲也靠的閘門",
    "docs/results-report.md T14、T16 · B_media_excl 5% · 表格為驗證集",
    accent=B_COLOR,
    eyebrow="B　通過",
)

table(
    slide,
    ["驗證集，均取 5%", "看臉情緒", "聽聲情緒", "結果"],
    [
        ["只按看臉挑", "−25.4", "−14.2", "兩邊都傷"],
        ["看臉扣聽聲", "−25.9", "+14.2", "聽聲大幅變好"],
        ["排除聽聲前 10%", "−24.0", "+0.7", "送測試集"],
    ],
    [4.05, 2.37, 2.37, 3.24],
    y=1.83,
    h=2.86,
    header_height=0.59,
    font_size=17,
    highlight_rows={2: (C["blue_pale"], B_COLOR)},
)

tx(
    slide,
    "先排除聽聲重要度絕對值最大的 10%，再挑看臉最高的 5%。",
    0.76,
    4.94,
    11.80,
    0.58,
    size=17.6,
    min_size=14,
    color=C["muted"],
    align="center",
)

banner(
    slide,
    "測試集看臉 −20.8 點 [−23.8, −18.1]，聽聲 −2.2 點。",
    B_COLOR,
    C["blue_pale"],
)

finish(
    slide,
    """先看驗證集。只挑看臉分數高的閘門，聽聲也受傷。原來聽聲的重要度有正有負，加起來很小，不代表每一個都小。照搬場景的相減法，又會特別選到聽聲分數很負的閘門，結果聽聲反而大幅進步。最後先看絕對值，也就是不管方向只看影響大小。排除聽聲最重要的百分之十，再挑看臉最高的二萬六千五百二十二個。測試時聽聲仍有負二點二點，區間是負四點四到負零點二，雖然不含零，仍在事先允許的五點範圍內。""",
)


# 15 ------------------------------------------------------------------------

slide = new_slide(
    "03  方法演進",
    "T17、T18｜C 還要保護年齡判斷和作答",
    "docs/results-report.md T17、T18 · C_media_excl2 · 測試集",
    accent=C_COLOR,
    eyebrow="C　主要版未過",
)

table(
    slide,
    ["版本", "聽聲情緒", "聽聲年齡", "問題"],
    [
        ["T17　排除看臉，1%", "−21.8", "−8.7", "部分來自拒答"],
        ["T18　四項排除，5%", "−23.9", "−10.0", "主要版本未過"],
        ["T18　四項排除，1%", "−13.9", "−3.1", "次要版本通過"],
    ],
    [4.18, 2.17, 2.17, 3.51],
    y=1.77,
    h=2.85,
    header_height=0.60,
    font_size=16.4,
    highlight_rows={
        1: (C["red_pale"], C["red"]),
        2: (C["orange_pale"], C["orange"]),
    },
)

tx(
    slide,
    "排除四項　看臉情緒、聽聲性別、聽聲年齡、願意給出選項",
    0.72,
    4.83,
    11.89,
    0.58,
    size=17.8,
    min_size=14,
    color=C["muted"],
    align="center",
)

banner(
    slide,
    "5% 的年齡區間 [−16.7, −2.7]。強迫選答案仍有 −5.6 點。",
    C["red"],
    C["red_pale"],
)

finish(
    slide,
    """把看臉的做法反過來，只保護看臉還不夠。模型聽完聲音，有時只說我不確定。於是我們把年齡答得對和願不願意給選項拆開計分。連同看臉和聽聲辨性別，一共四項。每項都先排除重要度絕對值最大的百分之十，再挑聽聲情緒分數高的閘門。驗證集照規則選出百分之五。但到測試集，即使一定要模型選個編號，年齡題仍然退步。這次很難全推給拒答。縮小成百分之一後，才保住年齡題。這也是為什麼最後的聽聲效果比主要版本小。""",
)


# 16 ------------------------------------------------------------------------

slide = new_slide(
    "03  方法演進",
    "T19｜C 換新題仍有效，為何只叫候選？",
    "docs/test-plan.md T18、T19 · docs/results-report.md · C_media_excl2 1%",
    accent=C_COLOR,
    eyebrow="C　候選",
)

table(
    slide,
    ["測試題", "聽聲情緒與 95% 區間", "聽聲年齡"],
    [
        ["T18　次要版本", "−13.9 [−17.2, −10.6]", "−3.1"],
        ["T19　新題重測", "−14.0 [−17.6, −10.4]", "−1.7"],
    ],
    [3.73, 5.55, 2.75],
    y=1.81,
    h=2.15,
    header_height=0.60,
    font_size=17.3,
    highlight_rows={1: (C["orange_pale"], C_COLOR)},
)

flow(
    slide,
    [
        ("先看到", "1% 次要版通過", C_COLOR, C["orange_pale"]),
        ("再設計", "T19 新題重測", C_COLOR, C["orange_pale"]),
        ("仍有限制", "同一批 22 位演員", C["muted"], C["white"]),
    ],
    y=4.15,
    h=1.48,
)

banner(
    slide,
    "採用 5,304 個閘門的結果。保留候選資格，避免事後改寫主要結論。",
    C_COLOR,
    C["orange_pale"],
)

finish(
    slide,
    """這裡要交代實驗順序。團隊看過部分驗證結果後，在正式判定前就啟動百分之一的測試。本來說如果選到百分之五就不讀，後來還是改列次要結果。看到百分之一通過後，才設計 T19。這次題目跟 T18 不重疊，聽聲猜年齡加到三百題。但用的還是同一批演員，部分對照題也曾拿來測別的遮罩。新題再度通過，讓我們更有信心。主表採用較新的負十四點零，同時保留候選資格。這樣能把實際量到的效果和實驗證據的強弱分開交代。""",
)


# ---------------------------------------------------------------------------
# 第四節 最終結果
# ---------------------------------------------------------------------------

# 17 ------------------------------------------------------------------------

slide = new_slide(
    "04  最終結果",
    "九項測試一起看，最大的下降都在目標題",
    "docs/site/index.html 主表 · A 採 T15 · B 採 T16 · C 採 T19",
    accent=C["teal"],
    eyebrow="測試集",
)

chart_panel(slide, HEATMAP, y=1.76, h=3.92)

banner(
    slide,
    "A、B 通過預先登記的判準。C 的 1% 重測通過，仍列為候選。",
)

finish(
    slide,
    """請橫著看，每一列就是關掉一群神經元，往右看它在各種題目的變化。深色的格子代表退步比較多。場景、看臉和聽聲各自最深的格子，都在原本想測的地方。要小心，這三列並非同一個時間點的實驗。尤其 C 用的是 T19 新題，所以後面一起關的實驗會回到同批可比較的舊題。另外，原模型認物體、看臉辨性別和聽句子原本就滿分。這些題目可能太容易，零變化不能保證所有相關能力都保留。這張表顯示的是指定測試與指定位置下的結果。""",
)


# 18 ------------------------------------------------------------------------

slide = new_slide(
    "04  最終結果",
    "T20a｜兩群一起關，兩種單獨輸入都受傷",
    "docs/results-report.md T20a · CREMA-D 測試集 · BC_media 聯集",
    accent=B_COLOR,
)

table(
    slide,
    ["CREMA-D", "單獨關對應組", "一起關 B 和 C"],
    [
        ["只給臉", "−20.8", "−20.3 [−23.9, −17.2]"],
        ["只給聲音", "−13.9", "−14.7 [−18.2, −11.2]"],
    ],
    [3.10, 3.64, 5.29],
    y=1.81,
    h=2.16,
    header_height=0.61,
    font_size=17.4,
    highlight_cells={
        (0, 2): (C["blue_pale"], B_COLOR),
        (1, 2): (C["orange_pale"], C_COLOR),
    },
)

tx(
    slide,
    "最後兩組重疊 0 個",
    0.75,
    4.18,
    11.82,
    0.62,
    size=22,
    min_size=18,
    bold=True,
    align="center",
)
tx(
    slide,
    "若不排除、各取 1%，會重疊 519 個。隨機約 112 個。",
    0.76,
    4.96,
    11.81,
    0.45,
    size=17.2,
    min_size=14,
    color=C["muted"],
    align="center",
)

banner(
    slide,
    "零重疊部分來自挑選規則，不能據此斷言模型天生完全分工。",
    B_COLOR,
    C["blue_pale"],
)

finish(
    slide,
    """把兩張清單合併，再重新抽出相同層數分布的隨機對照。每道題仍只給一種材料。看臉和聽聲都明顯退步，另外七項都符合限制。這裡聽聲用 T18 同批的負十三點九，方便公平比較。兩群最後完全沒有重疊，但挑 B 時本來就排除了聽聲最重要的閘門。如果兩邊都不排除，各取百分之一，會重疊五百一十九個，隨機大約一百一十二個。所以不能用最後的零重疊，證明模型天生把這兩件事完全分開。這一頁還沒有同時提供臉和聲音。""",
)


# 19 ------------------------------------------------------------------------

slide = new_slide(
    "04  最終結果",
    "T20b、c｜換 24 位新演員，結果仍在",
    "docs/results-report.md T20b、T20c · RAVDESS · 強度題只作描述",
    accent=C["teal"],
    eyebrow="新演員確認",
)

table(
    slide,
    ["RAVDESS，單位為點", "關 B", "關 C", "一起關"],
    [
        ["看臉辨情緒", "−36.5", "+0.3", "−36.3"],
        ["聽聲辨情緒", "−3.0", "−12.8", "−15.9"],
        ["看臉判斷強度", "−14.7", "−1.5", "−12.3"],
        ["聽聲判斷強度", "−4.0", "−10.7", "−17.2"],
    ],
    [4.47, 2.52, 2.52, 2.52],
    y=1.79,
    h=3.35,
    header_height=0.61,
    font_size=17.2,
    highlight_cells={
        (0, 1): (C["blue_pale"], B_COLOR),
        (1, 2): (C["orange_pale"], C_COLOR),
        (2, 1): (C["blue_pale"], B_COLOR),
        (3, 2): (C["orange_pale"], C_COLOR),
    },
)

tx(
    slide,
    "關 B 後，臉部強度題 100% 答「普通」，正確率剛好 50%。",
    0.72,
    5.27,
    11.90,
    0.40,
    size=16.5,
    min_size=13.5,
    color=C["muted"],
    align="center",
)

banner(
    slide,
    "新資料沒有年齡標籤，仍然無法複查 C 最容易失敗的年齡題。",
    C_COLOR,
    C["orange_pale"],
)

finish(
    slide,
    """換成從沒用來挑神經元的演員，題目文字維持一樣。B 看臉的區間是負四十點五到負三十二點二。C 聽聲的區間是負十四點九到負十點八。兩者單獨關和一起關都通過新資料的判準。額外問表情普通還是強烈，關 B 後每張臉都被答成普通，正確率剛好是百分之五十。這提供一個線索，模型可能連表情的強弱都沒讀好。但這是推論，強度題也沒有列入主要驗收。還有一個缺口，新資料沒有年齡標籤，沒辦法再檢查年齡問題。""",
)


# 20 ------------------------------------------------------------------------

slide = new_slide(
    "04  最終結果",
    "T21｜同時給臉和聲音，補得回來嗎？",
    "docs/results-report.md T21 · CREMA-D 600 題 · RAVDESS 576 題",
    accent=B_COLOR,
    eyebrow="影音一起給",
)

chart_panel(slide, AV_CHART, y=1.74, h=3.96)

banner(
    slide,
    "影音題關 B 後，CREMA-D 有 99% 答中性，RAVDESS 有 94%。",
    B_COLOR,
    C["blue_pale"],
)

finish(
    slide,
    """剛才是把兩組閘門一起關。現在換成把兩種輸入一起給。原先猜想兩邊能互相補位。實際看到，關掉看臉組，即使聲音還在，模型也幾乎全答中性。關掉聽聲組卻只剩小幅退步。兩組一起關時，CREMA-D 的影音題是負二十三點四，RAVDESS 是負四十六點九。可能模型把臉讀成沒有表情，這個訊號又壓過聲音。也可能模型原本就比較依靠臉。這些都是推論。這次同一張遮罩同時套在影片和聲音兩段。下一輪應把干預限制在影片段，才能進一步確認。""",
)


# ---------------------------------------------------------------------------
# 第五節 四題示範
# ---------------------------------------------------------------------------

# 21 ------------------------------------------------------------------------

item = get_demo("A", "places/Places365_val_00002273.jpg")
check_demo(
    item,
    {
        "intact": "/f/fire_station",
        "A": "/h/house",
        "A_random": ["/f/fire_station"] * 3,
    },
)

demo_slide(
    "示範 A｜消防局變成住宅",
    item,
    "問題　這張圖片拍的是哪一種地方？",
    "A",
    "關 A 後",
    A_COLOR,
    "同一張照片、同一個問題，只改動讀圖時的神經元。",
    """我們先看一個最容易理解的例子。照片裡有消防車，也有建築物。題目要求模型從二十種地方中選一個。完整模型答消防局，這也是資料標籤。把 A 那群神經元在圖片位置關掉，答案變成住宅。換成三組逐層數量相同的隨機神經元，每次都還是答消防局。這個例子很適合說明場景辨識的變化。不過我們沒有在這張照片上另外問它是否認得消防車，所以不能憑這一題說它還認得所有物體。整體場景效果仍要回到剛才的負六點四點。""",
    square=True,
)


# 22 ------------------------------------------------------------------------

item = get_demo("B", "ravdess/03-02-01-02-15")
check_demo(
    item,
    {
        "intact": "HAP",
        "B": "NEU",
        "B_random": ["HAP", "HAP", "HAP"],
    },
)

demo_slide(
    "示範 B｜同一張笑臉，答案變成中性",
    item,
    "問題　看這個人的臉，他表達的是哪一種情緒？",
    "B",
    "關 B 後",
    B_COLOR,
    "實際輸入只有無聲影片。畫面列出模型收到的四張影格。",
    """這是 RAVDESS 的一位新演員。請看他的嘴角和笑容。模型收到的是無聲影片，沒有音訊可以幫忙。六選一的題目裡，原模型答開心。關掉 B 之後改答中性。三組隨機對照都仍然回答開心。這段素材也做過自由描述。原本模型說他露出溫暖友善的笑容，關 B 後改成平靜愉快、帶著輕微微笑。這提醒我們，選中性不一定代表所有表情細節都消失。後面的 AUROC 分析會再檢查，模型在選項分數裡還保留多少辨識能力。""",
)


# 23 ------------------------------------------------------------------------

item = get_demo("C", "ravdess/05-02-02-01-13")
check_demo(
    item,
    {
        "intact": "ANG",
        "C": "NEU",
        "C_random": ["ANG", "ANG", "ANG"],
    },
)

demo_slide(
    "示範 C｜生氣的語氣，聽成平靜",
    item,
    "問題　聽這段錄音，說話的人表達什麼情緒？",
    "C",
    "關 C 後",
    C_COLOR,
    "自由描述時，語氣從「生氣」變成「平靜」，台詞仍然聽得懂。",
    """這張彩色圖片是聲譜圖，讓我們在簡報裡看見聲音。橫軸是時間，縱軸是頻率，亮的地方代表那一段頻率的能量比較強。模型實際收到音訊。原模型和三組隨機遮罩都答生氣。關掉 C 後，選擇題改答中性。自由描述原本說語氣生氣，後來說語氣平靜。再問他說了什麼，兩次都能答出 Dogs are sitting by the door。這個例子支持語氣和句子內容可以分開受影響的想法，但是不是所有語音能力都保留，還需要更難的對照題。""",
)


# 24 ------------------------------------------------------------------------

item = get_demo("AV", "ravdess/05-02-02-02-22")
check_demo(
    item,
    {
        "intact": "ANG",
        "B": "NEU",
        "C": "ANG",
        "BC": "NEU",
        "B_random": ["ANG", "ANG", "ANG"],
        "C_random": ["ANG", "ANG", "DIS"],
        "BC_random": ["ANG", "ANG", "ANG"],
    },
)

demo_slide(
    "影音示範｜聲音還在，關 B 仍答中性",
    item,
    "問題　同時看臉和聽聲音，他表達什麼情緒？",
    "B",
    "關 B 後",
    B_COLOR,
    "單獨關 C 仍答生氣。B 和 C 一起關則答中性。",
    """這次上半部是影片影格，下半部是同一段錄音的聲譜圖。原模型回答生氣。只關 B 之後，明明還聽得到聲音，卻回答中性。只關 C 時仍然答生氣，兩組一起關則回答中性。B 的三組隨機對照都答生氣。C 的隨機對照有兩組答生氣，一組答厭惡，並非每一組都正確。這個例子呈現了影音補位的不對稱。示範題是挑選出來的個案，不能拿來估計平均效果。判斷一般情況仍應使用前面的完整測試集。""",
    second_line="關 C　生氣　　　一起關　中性　　　B 的 3 組隨機對照都答生氣",
)


# ---------------------------------------------------------------------------
# 第六節 AUROC、文字與臨床對照
# ---------------------------------------------------------------------------

# 25 ------------------------------------------------------------------------

slide = new_slide(
    "05  換個角度看結果",
    "T22｜幾乎全答中性，真的完全看不出來嗎？",
    "doc/codex/t22_auc.md · docs/site/index.html · CREMA-D 測試集",
    accent=B_COLOR,
    eyebrow="事後重算",
)

two_cards(
    slide,
    [
        (
            "正確率",
            "看最後選了哪個答案。\n\n關 B 後，600 題有 599 題答中性。\n正確率只剩 16.7%。",
            B_COLOR,
            C["white"],
        ),
        (
            "AUROC",
            "看生氣的題目，生氣分數有沒有排得比較高。\n\n0.5 是亂猜。\n1 是完全分得開。",
            A_COLOR,
            C["white"],
        ),
    ],
    y=1.84,
    h=3.64,
)

banner(
    slide,
    "關 B 後，看臉 AUROC 從 0.725 到 0.577，仍保留一點辨識力。",
    B_COLOR,
    C["blue_pale"],
)

finish(
    slide,
    """想像一個學生每次都把中性圈起來，但心裡其實對某些照片比較懷疑是開心。只看他最後圈了什麼，就看不出這個差別。AUROC 會拿真正生氣和沒有生氣的題目相比，看生氣這個分數能不能把兩群排開。每種情緒各算一次，再取平均。零點五代表接近亂猜，一代表完全分得開。關 B 後，模型六百題有五百九十九題答中性。正確率只剩百分之十六點七，但平均 AUROC 還有零點五七七。這表示答案偏好變了，辨識能力也真的少了很多。""",
)


# 26 ------------------------------------------------------------------------

slide = new_slide(
    "05  換個角度看結果",
    "AUROC 看得出剩多少，也看得出傷到哪裡",
    "doc/codex/t22_auc.md · docs/site/index.html · AUROC 差值使用原始尺度",
    accent=B_COLOR,
)

chart_panel(slide, AUC_CHART, y=1.74, h=3.95)

banner(
    slide,
    "關 B 主要傷看臉，關 C 主要傷聽聲。跨任務的 AUROC 變化很小。",
    B_COLOR,
    C["blue_pale"],
)

finish(
    slide,
    """圖上的灰點是完整模型，藍點是關掉之後。最右欄另外扣掉隨機組的影響。看臉關 B 的 AUROC 淨變化是負零點一四六，區間為負零點一七八到負零點一一八。聽聲關 C 是負零點零九四。反過來的兩格幾乎沒動。這也解釋了正確率掉到底時，為什麼還值得看分數。影音一起給時，關 B、關 C、一起關的 AUROC 淨變化分別是負零點一一八、負零點零二三、負零點一四八，大小接近相加。先前正確率已接近最低可達水準，會遮住進一步下降。""",
)


# 27 ------------------------------------------------------------------------

slide = new_slide(
    "05  換個角度看結果",
    "T23｜只給文字，關 B、C 還讀得出情緒",
    "doc/codex/text.md · docs/site/index.html · 只在引句位置關閉",
    accent=A_COLOR,
    eyebrow="文字控制實驗",
)

table(
    slide,
    ["資料與指標", "完整模型", "關 B 的淨變化", "關 C 的淨變化"],
    [
        ["MELD 英文正確率", "47.7%", "+0.8 點", "−2.6 點"],
        ["MELD 英文 AUROC", "0.790", "−0.008", "−0.018"],
        ["CPED 中文正確率", "32.5%", "−0.5 點", "−0.2 點"],
        ["CPED 中文 AUROC", "0.668", "+0.003", "+0.001"],
    ],
    [4.20, 2.20, 2.80, 2.83],
    y=1.76,
    h=3.42,
    header_height=0.59,
    font_size=16.1,
    highlight_cells={(1, 3): (C["orange_pale"], C_COLOR)},
)

tx(
    slide,
    "英文 300 句、中文 600 句。純文字沒有影音，改在那句台詞上關。",
    0.74,
    5.32,
    11.86,
    0.38,
    size=15.7,
    min_size=13,
    color=C["muted"],
    align="center",
)

banner(slide, "四個 AUROC 淨變化都沒有達到 −0.05 的下降門檻。")

finish(
    slide,
    """這次完全不給影片或聲音，只給一句台詞問情緒。純文字沒有媒體位置，所以把 B 或 C 關在那句台詞上，問題和選項照常讀。英文和中文的大部分變化都很小。值得注意的是關 C 的英文 AUROC 淨變化為負零點零一八，區間是負零點零二七到負零點零一零。這表示有小幅影響，不能說完全沒事。但它遠小於事先訂的零點零五門檻。中文原模型本來只答對百分之三十二點五，也缺少上下文。比較保守的結論是，這些實驗沒有看到明顯的文字情緒損傷。""",
)


# 28 ------------------------------------------------------------------------

slide = new_slide(
    "05  換個角度看結果",
    "臨床對照｜讀不到線索，或不知道它代表什麼？",
    "doc/codex/clinical.md · Adolphs 等，2005 · Wright 等，2018 · 行為類比",
    accent=E_COLOR,
    eyebrow="推論，非腦區對應",
)

two_cards(
    slide,
    [
        (
            "讀取受損",
            "SM 很少主動看眼睛。\n提示她看眼睛後，恐懼辨識改善。\n\n部分中風病人聽不出音高、語速的差異。",
            B_COLOR,
            C["blue_pale"],
        ),
        (
            "判斷受損",
            "另一類病人能分辨聲音特徵，卻難以把特徵對到「生氣」。\n\n線索收得到，情緒類別卻配不起來。",
            E_COLOR,
            C["purple_pale"],
        ),
    ],
    y=1.82,
    h=3.72,
)

banner(
    slide,
    "推論　B、C 比較像讀取受損。這個類比只談行為，不主張腦區相同。",
    E_COLOR,
    C["purple_pale"],
)

finish(
    slide,
    """這裡借用真實病例，幫助大家理解兩種可能。研究中的 SM 很少主動看別人的眼睛，所以不容易認出恐懼。提示她看眼睛後，辨認能力就改善。另一些病人難以分辨語音的音高和語速。這些比較像取得線索的過程出了問題。也有病人能聽出聲音特徵，卻不能把特徵和生氣配在一起。這比較像判斷上的困難。模型關 B、C 後，文字情緒大致保留，連表達強度也可能看不清，因此我們推論它比較像讀取受損。這只是行為類比。原始論文的逐篇核查仍待確認。""",
)


# ---------------------------------------------------------------------------
# 第七節 跨輸入的情緒判斷
# ---------------------------------------------------------------------------

# 29 ------------------------------------------------------------------------

slide = new_slide(
    "06  尋找共用的情緒判斷",
    "如果模型有共用的情緒判斷，該怎麼找？",
    "docs/site/index.html · doc/codex/method.md · T24、T25 研究假設",
    accent=E_COLOR,
    eyebrow="待檢驗的假設",
)

for i, (label, color, pale) in enumerate(
    [
        ("看臉的表情", B_COLOR, C["blue_pale"]),
        ("聽聲的語氣", C_COLOR, C["orange_pale"]),
        ("讀文字的語意", A_COLOR, C["teal_pale"]),
    ]
):
    y = 1.92 + 1.12 * i
    rect(slide, 0.72, y, 3.14, 0.89, pale, rounded=True)
    tx(
        slide,
        label,
        0.83,
        y + 0.06,
        2.92,
        0.77,
        size=18,
        min_size=15,
        color=color,
        bold=True,
        align="center",
    )
    tx(
        slide,
        "→",
        3.99,
        y + 0.11,
        0.60,
        0.67,
        size=23,
        min_size=18,
        color=C["muted"],
        align="center",
    )

rect(slide, 4.70, 1.92, 4.00, 3.13, C["purple_pale"], E_COLOR, rounded=True)
tx(
    slide,
    "共用的情緒判斷？",
    4.88,
    2.28,
    3.64,
    0.78,
    size=21,
    min_size=17,
    color=E_COLOR,
    bold=True,
    align="center",
)
tx(
    slide,
    "把讀到的線索\n對到情緒類別",
    4.91,
    3.28,
    3.58,
    1.12,
    size=18,
    min_size=15,
    color=C["ink"],
    align="center",
)

tx(
    slide,
    "→",
    8.86,
    3.11,
    0.60,
    0.71,
    size=23,
    min_size=18,
    color=C["muted"],
    align="center",
)

rect(slide, 9.61, 2.56, 2.96, 1.81, C["white"], C["line"], rounded=True)
tx(
    slide,
    "答案\n「生氣」",
    9.77,
    2.75,
    2.64,
    1.43,
    size=22,
    min_size=18,
    bold=True,
    align="center",
)

tx(
    slide,
    "候選位置改為 post，也就是讀完輸入之後的問題與作答位置。",
    0.76,
    5.36,
    11.79,
    0.39,
    size=16,
    min_size=13,
    color=C["muted"],
    align="center",
)

banner(
    slide,
    "希望三種輸入的情緒辨識一起退步，其他能力仍然保留。",
    E_COLOR,
    C["purple_pale"],
)

finish(
    slide,
    """到目前為止，B 和 C 看起來比較像各自讀取線索。接下來我們換一個問題。如果模型真的有一群神經元，負責把各種線索統整成這是生氣的判斷，那麼關掉它，臉、聲音和文字應該一起受到影響。搜尋位置也要跟著改。先前只在媒體或引句裡找，現在改到讀完刺激之後的位置，程式叫作 post。這裡包含問題、選項與作答相關的處理。圖上的交會點是研究假設，還沒有直接量到這條線路。要避免把讀題或選答案的通用能力誤認為情緒判斷。""",
)


# 30 ------------------------------------------------------------------------

slide = new_slide(
    "06  尋找共用的情緒判斷",
    "T24、T25｜D、D1、E 是怎麼挑出來的？",
    "doc/codex/method.md · doc/codex/shared.md · 定位位置均為 post",
    accent=E_COLOR,
)

table(
    slide,
    ["候選", "怎麼算共同重要度", "怎麼保護其他能力", "取多少"],
    [
        ["D", "看臉、聽聲取較小值", "排除各控制項前 10%", "530 個"],
        ["D1", "沿用 D 的排名", "同樣排除", "5,304 個"],
        ["E", "看臉、聽聲、英文\n三者取最小值", "扣掉五種控制項中\n最大的絕對分數", "530 個"],
    ],
    [1.12, 4.20, 4.45, 2.26],
    y=1.82,
    h=3.41,
    header_height=0.63,
    font_size=16.5,
    header_size=15.2,
    highlight_rows={2: (C["purple_pale"], E_COLOR)},
)

tx(
    slide,
    "五種控制　場景、物體、聽聲性別、聽聲年齡、是否願意回答",
    0.74,
    5.35,
    11.87,
    0.36,
    size=15.4,
    min_size=12.8,
    color=C["muted"],
    align="center",
)

banner(
    slide,
    "取最小值，讓每一種輸入都很重要的神經元優先。",
    E_COLOR,
    C["purple_pale"],
)

finish(
    slide,
    """D 先把看臉和聽聲的重要度調到可比較的尺度。每個神經元只拿兩邊較小的分數排名。這樣只擅長一邊的神經元就不容易排到前面。再排除對其他五項能力影響最大的部分。前五百三十個叫 D，前五千三百零四個叫 D1。D 包含在 D1 裡，兩者不能算獨立驗證。D1 在英文的 AUROC 淨變化約負零點零四八，未達原訂門檻。後來新增 E，把英文訓練句也放進定位，並改用連續扣分。這次同時改了兩件事，無法單獨判定是哪一件帶來差異。""",
)


# 31 ------------------------------------------------------------------------

slide = new_slide(
    "06  尋找共用的情緒判斷",
    "初看很有希望，但 E 也讓模型更愛答中性",
    "doc/codex/shared.md · docs/site/index.html · T24、T25 限選正確率",
    accent=E_COLOR,
    eyebrow="探索性候選",
)

table(
    slide,
    ["輸入", "關 D", "關 D1", "關 E", "關 E 後答中性"],
    [
        ["看臉", "−2.78", "−17.8", "−10.0", "79.7%"],
        ["聽聲", "−12.67", "−23.1", "−19.0", "92.3%"],
        ["英文文字", "−3.56", "−11.6", "−9.3", "58.7%"],
        ["中文文字", "−2.28", "−5.3", "−5.9", "78.7%"],
    ],
    [2.38, 1.84, 1.88, 1.88, 4.05],
    y=1.76,
    h=3.48,
    header_height=0.61,
    font_size=16.5,
    highlight_cells={
        (0, 3): (C["purple_pale"], E_COLOR),
        (1, 3): (C["purple_pale"], E_COLOR),
        (2, 3): (C["purple_pale"], E_COLOR),
        (3, 3): (C["purple_pale"], E_COLOR),
    },
)

tx(
    slide,
    "正確率差的單位為百分點。此處從選項編號中直接挑分數最高者。",
    0.74,
    5.35,
    11.87,
    0.37,
    size=15.5,
    min_size=12.6,
    color=C["muted"],
    align="center",
)

banner(
    slide,
    "中文正確率 −5.9 點，AUROC 卻只有 −0.012，區間還包含 0。",
    E_COLOR,
    C["purple_pale"],
)

finish(
    slide,
    """只看正確率，E 很有吸引力。五百三十個神經元，就讓看臉、聽聲、英文和中文一起下降。八項非情緒對照的正確率都在正負三點內。不過場景仍有負二點八點，區間不含零。更重要的是，模型變得很常選中性。聽聲有百分之九十二點三答中性。中文正確率掉了五點九點，AUROC 卻只下降零點零一二，區間還包含零。這裡直接比較第一個回答位置的選項分數，跟早期生成答案的評分方式不同。這些候選也都沒有通過原先跨輸入的 AUROC 門檻，所以需要更嚴格的排除實驗。""",
)


# 32 ------------------------------------------------------------------------

slide = new_slide(
    "06  尋找共用的情緒判斷",
    "T26｜先排除三種更簡單的解釋",
    "docs/test-plan.md T26 · adl/t26.py · 判準在結果出來前寫好",
    accent=E_COLOR,
    eyebrow="預先登記",
)

three_cards(
    slide,
    [
        (
            "一　偏愛中性？",
            "拿掉中性選項。\n\n五選一時，情緒辨識還會一起變差嗎？",
            E_COLOR,
        ),
        (
            "二　只是不會配詞？",
            "不用情緒名稱。\n\n看哪個選項和參考片段表達相同感受。",
            B_COLOR,
        ),
        (
            "三　一般作答壞了？",
            "保留配對格式。\n\n改問同一個人、同一句話、同類問題。",
            C_COLOR,
        ),
    ],
    y=1.83,
    h=3.69,
)

banner(
    slide,
    "五選一的完整模型至少 35% 才判讀。配對題至少要有 60%。",
    E_COLOR,
    C["purple_pale"],
)

finish(
    slide,
    """T26 在看到結果之前，先列出三種替代解釋。第一，E 可能只是把答案推向中性，所以直接拿掉這個選項。第二，模型可能只是不會把感受配到情緒詞，所以改問兩段材料的感受是否相同。第三，模型可能連比較和作答都出問題，所以用完全相同的格式問非情緒問題。測試用 RAVDESS、英文和中文驗證資料，沒有拿來定位 E。看臉、聽聲英文三組都要至少下降五點，而且區間上限小於零，才符合前兩項的效果要求。中文只描述。若完整模型連基本門檻都過不了，該題型就不能拿來下結論。""".replace(
        "看臉、聽聲英文", "看臉、聽聲、英文"
    ),
)


# 33 ------------------------------------------------------------------------

slide = new_slide(
    "06  尋找共用的情緒判斷",
    "T26a｜拿掉中性後，E 只剩看臉通過",
    "results/runs/t26_report.md · results/runs/t26/summary.json · 五選一",
    accent=E_COLOR,
    eyebrow="E 未通過",
)

chart_panel(slide, T26_CHART, y=1.74, h=3.95)

banner(
    slide,
    "D1 的看臉 −7.7、聽聲 −7.5，英文只有 −3.2。也未通過。",
    E_COLOR,
    C["purple_pale"],
)

finish(
    slide,
    """圖上的點是關 E 的淨變化，橫線是百分之九十五區間。拿掉中性後，看臉仍有負六點三點，整個區間在零以下。聽聲剩負三點三，英文剩負二點四，兩者的區間都包含零。中文甚至是正零點八。D1 的臉和聲音有過，英文沒有。這次聽聲和英文的結果比之前小很多，但資料集和題型也換了，不能把兩次結果直接相減當成中性偏好的精確效果。現有證據比較支持 E 主要影響中性偏好，仍可能有部分辨識效果。它不符合跨三種輸入的情緒判斷標準。""",
)


# 34 ------------------------------------------------------------------------

slide = new_slide(
    "06  尋找共用的情緒判斷",
    "T26b–d｜配對題本身就量不到能力",
    "results/runs/t26_report.md · docs/test-plan.md T26b、T26c、T26d",
    accent=E_COLOR,
    eyebrow="部分無法判讀",
)

table(
    slide,
    ["題型", "完整模型正確率", "判讀"],
    [
        ["情緒配對，臉／聲／英／中", "51.5%／41.0%／55.5%／55.0%", "全部低於 60%"],
        ["同一人，臉／聲", "39.0%／57.5%", "無法判讀"],
        ["聽聲辨同一句話", "100%", "E、D1 都是 0.0 點"],
        ["TREC 同類問題", "64.5%", "E −3.0，D1 −1.3"],
    ],
    [4.15, 4.70, 3.18],
    y=1.76,
    h=3.31,
    header_height=0.59,
    font_size=15.1,
    header_size=15,
    highlight_rows={
        0: (C["red_pale"], C["red"]),
        1: (C["orange_pale"], C_COLOR),
    },
)

tx(
    slide,
    "移除中性後，B 看臉 −15.3、C 聽聲 −7.8。原來的讀取效果仍在。",
    0.73,
    5.24,
    11.89,
    0.45,
    size=16,
    min_size=13,
    color=C["muted"],
    align="center",
)

banner(
    slide,
    "實測　E 和 D1 都沒有通過。跨輸入的情緒判斷神經元仍未找到。",
    E_COLOR,
    C["purple_pale"],
)

finish(
    slide,
    """情緒配對的完整模型只答對約四到五成，連看臉配對都有百分之九十八選第二個。拿已知能傷看臉的 B 和傷聽聲的 C 做陽性對照，也沒有測出預期效果。陽性對照就是先用已知有效的方法，確認這把尺量得出變化。因此這些配對結果無法判讀。一般作答控制中，只有同一句話和 TREC 達到基本門檻，E 和 D1 都符合限制。次要的位置檢查 E_ar 從參考結束後就關，TREC 為負四點七，也沒有救回情緒配對。好消息是五選一時 B 和 C 仍各自有效，支持它們的效果不能全用中性偏好解釋。""",
)


# ---------------------------------------------------------------------------
# 第八節 限制與下一步
# ---------------------------------------------------------------------------

# 35 ------------------------------------------------------------------------

slide = new_slide(
    "07  限制與下一步",
    "哪些結論可以帶走，哪些還不能說？",
    "docs/results-report.md 限制 · docs/site/index.html · doc/codex/clinical.md",
    accent=C["orange"],
)

table(
    slide,
    ["目前有資料支持", "還不能推到這麼遠"],
    [
        ["A 只傷場景，符合 T8 規則", "A 的效果小，模型仍能認出多數場景"],
        ["B 看臉的下降很清楚", "原模型偏中性，部分控制題太容易"],
        ["C 的 1% 在新題、新演員重現", "原主要版失敗，新演員缺年齡標籤"],
        ["媒體位置能分開影響臉與聲音", "尚未證明所有位置都能維持選擇性"],
        ["E 沒通過預設的跨輸入判準", "尚未排除其他判斷機制或其他模型"],
    ],
    [5.78, 6.25],
    y=1.74,
    h=4.02,
    header_height=0.60,
    font_size=15.7,
    alignments=["left", "left"],
    first_bold=False,
)

banner(
    slide,
    "只研究一個模型。多次嘗試沒有全面校正，部分對照題樣本也偏少。",
    C_COLOR,
    C["orange_pale"],
)

finish(
    slide,
    """這裡是交接時最容易說得太滿的地方。我們只研究一個模型。主要情緒資料來自演員，台詞種類也有限。有些控制題只有一百二十到一百五十題，區間自然比較寬。部分題目原本就是滿分，不容易測到細微差異。挑選時還刻意避開其他能力的重要神經元，因此最後的選擇性有一部分來自設計。各輪試過多個比例與版本，沒有全面做多重比較校正。只做歸零，也尚未比較用平均值取代輸出的做法。這些限制不會抹掉量到的數字，但會限制我們能從數字推出多大的結論。""",
)


# 36 ------------------------------------------------------------------------

slide = new_slide(
    "07  限制與下一步",
    "下一輪先做能分清不同解釋的實驗",
    "docs/results-report.md 建議的下一步 · 以下為研究建議，尚未執行",
    accent=C["teal"],
    eyebrow="建議順序",
)

table(
    slide,
    ["優先項目", "具體怎麼做", "想排除什麼"],
    [
        ["影音補位", "影音題只在影片位置關 B", "錯誤的臉部線索是否壓過聲音"],
        ["正式確認 C", "預先固定 1%，找有年齡標籤的新演員", "次要結果與年齡混淆"],
        ["找判斷機制", "先改良配對題，完整模型通過再消融", "測量工具本身失效"],
        ["檢查讀取範圍", "換選項、控制音量、比較不同關閉位置", "音量、標籤與位置造成的假象"],
        ["擴充 A 與對照", "試 10%，加難題並保留選項分數", "效果太小與拒答造成的誤判"],
    ],
    [2.55, 5.16, 4.32],
    y=1.74,
    h=4.03,
    header_height=0.60,
    font_size=14.7,
    header_size=15.2,
    alignments=["left", "left", "left"],
    highlight_rows={0: (C["teal_pale"], C["teal_dark"])},
)

banner(slide, "執行之前，先把假設、主要版本、資料切分和通過條件寫進 test-plan。")

finish(
    slide,
    """如果由我安排下一輪，我會先做影音題只關影片位置的 B，因為它直接檢驗聲音為什麼救不回來。接著把 C 的百分之一正式寫成主要版本，換有年齡標籤的新資料驗收。搜尋共用情緒判斷之前，優先把配對題改到完整模型能穩定答對，再確認陽性對照有效。其他值得做的有音量正規化、低強度片段定位、換答案代號、比較所有位置歸零與平均值消融。場景可以試更大的比例，但要保留完整的非目標檢查。這些全是建議，沒有把尚未量到的結果當成已知事實。""",
)


# ---------------------------------------------------------------------------
# 第九節 接手實務
# ---------------------------------------------------------------------------

# 37 ------------------------------------------------------------------------

slide = new_slide(
    "08  接手實務",
    "要改什麼，先開哪個檔案？",
    "AGENTS.md · adl/ · scripts/ · docs/test-plan.md · docs/results-report.md",
    accent=C["navy2"],
)

table(
    slide,
    ["想做的事", "程式或文件", "負責內容"],
    [
        ["改問題、標籤", "adl/tasks.py", "任務、選項、答案解析"],
        ["改資料切分", "adl/manifest.py", "建立固定的題目清單"],
        ["算重要度", "adl/attribute.py", "分位置記錄答案依賴"],
        ["挑神經元", "adl/select.py", "排名、扣除、排除、隨機組"],
        ["改關閉位置", "adl/lesion.py", "掛 hook，把 gate 輸出歸零"],
        ["改評測與重跑", "adl/evaluate.py", "逐題推理、續跑、儲存答案"],
        ["重做排除實驗", "adl/t26.py", "五選一、配對、位置對照"],
    ],
    [3.05, 3.87, 5.11],
    y=1.72,
    h=4.84,
    header_height=0.58,
    font_size=15.0,
    header_size=15.3,
    alignments=["left", "left", "left"],
    highlight_rows={
        3: (C["teal_pale"], C["teal_dark"]),
        4: (C["blue_pale"], B_COLOR),
    },
)

finish(
    slide,
    """第一次接手，建議先開 tasks.py，了解模型到底收到什麼問題。接著看 select.py 怎麼挑清單，再到 lesion.py 看輸出在哪裡被改成零。evaluate.py 把以上步驟接起來，逐題保存預測。重要度的計算放在 attribute.py。最後一輪的特殊配對實驗則集中在 t26.py。實驗設計和事先判準查 docs/test-plan.md，最後結論查 docs/results-report.md。腳本都在 scripts 資料夾。每題的答案與摘要在 results/runs。外部的 VWFA-Localization 是 Git 子模組，原始媒體、模型權重和大量活化值則保留在伺服器。""",
)


# 38 ------------------------------------------------------------------------

slide = new_slide(
    "08  接手實務",
    "GPU 使用規則｜三台合計最多 50 GB VRAM",
    "專案負責人提供的實驗室規則 · docs/test-plan.md T11 曾發生超額終止",
    accent=C["red"],
    eyebrow="執行前必讀",
)

table(
    slide,
    ["主機", "硬體", "本專案可用上限", "用途"],
    [
        ["cml30", "8 張，約 48 GB／張", "一次最多 1 張", "主要實驗"],
        ["cml9", "6 張 RTX 4090，24 GB／張", "最多 2 張", "實驗與評測"],
        ["cml18", "9 張 RTX 3090，24 GB／張", "最多 2 張", "可用的替代主機"],
    ],
    [1.72, 4.56, 3.18, 2.57],
    y=1.78,
    h=2.79,
    header_height=0.60,
    font_size=15.7,
    header_size=15.1,
    highlight_rows={0: (C["red_pale"], C["red"])},
)

tx(
    slide,
    "每次跑 GPU 前先查 nvidia-smi，挑負擔最低的卡。",
    0.74,
    4.79,
    11.86,
    0.67,
    size=20,
    min_size=16,
    color=C["navy"],
    bold=True,
    align="center",
)

banner(
    slide,
    "禁止 cml30 與 cml9／cml18 同時跑 GPU。跨主機合計超額會被終止。",
    C["red"],
    C["red_pale"],
)

finish(
    slide,
    """這一頁請務必記住。VRAM 就是顯示卡上的記憶體。實驗室規則是同一時間，三台伺服器上我們使用的 VRAM 加起來最多五十 GB。超過時監控程式會直接終止工作。cml30 每張卡約四十八 GB，所以一次最多一張。cml9 和 cml18 每張二十四 GB，可以用兩張，但跨主機仍然要算總量，不能各開兩張。也不要一邊在 cml30 跑，一邊在其他主機跑 GPU。伺服器是多人共用的。啟動前先看 nvidia-smi，確認自己的其他工作也已結束，再選負擔最低的卡。T11 曾經因此被終止過。""",
)


# 39 ------------------------------------------------------------------------

slide = new_slide(
    "08  接手實務",
    "程式放本機硬碟，模型快取也要指定",
    "專案負責人提供的伺服器路徑 · AGENTS.md · 僅為操作示意",
    accent=C["navy2"],
)

table(
    slide,
    ["路徑", "用途"],
    [
        ["/tmp2/rayhuang/adl/repo/", "每台主機自己的硬碟，從這裡執行"],
        ["/tmp2/rayhuang/adl/runs/", "該台主機的實驗輸出"],
        ["/tmp2/rayhuang/adl/hf/", "已下載的模型快取"],
        ["/project/g_robin/rayhuang", "共用 NFS，只用來存放東西"],
    ],
    [5.34, 6.69],
    y=1.74,
    h=2.96,
    header_height=0.56,
    font_size=15.8,
    alignments=["left", "left"],
    highlight_rows={0: (C["teal_pale"], C["teal_dark"])},
)

code_panel(
    slide,
    "已完成安裝的伺服器，每次進入環境後設定",
    [
        "export HF_HOME=/tmp2/rayhuang/adl/hf  HF_HUB_OFFLINE=1",
    ],
    y=4.90,
    h=0.95,
    size=15.8,
)

banner(
    slide,
    "家目錄由三台共用。漏設模型快取，可能重新下載 21 GB 到家目錄。",
    C["orange"],
    C["orange_pale"],
    y=6.03,
    h=0.68,
)

finish(
    slide,
    """三台機器的家目錄是共用的 NFS。NFS 就是透過網路掛進來的檔案系統。共用方便，但大量讀寫很慢。真正跑實驗要進每台主機自己的 tmp2 硬碟。程式放在 adl 下面的 repo，資料、模型與 runs 放在旁邊。特別注意，同名的 tmp2 路徑在不同主機上不會自動同步。環境安裝完成以後，要指定 HF_HOME，並設定離線模式 HF_HUB_OFFLINE 等於一。漏設可能把二十一 GB 的模型重新抓到共用家目錄。若某台主機缺模型，先確認本機快取是否完整，再安排安裝。""",
)


# 40 ------------------------------------------------------------------------

slide = new_slide(
    "08  接手實務",
    "第一次啟動，先確認環境和基本測試",
    "AGENTS.md · scripts/server_setup.sh · scripts/fetch_data.sh · adl/smoke.py",
    accent=C["navy2"],
)

code_panel(
    slide,
    "伺服器操作順序　已有環境可跳過安裝與下載",
    [
        "cd /tmp2/rayhuang/adl/repo/",
        "bash scripts/server_setup.sh",
        "bash scripts/fetch_data.sh",
        "source /tmp2/rayhuang/adl/venv/bin/activate",
        "export HF_HOME=/tmp2/rayhuang/adl/hf  HF_HUB_OFFLINE=1",
        "python -m adl.manifest",
        "nvidia-smi",
        "bash scripts/gpu_run.sh 24576 python -m adl.smoke",
    ],
    y=1.75,
    h=4.00,
    size=15.6,
)

banner(
    slide,
    '驗收　/tmp2/rayhuang/adl/runs/smoke.json 必須顯示 "pass": true',
    C["teal_dark"],
    C["teal_pale"],
)

finish(
    slide,
    """這些是伺服器上的操作示意。接手前先檢查現有環境，已經安裝好就不要重抓模型或資料。全新環境才需要執行安裝和下載腳本。安裝完成再開啟離線模式。接著啟用 Python 虛擬環境，建立固定切分的題目清單。第一次跑 GPU 前先查使用量，遵守前面的總量規則。smoke 是基本健康檢查，會測圖片、聲音、影片和關閉神經元的功能。跑完要打開 smoke.json，確認 pass 為 true。RAVDESS 另外有 fetch_ravdess.sh 與專用的資料準備流程，不能假設一般下載腳本已包含它。""",
)


# 41 ------------------------------------------------------------------------

slide = new_slide(
    "08  接手實務",
    "重跑實驗｜先確認遮罩，再換新的 tag",
    "adl/evaluate.py · scripts/run_t14.sh · docs/results-report.md 重現方式",
    accent=C["navy2"],
)

table(
    slide,
    ["最終遮罩", "相對於伺服器 runs/masks/ 的路徑", "關閉位置"],
    [
        ["A　5%", "A_media_spec/target_5.npy", "media"],
        ["B　5%", "B_media_excl/target_5.npy", "media"],
        ["C　1%", "C_media_excl2/target_1.npy", "media"],
    ],
    [2.24, 6.91, 2.88],
    y=1.71,
    h=2.26,
    header_height=0.53,
    font_size=14.8,
    header_size=14.5,
    alignments=["left", "left", "center"],
)

code_panel(
    slide,
    "本機重算報表，不需要載入模型",
    [
        "python -m adl.report results/runs/baseline",
        "python -m adl.t11_report results/runs test C19",
        "python -m adl.av_report results/runs",
    ],
    y=4.14,
    h=1.57,
    size=14.4,
)

banner(
    slide,
    "相同設定可續跑，已有題號會跳過。任何評測設定改動都要換 --tag。",
    C["orange"],
    C["orange_pale"],
)

finish(
    slide,
    """先區分重算報表和重新跑模型。畫面下方三個指令讀取已有預測，不需要 GPU。真正重做消融，要先確認伺服器上的遮罩檔存在。這些 npy 檔受到 Git 忽略，本機可能沒有。用 evaluate 模組時指定 tasks、split、masks、where 和 tag。最終三組要明確寫 where media，預設值是 all。T19 的完整實驗可以參考 scripts/run_t14.sh 裡的 test_fresh 步驟，並指定 C_media_excl2 的百分之一。重新評測前先查 GPU。相同輸出路徑會略過已有題號，改設定務必換新的 tag，否則可能混合不同實驗。""",
)


# 42 ------------------------------------------------------------------------

slide = new_slide(
    "08  接手實務",
    "只拉本次結果，先保護尚未提交的工作",
    "專案負責人提供的 Git 狀態與同步規則 · 實際接手時需再次檢查",
    accent=C["red"],
    eyebrow="避免覆蓋",
)

code_panel(
    slide,
    "本機 repo 根目錄　先用 --dry-run 預覽",
    [
        "rsync -av --dry-run --include='t21_*/***' --exclude='*' \\",
        "  cml30:/tmp2/rayhuang/adl/runs/ results/runs/",
        "# T26 例外：輸出在 cml30:/tmp2/rayhuang/adl/exp26/out/",
        "git status -sb",
        "git log -1 --oneline",
    ],
    y=1.76,
    h=2.42,
    size=15.0,
)

rect(slide, 0.67, 4.38, 12.00, 1.16, C["white"], C["line"], rounded=True)

tx(
    slide,
    "分支  ablation-run1　　最後提交  34c54f3（T16–T19）",
    0.87,
    4.46,
    11.60,
    0.43,
    size=17.2,
    min_size=14.5,
    color=C["navy"],
    bold=True,
    align="center",
)
tx(
    slide,
    "交接紀錄　T20–T26、網頁、doc/codex/、新增的 adl 程式尚未提交",
    0.87,
    4.98,
    11.60,
    0.39,
    size=15.2,
    min_size=12.8,
    color=C["muted"],
    align="center",
)

banner(
    slide,
    "不要整個同步 runs/。曾經因此把完整結果覆蓋成不完整的舊版本。",
    C["red"],
    C["red_pale"],
)

finish(
    slide,
    """結果要從真正執行實驗的主機拉回本機 repo。這裡以 cml30 的 T26 為例。先用 dry-run 預覽，只包含這次的新資料夾和報告檔，確認清單再移除 dry-run 執行。不要直接同步整個 runs，也不要隨意加刪除選項。之前曾把本機的完整結果蓋成伺服器上的不完整舊版。交接紀錄指出分支是 ablation-run1，最後提交是 34c54f3，範圍到 T19。後續工作尚未提交。實際工作樹狀態待確認，接手先看 status 和 log。不要在沒有備份的情況下重設分支或清掉未追蹤檔案。""",
)


# ---------------------------------------------------------------------------
# 第十節 常見問題及名詞表
# ---------------------------------------------------------------------------

# 43 ------------------------------------------------------------------------

slide = new_slide(
    "09  快速查閱",
    "常見問題｜第一次看報告最容易卡住的地方",
    "docs/site/index.html · docs/results-report.md · docs/test-plan.md",
    accent=C["teal"],
)

faq_items = [
    (
        "G 是什麼？",
        "目標組比隨機組多掉多少。簡報把舊 G 反號，直接顯示變化。",
        A_COLOR,
    ),
    (
        "為什麼有負數？",
        "負數表示退步。正數表示進步。正確率的單位是百分點。",
        B_COLOR,
    ),
    (
        "區間包含 0 代表什麼？",
        "資料無法確定變化方向。不能直接解讀成完全沒有影響。",
        C_COLOR,
    ),
    (
        "關 B 為什麼都答中性？",
        "實測有答案偏好，也有辨識力下降。確切內部原因仍是推論。",
        E_COLOR,
    ),
    (
        "C 都重現了，為什麼還是候選？",
        "原主要版本失敗。1% 是事後採用的次要結果，證據需要分級。",
        C_COLOR,
    ),
]

for i, (question, answer, accent) in enumerate(faq_items):
    y = 1.72 + i * 0.985
    rect(
        slide,
        0.65,
        y,
        12.03,
        0.88,
        C["white"],
        C["line"],
        rounded=True,
    )
    rect(slide, 0.68, y + 0.11, 0.045, 0.66, accent)

    tx(
        slide,
        question,
        0.88,
        y + 0.075,
        4.29,
        0.73,
        size=16.1,
        min_size=13.2,
        bold=True,
        color=accent,
    )
    tx(
        slide,
        answer,
        5.28,
        y + 0.075,
        7.14,
        0.73,
        size=15.4,
        min_size=12.8,
        color=C["ink"],
    )

finish(
    slide,
    """有人問 G 是什麼，就說它扣除了亂關神經元本來就會造成的損失。讀舊報告時記得看符號。簡報裡的負數表示退步，正數表示進步。區間如果包含零，表示這批資料不足以確定變化方向。關 B 後幾乎全部答中性，可能同時有辨識力變弱和答案偏好改變，不能直接說所有資訊都消失。至於 C，次要版本在新題和新演員都得到支持，這點值得報告。但主要版本確實未通過。把它列成候選，是為了保留當初實驗設計的證據等級，避免事後挑出最好看的數字。""",
)


# 44 ------------------------------------------------------------------------

slide = new_slide(
    "09  快速查閱",
    "名詞表｜讀程式和報告時用這一頁",
    "專案代號與位置定義 · adl/lesion.py · adl/t26.py · doc/codex/method.md",
    accent=C["navy2"],
)

left_terms = [
    ("A", "看圖片，辨識場景。"),
    ("B", "看無聲影片，辨識臉部情緒。"),
    ("C", "聽錄音，辨識語氣情緒。"),
    ("D", "臉和聲音共同定位的 530 個閘門。"),
    ("D1", "沿用 D 排名，擴大到 5,304 個。"),
    ("E", "加入英文共同定位的 530 個候選。"),
    ("E_ar", "把 E 從參考片段結束後就關掉。"),
    ("G", "舊報告的額外掉分，本簡報顯示 −G。"),
    ("AUROC", "用選項分數衡量辨識力，0.5 為亂猜。"),
]

right_terms = [
    ("Thinker", "整合輸入、讀題和作答的語言模型。"),
    ("MLP", "每層處理訊息的小型神經網路。"),
    ("gate", "控制神經元訊號的閘門。"),
    ("token", "模型依序處理的輸入小單位。"),
    ("media", "只在圖片、影片或聲音位置關。"),
    ("post", "讀完最後一段輸入後才關。"),
    ("afterref", "參考片段結束後關，包含後續選項。"),
    ("all", "所有位置都關。"),
    ("hook", "模型運算時插入的干預程式。"),
]


def glossary_column(slide, terms, x, w, accent):
    y0 = 1.72
    row_h = 0.513

    for i, (term, definition) in enumerate(terms):
        y = y0 + i * row_h
        fill = C["white"] if i % 2 == 0 else C["gray_pale"]

        rect(
            slide,
            x,
            y,
            w,
            row_h - 0.015,
            fill,
            C["line"],
            line_width=0.35,
        )

        tx(
            slide,
            term,
            x + 0.095,
            y + 0.045,
            1.24,
            row_h - 0.10,
            size=14.1,
            min_size=11.5,
            color=accent,
            bold=True,
            single=True,
        )

        tx(
            slide,
            definition,
            x + 1.39,
            y + 0.035,
            w - 1.47,
            row_h - 0.085,
            size=13.1,
            min_size=10.6,
            color=C["ink"],
            single=True,
        )


glossary_column(slide, left_terms, 0.65, 5.95, C["teal_dark"])
glossary_column(slide, right_terms, 6.73, 5.95, C["blue"])

tx(
    slide,
    "接手時先確認三件事　挑了誰、在哪裡關、跟誰比較。",
    0.76,
    6.43,
    11.81,
    0.37,
    size=16.6,
    min_size=14,
    color=C["navy"],
    bold=True,
    align="center",
)

finish(
    slide,
    """最後把常用代號放在一起。A、B、C 是三種目標能力，也用來簡稱各自挑出的神經元群。D、D1 和 E 是找共用判斷機制時測過的候選。E_ar 沿用 E 的清單，只改成更早開始關閉。右邊幾個英文名稱則是程式裡的操作位置。media 代表在讀取媒體時關，post 是讀完最後一段刺激以後才關，afterref 連後續的選項都包含，all 則是所有位置。之後讀任何一份結果，都先問挑了誰、在哪裡關、跟誰比較。再看它是事先指定的結果，還是看過資料後追加的探索。掌握這些，就能開始接手。""",
)


# ---------------------------------------------------------------------------
# 輸出與基本驗證
# ---------------------------------------------------------------------------

EXPECTED_SLIDES = 44

if len(prs.slides) != EXPECTED_SLIDES:
    raise RuntimeError(
        f"投影片數量錯誤，預期 {EXPECTED_SLIDES}，實際 {len(prs.slides)}。"
    )

if len(records) != EXPECTED_SLIDES:
    raise RuntimeError(
        f"講稿數量錯誤，預期 {EXPECTED_SLIDES}，實際 {len(records)}。"
    )

for index, slide in enumerate(prs.slides, start=1):
    if not slide.notes_slide.notes_text_frame.text.strip():
        raise RuntimeError(f"第 {index} 頁缺少講者備註。")

    for shape in slide.shapes:
        if (
            shape.left < -Inches(0.02)
            or shape.top < -Inches(0.02)
            or shape.left + shape.width > prs.slide_width + Inches(0.03)
            or shape.top + shape.height > prs.slide_height + Inches(0.03)
        ):
            layout_warnings.append(
                f"第 {index} 頁的圖形 {shape.name} 超過頁面邊界。"
            )

pptx_path = OUT / "handoff.pptx"
script_path = OUT / "講稿.md"

prs.save(str(pptx_path))

section_ranges = [
    ("研究問題與模型背景", "01–04"),
    ("資料集與實驗方法", "05–10"),
    ("方法演進與 A、B、C 最終版本", "11–16"),
    ("主結果、新演員與影音實驗", "17–20"),
    ("四道實際示範題", "21–24"),
    ("AUROC、文字情緒與臨床對照", "25–28"),
    ("跨輸入情緒判斷與 T26", "29–34"),
    ("限制與下一步", "35–36"),
    ("程式、伺服器與重跑實務", "37–42"),
    ("常見問題與名詞表", "43–44"),
]

markdown = [
    "# Qwen2.5-Omni-7B 神經元消融專案交接",
    "",
    "共 44 張投影片。以下講稿依序對應 PowerPoint 的講者備註。",
    "",
    "## 閱讀方式",
    "",
    "- 正確率淨變化的單位是百分點。",
    "- 負數代表相對隨機對照退步，正數代表進步。",
    "- T0–T21 舊報告的掉分 G 已反號，區間端點也已重新排序。",
    "- T22–T26 沿用目標組減隨機組的方向。",
    "- AUROC 採用原始尺度，0.5 代表亂猜，1 代表完全分得開。",
    "- 實測結果與推論分開說明。",
    "",
    "## 目錄",
    "",
    "| 投影片 | 章節 |",
    "|---|---|",
]

for label, pages in section_ranges:
    markdown.append(f"| {pages} | {label} |")

markdown.extend(
    [
        "",
        "## 逐頁講稿",
        "",
    ]
)

for record in records:
    markdown.extend(
        [
            f"### {record['number']:02d}　{record['title']}",
            "",
            record["notes"],
            "",
        ]
    )

markdown.extend(
    [
        "---",
        "",
        "## 接手時可直接查閱的指令",
        "",
        "### 本機重算報表",
        "",
        "```bash",
        "python -m adl.report results/runs/baseline",
        "python -m adl.t11_report results/runs test A15",
        "python -m adl.t11_report results/runs test B16",
        "python -m adl.t11_report results/runs test C18",
        "python -m adl.t11_report results/runs test C19",
        "python -m adl.t11_report results/runs test BC20",
        "python -m adl.t11_report results/runs test R20",
        "python -m adl.av_report results/runs",
        "```",
        "",
        "### 伺服器環境",
        "",
        "先確認主機與其他正在執行的工作。三台伺服器合計最多使用 50 GB VRAM。",
        "",
        "```bash",
        "cd /tmp2/rayhuang/adl/repo/",
        "source /tmp2/rayhuang/adl/venv/bin/activate",
        "export HF_HOME=/tmp2/rayhuang/adl/hf",
        "export HF_HUB_OFFLINE=1",
        "nvidia-smi",
        "```",
        "",
        "全新環境才需要先安裝模型和下載資料。",
        "安裝下載階段不要誤開離線模式。",
        "",
        "```bash",
        "bash scripts/server_setup.sh",
        "bash scripts/fetch_data.sh",
        "```",
        "",
        "### 基本檢查",
        "",
        "```bash",
        "python -m adl.manifest",
        "nvidia-smi",
        "bash scripts/gpu_run.sh 24576 python -m adl.smoke",
        "cat /tmp2/rayhuang/adl/runs/smoke.json",
        "```",
        "",
        '確認報告出現 `"pass": true`。',
        "",
        "### 重跑單一遮罩的評測範例",
        "",
        "以下是單一目標遮罩的操作範例。完整實驗還要加入三組逐層等量的隨機對照。",
        "先確認該張卡符合共用規則，並選擇未使用過的 tag。",
        "",
        "```bash",
        "cd /tmp2/rayhuang/adl/repo/",
        "source /tmp2/rayhuang/adl/venv/bin/activate",
        "export HF_HOME=/tmp2/rayhuang/adl/hf",
        "export HF_HUB_OFFLINE=1",
        "nvidia-smi",
        "",
        "bash scripts/gpu_run.sh 24576 python -m adl.evaluate \\",
        "  --tasks face_emotion \\",
        "  --split test \\",
        "  --where media \\",
        "  --masks /tmp2/rayhuang/adl/runs/masks/B_media_excl/target_5.npy \\",
        "  --tag handoff_B_media_fresh",
        "```",
        "",
        "若同一 tag 已存在，重跑前先確認是否確實要續跑。",
        "這個範例未固定每類取樣數，不能直接當成原始 T16 的完整重現。",
        "要重現固定抽樣與隨機組，請依照原實驗腳本及 test-plan 設定。",
        "",
        "### T19 新題實驗的腳本入口",
        "",
        "```bash",
        "nvidia-smi",
        'FAMILIES="C_media_excl2:1" bash scripts/run_t14.sh test_fresh',
        "```",
        "",
        "執行前先檢查腳本中的輸出 tag、已存在的結果和 GPU 配置。",
        "",
        "### 只同步本次的新結果",
        "",
        "在本機 repo 根目錄先預覽。",
        "",
        "```bash",
        "rsync -av --dry-run \\",
        "  --include='t21_*/***' \\",
        "  --exclude='*' \\",
        "  cml30:/tmp2/rayhuang/adl/runs/ results/runs/",
        "```",
        "",
        "`t21_*` 換成這次實驗的前綴。T26 是例外：它的輸出在 `cml30:/tmp2/rayhuang/adl/exp26/out/`，本機放在 `results/runs/t26/`。",
        "",
        "確認清單後再移除 `--dry-run`。實際來源要換成執行該實驗的主機。",
        "禁止整個同步 runs，避免完整結果被其他主機上的舊結果覆蓋。",
        "",
        "### Git 狀態",
        "",
        "```bash",
        "git status -sb",
        "git log -1 --oneline",
        "```",
        "",
        "交接時提供的紀錄為 `ablation-run1`，最後提交 `34c54f3`。",
        "T20–T26、網頁、doc/codex/ 與新增的 adl 程式尚未提交。",
        "實際接手當下的分支、提交與未提交狀態待確認。",
        "",
        "## 主要資料來源",
        "",
        "- `docs/site/index.html`",
        "- `docs/site/demos.json`",
        "- `docs/site/describe.json`",
        "- `docs/results-report.md`",
        "- `docs/test-plan.md`",
        "- `doc/codex/method.md`",
        "- `doc/codex/shared.md`",
        "- `doc/codex/t22_auc.md`",
        "- `doc/codex/text.md`",
        "- `doc/codex/clinical.md`",
        "- `results/runs/t26_report.md`",
        "- `results/runs/t26/summary.json`",
        "- `AGENTS.md`",
        "- `adl/tasks.py`、`adl/select.py`、`adl/lesion.py`",
        "- `adl/evaluate.py`、`adl/attribute.py`、`adl/t26.py`",
        "- 專案負責人提供的伺服器與 Git 交接說明",
        "",
        "## 數字版本與待確認事項",
        "",
        "- T13 場景使用重跑的 −23.7 點。T12 的 −22.8 點保留在方法演進。",
        "- C 的主表使用 T19 新題 −14.0 點。T20 同批比較保留 T18 的 −13.9 點。",
        "- T26 與 T25 使用不同資料，兩次結果不能直接相減估計偏好中性的效果。",
        "- 臨床案例依 repo 內既有整理說明，原始論文的逐篇核查待確認。",
        "- 交接當下的 Git 工作樹與各伺服器實際檔案完整性待確認。",
        "- 本程式只產生 PowerPoint、講稿與圖表。PDF 轉檔及逐頁視覺檢查需另行執行。",
        "",
    ]
)

script_path.write_text("\n".join(markdown), encoding="utf-8")


# ---------------------------------------------------------------------------
# 重新讀入 PPTX，確認檔案與備註可正常解析
# ---------------------------------------------------------------------------

reloaded = Presentation(str(pptx_path))

if len(reloaded.slides) != EXPECTED_SLIDES:
    raise RuntimeError("重新讀入 PowerPoint 後，投影片數量不正確。")

for index, slide in enumerate(reloaded.slides, start=1):
    saved_notes = slide.notes_slide.notes_text_frame.text.strip()
    expected_notes = records[index - 1]["notes"].strip()

    if re.sub(r"\s+", "", saved_notes) != re.sub(r"\s+", "", expected_notes):
        raise RuntimeError(f"第 {index} 頁的講者備註寫入後不一致。")

print()
print("=" * 68)
print("交接簡報已產生")
print("=" * 68)
print(f"PowerPoint  {pptx_path}")
print(f"逐頁講稿    {script_path}")
print(f"圖表資料夾  {FIG}")
print(f"投影片      {len(reloaded.slides)} 張")
print(f"講者備註    {len(records)} 份，已重新讀入核對")
print(
    f"每頁講稿    {min(r['length'] for r in records)}"
    f" 至 {max(r['length'] for r in records)} 字"
)
print(f"圖表字型    {CHART_FONT.get_name()}")
print()

if layout_warnings:
    print("需要留意的項目")
    for warning in dict.fromkeys(layout_warnings):
        print(f"  - {warning}")
    print()

print("以下為轉 PDF 與產生逐頁預覽的指令，程式沒有自動執行。")
print()
print(
    "soffice --headless --convert-to pdf "
    "--outdir doc/handoff doc/handoff/handoff.pptx"
)
print("mkdir -p doc/handoff/preview")
print(
    "pdftoppm -r 60 -png "
    "doc/handoff/handoff.pdf doc/handoff/preview/page"
)
print()
print("請在 PDF 轉檔後檢查各頁文字、字型、圖表及換行。")
