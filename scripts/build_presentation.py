"""Build a clean, presentation-ready 6-slide Widescreen (16:9) PowerPoint deck (.pptx)
aligned 1-to-1 with the 3-minute spoken script and frozen PlantSeg v7 experiment results.

Uses pure Python OOXML (zero external dependencies beyond Pillow) so the project
environment and frozen experiment artefacts remain untouched.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from xml.sax.saxutils import escape
import zipfile

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures" / "full"
OUT_PPTX = ROOT / "reports" / "aip304-cw2-slides.pptx"

# 16:9 widescreen slide canvas in EMUs (13.3333 in x 7.5 in)
EMU_PER_INCH = 914400
SLIDE_W = 12192000
SLIDE_H = 6858000

# Unified editorial palette matching our 5-page report & redesigned figures
NAVY_DARK = "133454"
NAVY = "1E4E79"
NAVY_SOFT = "EFF6FF"
NAVY_BORDER = "BFDBFE"
BERRY = "9D174D"
BERRY_SOFT = "FDF2F8"
BERRY_BORDER = "FBCFE8"
TEAL = "0D9488"
TEAL_SOFT = "F0FDFA"
TEAL_BORDER = "99F6E4"
AMBER = "B45309"
AMBER_FILL = "D97706"
AMBER_SOFT = "FFFBEB"
AMBER_BORDER = "FDE68A"
SLATE = "64748B"
INK = "0F172A"
MUTED = "475569"
LINE = "CBD5E1"
SURFACE = "F8FAFC"
WHITE = "FFFFFF"

FONT_MAIN = "Helvetica Neue"


def emu(inches: float) -> int:
    return int(round(inches * EMU_PER_INCH))


def _rgb(hex_color: str) -> str:
    return f'<a:srgbClr val="{hex_color}"/>'


def _para_xml(
    runs: list[tuple[str, float, str, bool]],
    align: str = "l",
    space_before: float = 0.0,
    space_after: float = 0.0,
    line_pct: int | None = None,
) -> str:
    """Build one DrawingML paragraph from (text, pt_size, hex_color, bold) tuples."""
    ppr_parts = [f'algn="{align}"']
    inner = []
    if line_pct is not None:
        inner.append(f'<a:lnSpc><a:spcPct val="{line_pct}"/></a:lnSpc>')
    if space_before:
        inner.append(f'<a:spcBef><a:spcPts val="{int(round(space_before * 100))}"/></a:spcBef>')
    if space_after:
        inner.append(f'<a:spcAft><a:spcPts val="{int(round(space_after * 100))}"/></a:spcAft>')
    ppr = f'<a:pPr {" ".join(ppr_parts)}>{"".join(inner)}</a:pPr>'

    run_xml = []
    for text, size_pt, color, bold in runs:
        b_attr = ' b="1"' if bold else ' b="0"'
        sz = int(round(size_pt * 100))
        run_xml.append(
            f'<a:r>'
            f'<a:rPr lang="en-GB" sz="{sz}"{b_attr} dirty="0">'
            f'<a:solidFill>{_rgb(color)}</a:solidFill>'
            f'<a:latin typeface="{FONT_MAIN}"/>'
            f'<a:ea typeface="PingFang SC"/>'
            f'<a:cs typeface="{FONT_MAIN}"/>'
            f'</a:rPr>'
            f'<a:t>{escape(text)}</a:t>'
            f'</a:r>'
        )
    if not run_xml:
        run_xml.append('<a:endParaRPr lang="en-GB" sz="1200"/>')
    return f"<a:p>{ppr}{''.join(run_xml)}</a:p>"


@dataclass
class SlideBuilder:
    bg_color: str = WHITE
    notes: str = ""
    shapes: list[str] = field(default_factory=list)
    images: list[tuple[str, Path]] = field(default_factory=list)
    _next_id: int = 2

    def _alloc_id(self) -> int:
        val = self._next_id
        self._next_id += 1
        return val

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str | None = None,
        border: str | None = None,
        border_pt: float = 0.75,
        rounded: bool = False,
        radius: int = 8000,
    ) -> None:
        sid = self._alloc_id()
        geom = (
            f'<a:prstGeom prst="roundRect"><a:avLst><a:gd name="adj" fmla="val {radius}"/></a:avLst></a:prstGeom>'
            if rounded
            else '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
        )
        fill_xml = f"<a:solidFill>{_rgb(fill)}</a:solidFill>" if fill else "<a:noFill/>"
        if border:
            ln_xml = f'<a:ln w="{int(round(border_pt * 12700))}"><a:solidFill>{_rgb(border)}</a:solidFill></a:ln>'
        else:
            ln_xml = "<a:ln><a:noFill/></a:ln>"
        self.shapes.append(
            f'<p:sp>'
            f'<p:nvSpPr><p:cNvPr id="{sid}" name="Shape {sid}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr>'
            f'<a:xfrm><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(w)}" cy="{emu(h)}"/></a:xfrm>'
            f'{geom}{fill_xml}{ln_xml}'
            f'</p:spPr>'
            f'</p:sp>'
        )

    def textbox(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        paragraphs: list[str],
        fill: str | None = None,
        border: str | None = None,
        border_pt: float = 0.75,
        rounded: bool = False,
        radius: int = 8000,
        pad_lr: float = 0.08,
        pad_tb: float = 0.05,
        valign: str = "t",
    ) -> None:
        sid = self._alloc_id()
        geom = (
            f'<a:prstGeom prst="roundRect"><a:avLst><a:gd name="adj" fmla="val {radius}"/></a:avLst></a:prstGeom>'
            if rounded
            else '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
        )
        fill_xml = f"<a:solidFill>{_rgb(fill)}</a:solidFill>" if fill else "<a:noFill/>"
        if border:
            ln_xml = f'<a:ln w="{int(round(border_pt * 12700))}"><a:solidFill>{_rgb(border)}</a:solidFill></a:ln>'
        else:
            ln_xml = "<a:ln><a:noFill/></a:ln>"
        l_ins = emu(pad_lr)
        t_ins = emu(pad_tb)
        body = (
            f'<p:txBody>'
            f'<a:bodyPr wrap="square" lIns="{l_ins}" tIns="{t_ins}" rIns="{l_ins}" bIns="{t_ins}" anchor="{valign}">'
            f'<a:noAutofit/>'
            f'</a:bodyPr>'
            f'<a:lstStyle/>'
            f'{"".join(paragraphs)}'
            f'</p:txBody>'
        )
        self.shapes.append(
            f'<p:sp>'
            f'<p:nvSpPr><p:cNvPr id="{sid}" name="TextBox {sid}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr>'
            f'<a:xfrm><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(w)}" cy="{emu(h)}"/></a:xfrm>'
            f'{geom}{fill_xml}{ln_xml}'
            f'</p:spPr>'
            f'{body}'
            f'</p:sp>'
        )

    def picture_fit(
        self,
        path: Path,
        x: float,
        y: float,
        max_w: float,
        max_h: float,
        align_x: str = "left",
        align_y: str = "top",
        border: str | None = None,
    ) -> tuple[float, float, float, float]:
        """Embed PNG preserving exact native aspect ratio within (max_w, max_h)."""
        with Image.open(path) as im:
            ratio = im.width / im.height
        if max_w / max_h > ratio:
            h = max_h
            w = h * ratio
        else:
            w = max_w
            h = w / ratio
        px = x + (max_w - w) / 2 if align_x == "center" else (x + max_w - w if align_x == "right" else x)
        py = y + (max_h - h) / 2 if align_y == "center" else (y + max_h - h if align_y == "bottom" else y)

        if border:
            self.rect(px - 0.04, py - 0.04, w + 0.08, h + 0.08, fill=WHITE, border=border, border_pt=0.8, rounded=True, radius=3000)

        rid = f"rIdImg{len(self.images) + 1}"
        self.images.append((rid, path))
        sid = self._alloc_id()
        self.shapes.append(
            f'<p:pic>'
            f'<p:nvPicPr>'
            f'<p:cNvPr id="{sid}" name="{escape(path.name)}"/>'
            f'<p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr>'
            f'<p:nvPr/>'
            f'</p:nvPicPr>'
            f'<p:blipFill>'
            f'<a:blip r:embed="{rid}"/>'
            f'<a:stretch><a:fillRect/></a:stretch>'
            f'</p:blipFill>'
            f'<p:spPr>'
            f'<a:xfrm><a:off x="{emu(px)}" y="{emu(py)}"/><a:ext cx="{emu(w)}" cy="{emu(h)}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
            f'</p:spPr>'
            f'</p:pic>'
        )
        return px, py, w, h

    def table(
        self,
        x: float,
        y: float,
        col_widths: list[float],
        row_heights: list[float],
        rows: list[list[tuple[str, str, bool, str, str]]],
        font_pt: float = 11.5,
    ) -> None:
        """Render a styled native PowerPoint table.

        Each cell tuple is (text, text_color, bold, align, bg_color).
        """
        sid = self._alloc_id()
        total_w = sum(col_widths)
        total_h = sum(row_heights)
        grid_cols = "".join(f'<a:gridCol w="{emu(w)}"/>' for w in col_widths)

        tr_xml = []
        for r_idx, (row, rh) in enumerate(zip(rows, row_heights)):
            tc_xml = []
            is_header = r_idx == 0
            is_last = r_idx == len(rows) - 1
            for text, fg, bold, align, bg in row:
                top_border = (
                    f'<a:lnT w="12700"><a:solidFill>{_rgb(NAVY)}</a:solidFill></a:lnT>'
                    if is_header
                    else f'<a:lnT w="6350"><a:solidFill>{_rgb(LINE)}</a:solidFill></a:lnT>'
                )
                bot_border = (
                    f'<a:lnB w="15875"><a:solidFill>{_rgb(NAVY)}</a:solidFill></a:lnB>'
                    if (is_header or is_last)
                    else f'<a:lnB w="6350"><a:solidFill>{_rgb(LINE)}</a:solidFill></a:lnB>'
                )
                p = _para_xml([(text, font_pt if not is_header else font_pt - 0.5, fg, bold)], align=align)
                tc_xml.append(
                    f'<a:tc>'
                    f'<a:txBody><a:bodyPr/><a:lstStyle/>{p}</a:txBody>'
                    f'<a:tcPr marL="82296" marR="82296" marT="45720" marB="45720" anchor="ctr">'
                    f'<a:lnL><a:noFill/></a:lnL><a:lnR><a:noFill/></a:lnR>'
                    f'{top_border}{bot_border}'
                    f'<a:solidFill>{_rgb(bg)}</a:solidFill>'
                    f'</a:tcPr>'
                    f'</a:tc>'
                )
            tr_xml.append(f'<a:tr h="{emu(rh)}">{"".join(tc_xml)}</a:tr>')

        self.shapes.append(
            f'<p:graphicFrame>'
            f'<p:nvGraphicFramePr><p:cNvPr id="{sid}" name="Table {sid}"/>'
            f'<p:cNvGraphicFramePr><a:graphicFrameLocks noGrp="1"/></p:cNvGraphicFramePr><p:nvPr/></p:nvGraphicFramePr>'
            f'<p:xfrm><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(total_w)}" cy="{emu(total_h)}"/></p:xfrm>'
            f'<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/table">'
            f'<a:tbl><a:tblPr firstRow="1" bandRow="0"/><a:tblGrid>{grid_cols}</a:tblGrid>{"".join(tr_xml)}</a:tbl>'
            f'</a:graphicData></a:graphic>'
            f'</p:graphicFrame>'
        )

    def right_arrow(self, x: float, y: float, w: float, h: float, fill: str = SLATE) -> None:
        sid = self._alloc_id()
        self.shapes.append(
            f'<p:sp>'
            f'<p:nvSpPr><p:cNvPr id="{sid}" name="Arrow {sid}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr>'
            f'<a:xfrm><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(w)}" cy="{emu(h)}"/></a:xfrm>'
            f'<a:prstGeom prst="rightArrow"><a:avLst/></a:prstGeom>'
            f'<a:solidFill>{_rgb(fill)}</a:solidFill><a:ln><a:noFill/></a:ln>'
            f'</p:spPr>'
            f'</p:sp>'
        )

    def header(self, kicker: str, title: str, speaker_badge: str, slide_num: int, total: int = 6) -> None:
        # Top subtle accent bar
        self.rect(0.0, 0.0, 13.333, 0.08, fill=NAVY)
        self.rect(10.35, 0.0, 2.983, 0.08, fill=BERRY)
        # Kicker + Title
        self.textbox(
            0.55, 0.22, 9.6, 0.28,
            [_para_xml([(kicker.upper(), 9.5, NAVY, True)])],
            pad_lr=0.0, pad_tb=0.0,
        )
        self.textbox(
            0.55, 0.48, 10.4, 0.52,
            [_para_xml([(title, 21.5, INK, True)])],
            pad_lr=0.0, pad_tb=0.0,
        )
        # Top-right speaker pill (no timestamps on slide; timing kept in Presenter Notes)
        self.textbox(
            11.43, 0.32, 1.35, 0.36,
            [_para_xml([(speaker_badge, 9.5, NAVY, True)], align="ctr")],
            fill=NAVY_SOFT, border=NAVY_BORDER, border_pt=0.8, rounded=True, radius=30000,
            pad_lr=0.05, pad_tb=0.04, valign="ctr",
        )
        # Subtle divider
        self.rect(0.55, 1.07, 12.23, 0.018, fill=LINE)
        # Subtle bottom-left slide marker (keeping bottom-right open for webcam PiP)
        self.textbox(
            0.55, 7.12, 6.0, 0.26,
            [_para_xml([(f"AIP304 CW2 · Option 1  |  Slide {slide_num} / {total}", 8.5, SLATE, False)])],
            pad_lr=0.0, pad_tb=0.0,
        )

    def to_xml(self) -> str:
        return (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
            f'<p:cSld>'
            f'<p:bg><p:bgPr><a:solidFill>{_rgb(self.bg_color)}</a:solidFill><a:effectLst/></p:bgPr></p:bg>'
            f'<p:spTree>'
            f'<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
            f'<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/>'
            f'<a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
            f'{"".join(self.shapes)}'
            f'</p:spTree>'
            f'</p:cSld>'
            f'<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>'
            f'</p:sld>'
        )

    def notes_xml(self) -> str:
        paras = [
            _para_xml([(line, 11.0, INK, False)])
            for line in self.notes.strip().splitlines()
        ] or [_para_xml([("", 11.0, INK, False)])]
        return (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<p:notes xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
            '<p:cSld><p:spTree>'
            '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
            '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/>'
            '<a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
            '<p:sp>'
            '<p:nvSpPr><p:cNvPr id="2" name="Notes Placeholder 1"/>'
            '<p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr>'
            '<p:nvPr><p:ph type="body" idx="1"/></p:nvPr></p:nvSpPr>'
            '<p:spPr/>'
            f'<p:txBody><a:bodyPr/><a:lstStyle/>{"".join(paras)}</p:txBody>'
            '</p:sp>'
            '</p:spTree></p:cSld>'
            '<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>'
            '</p:notes>'
        )


def build_slides() -> list[SlideBuilder]:
    slides: list[SlideBuilder] = []

    # ------------------------------------------------------------------
    # SLIDE 1: Title, Team & Real-World Problem (0:00–0:24 · Speaker A)
    # ------------------------------------------------------------------
    s1 = SlideBuilder(
        bg_color=WHITE,
        notes=(
            "[0:00–0:24 · Speaker A: Chenrui Zhu]\n"
            "Hi everyone—we're Chenrui Zhu, Yize Zheng, and Qi Chen, presenting AIP304 Coursework Two, Option One.\n"
            "Our goal is to recognise both the plant host and its disease from a single field RGB photo.\n"
            "On PlantSeg v7's nine-host, 43-class subset, that means tackling cluttered backgrounds, tiny lesions, "
            "and an 11.8-to-1 class imbalance. Over to Yize for our setup."
        ),
    )
    # Top deep-navy hero header
    s1.rect(0.0, 0.0, 13.333, 2.02, fill=NAVY_DARK)
    s1.rect(0.0, 2.02, 13.333, 0.06, fill=BERRY)
    s1.textbox(
        0.58, 0.24, 8.2, 0.30,
        [_para_xml([("AIP304 MACHINE LEARNING  ·  COURSEWORK 2  ·  OPTION 1: CNN IMAGE CLASSIFICATION", 9.5, "93C5FD", True)])],
        pad_lr=0.0, pad_tb=0.0,
    )
    s1.textbox(
        0.58, 0.56, 8.3, 0.78,
        [_para_xml([("Plant Disease Recognition in the Wild", 29.0, WHITE, True)])],
        pad_lr=0.0, pad_tb=0.0,
    )
    s1.textbox(
        0.58, 1.38, 8.2, 0.42,
        [_para_xml([("Controlled Transfer Learning and Error Analysis on PlantSeg v7", 13.5, "CBD5E1", False)])],
        pad_lr=0.0, pad_tb=0.0,
    )
    # Team identity glass card on top right (clean two-column name / ID alignment)
    s1.rect(9.10, 0.26, 3.68, 1.52, fill="1B4268", border="335D85", border_pt=0.8, rounded=True, radius=10000)
    s1.textbox(
        9.28, 0.36, 3.30, 0.26,
        [_para_xml([("TEAM MEMBERS", 8.5, "93C5FD", True)])],
        pad_lr=0.0, pad_tb=0.0,
    )
    s1.textbox(
        9.28, 0.68, 1.90, 1.00,
        [
            _para_xml([("Chenrui Zhu", 12.0, WHITE, True)], space_after=4),
            _para_xml([("Yize Zheng", 12.0, WHITE, True)], space_after=4),
            _para_xml([("Qi Chen", 12.0, WHITE, True)]),
        ],
        pad_lr=0.0, pad_tb=0.0,
    )
    s1.textbox(
        11.20, 0.68, 1.40, 1.00,
        [
            _para_xml([("2361387", 11.5, "CBD5E1", False)], align="r", space_after=4.5),
            _para_xml([("2362042", 11.5, "CBD5E1", False)], align="r", space_after=4.5),
            _para_xml([("2363203", 11.5, "CBD5E1", False)], align="r"),
        ],
        pad_lr=0.0, pad_tb=0.0,
    )

    # Left hero visual: Figure 1 (dataset_overview.png)
    s1.picture_fit(FIG_DIR / "dataset_overview.png", 0.58, 2.34, 8.65, 4.55, align_x="left", align_y="top", border=LINE)

    # Right vertical challenge cards (positioned cleanly above bottom-right PiP corner)
    challenges = [
        (NAVY, NAVY_SOFT, NAVY_BORDER, "4,219 Audited Images", "9 crops · 43 host–disease classes\nOfficial splits preserved (0 leakage)"),
        (AMBER, AMBER_SOFT, AMBER_BORDER, "11.8× Class Imbalance", "citrus canker (224) vs. banana\ncordana spot (19) in training"),
        (BERRY, BERRY_SOFT, BERRY_BORDER, "In-the-Wild RGB Only", "Clutter, tiny lesions, 30.1% extreme\naspect ratios — no masks or metadata"),
    ]
    for idx, (accent, bg, bd, head, sub) in enumerate(challenges):
        cy = 2.34 + idx * 1.12
        s1.rect(9.45, cy, 0.09, 0.96, fill=accent)
        s1.textbox(
            9.54, cy, 3.24, 0.96,
            [
                _para_xml([(head, 12.5, accent, True)], space_after=2),
                _para_xml([(sub.splitlines()[0], 10.0, INK, False)], space_after=1),
                _para_xml([(sub.splitlines()[1], 10.0, MUTED, False)]),
            ],
            fill=bg, border=bd, border_pt=0.75, pad_lr=0.12, pad_tb=0.08, valign="ctr",
        )

    s1.textbox(
        0.58, 7.05, 8.6, 0.28,
        [_para_xml([("AIP304 CW2 · Option 1  |  Slide 1 / 6", 8.5, SLATE, False)])],
        pad_lr=0.0, pad_tb=0.0,
    )
    slides.append(s1)

    # ------------------------------------------------------------------
    # SLIDE 2: Data Audit & Controlled Experimental Design (0:24–0:52 · Speaker B)
    # ------------------------------------------------------------------
    s2 = SlideBuilder(
        bg_color=WHITE,
        notes=(
            "[0:24–0:52 · Speaker B: Yize Zheng]\n"
            "Thanks, Chenrui. First, a pixel-hash audit gave us 4,219 clean images on the official splits with zero leakage.\n"
            "Using ImageNet ResNet-18, we compared a majority rule and frozen features against three single-factor changes: "
            "unfreezing stage 4, adding class weights, and adding mild flips and colour jitter—all under the same 8-epoch budget.\n"
            "Validation macro-F1 picked our winning model before we touched test data. Now Qi will demo it live."
        ),
    )
    s2.header("Data Audit & Experimental Protocol", "Fair Single-Factor Comparisons Under a Fixed 8-Epoch Budget", "Speaker B", 2)

    # 4-step pipeline cards across top
    steps = [
        ("1 · PIXEL-HASH AUDIT", NAVY, "4,349 to 4,219 clean", "-70 conflicts · -60 cross-split\nOfficial partitions untouched"),
        ("2 · SHARED BACKBONE", TEAL, "ImageNet ResNet-18", "Stages 1–3 frozen in eval()\n224×224 full-frame RGB"),
        ("3 · FIXED BUDGET", AMBER, "8 Epochs · Seed 42", "AdamW (1e-3 head / 1e-4 stg 4)\nOne factor changed per run"),
        ("4 · STRICT SELECTION", BERRY, "Validation Macro-F1", "Equal weight on all 43 classes\nFrozen before test evaluation"),
    ]
    card_w = 2.84
    gap = 0.29
    for idx, (tag, col, main_t, sub_t) in enumerate(steps):
        cx = 0.55 + idx * (card_w + gap)
        s2.rect(cx, 1.28, card_w, 0.06, fill=col)
        s2.textbox(
            cx, 1.34, card_w, 1.12,
            [
                _para_xml([(tag, 8.5, col, True)], space_after=3),
                _para_xml([(main_t, 13.0, INK, True)], space_after=3),
                _para_xml([(sub_t.splitlines()[0], 9.8, MUTED, False)], space_after=1),
                _para_xml([(sub_t.splitlines()[1], 9.8, MUTED, False)]),
            ],
            fill=SURFACE, border=LINE, border_pt=0.75, pad_lr=0.12, pad_tb=0.08, valign="t",
        )
        if idx < 3:
            s2.right_arrow(cx + card_w + 0.06, 1.79, 0.17, 0.18, fill="94A3B8")

    # Clean 5-row controlled matrix table
    s2.textbox(
        0.55, 2.66, 9.8, 0.30,
        [_para_xml([("Predeclared Controlled Matrix (5 Configurations)", 12.5, INK, True)])],
        pad_lr=0.0, pad_tb=0.0,
    )
    t2_rows = [
        [
            ("Configuration", WHITE, True, "l", NAVY),
            ("Trainable Params", WHITE, True, "r", NAVY),
            ("Single Controlled Change", WHITE, True, "l", NAVY),
            ("Reference", WHITE, True, "l", NAVY),
        ],
        [
            ("Majority baseline", MUTED, False, "l", WHITE),
            ("0  (0.0%)", MUTED, False, "r", WHITE),
            ("Always predict citrus canker (most frequent train class)", INK, False, "l", WHITE),
            ("Frequency floor", MUTED, False, "l", WHITE),
        ],
        [
            ("Frozen CNN", SLATE, True, "l", SURFACE),
            ("22,059  (0.2%)", INK, False, "r", SURFACE),
            ("Train fresh 43-way linear head only (stage 4 frozen)", INK, False, "l", SURFACE),
            ("Transfer baseline", MUTED, False, "l", SURFACE),
        ],
        [
            ("Fine-tuned", TEAL, True, "l", WHITE),
            ("8,415,787  (75.2%)", INK, False, "r", WHITE),
            ("Unfreeze residual stage 4 (layer4) with 10× lower LR", INK, False, "l", WHITE),
            ("vs. Frozen CNN", MUTED, False, "l", WHITE),
        ],
        [
            ("Fine-tuned + weights", AMBER, True, "l", SURFACE),
            ("8,415,787  (75.2%)", INK, False, "r", SURFACE),
            ("Add inverse-sqrt class weights (0.495–1.700, 3.43×)", INK, False, "l", SURFACE),
            ("vs. Fine-tuned", MUTED, False, "l", SURFACE),
        ],
        [
            ("Fine-tuned + augmentation", BERRY, True, "l", BERRY_SOFT),
            ("8,415,787  (75.2%)", BERRY, True, "r", BERRY_SOFT),
            ("Add horizontal flips (p=0.5) & mild RGB colour jitter", INK, True, "l", BERRY_SOFT),
            ("vs. Fine-tuned", BERRY, True, "l", BERRY_SOFT),
        ],
    ]
    s2.table(
        0.55, 3.00,
        col_widths=[2.45, 1.80, 4.35, 1.65],
        row_heights=[0.44, 0.48, 0.48, 0.48, 0.48, 0.52],
        rows=t2_rows,
        font_pt=11.0,
    )

    # Bottom-left takeaway strip (leaving bottom-right open for PiP)
    s2.textbox(
        0.55, 6.12, 10.25, 0.68,
        [
            _para_xml([
                ("Why full-frame resizing & Macro-F1?  ", 11.0, NAVY, True),
                ("Full-frame 224×224 preserves edge lesions; Macro-F1 weights rare and common classes equally.", 11.0, INK, False),
            ]),
        ],
        fill=NAVY_SOFT, border=NAVY_BORDER, border_pt=0.8, rounded=True, radius=6000,
        pad_lr=0.16, pad_tb=0.10, valign="ctr",
    )
    slides.append(s2)

    # ------------------------------------------------------------------
    # SLIDE 3: Live Notebook Inference Intermission (0:52–1:32 · Speaker C)
    # ------------------------------------------------------------------
    s3 = SlideBuilder(
        bg_color=NAVY_DARK,
        notes=(
            "[0:52–1:32 · Speaker C: Qi Chen — SWITCH TO JUPYTER NOTEBOOK]\n"
            "Pre-record check: run all preceding cells and pause at 'Try the selected model on one image'.\n\n"
            "SPOKEN LINE (click Run while speaking):\n"
            "Thanks, Yize. I'm running our winning checkpoint—fine-tuned with augmentation—live on a test photo. "
            "It only sees raw RGB pixels—no filename, host tag, or mask—resized full-frame so edge lesions stay intact.\n\n"
            "[Wait ~5–8s for photo + Top-5 table to appear; point to Recorded label & row 0]\n"
            "And there it is: the top prediction is apple black rot, matching the recorded label, with a softmax score "
            "of 0.71—well ahead of the runner-up at 0.27. So how does it hold up across all 853 test images? Back to Chenrui."
        ),
    )
    s3.rect(0.0, 0.0, 13.333, 0.09, fill=BERRY)
    s3.textbox(
        0.72, 1.05, 2.65, 0.40,
        [_para_xml([("LIVE DEMO  ·  SPEAKER C", 10.0, WHITE, True)], align="ctr")],
        fill=BERRY, rounded=True, radius=30000, pad_lr=0.10, pad_tb=0.06, valign="ctr",
    )
    s3.textbox(
        0.72, 1.65, 7.2, 1.30,
        [
            _para_xml([("Live Working Inference", 34.0, WHITE, True)], space_after=4),
            _para_xml([("in Jupyter Notebook", 34.0, "93C5FD", True)]),
        ],
        pad_lr=0.0, pad_tb=0.0,
    )
    s3.textbox(
        0.72, 3.05, 7.1, 0.75,
        [_para_xml([("Executing our validation-selected A800 checkpoint (Fine-tuned + augmentation) directly on a held-out PlantSeg test photograph.", 14.0, "CBD5E1", False)], line_pct=125000)],
        pad_lr=0.0, pad_tb=0.0,
    )

    demo_checks = [
        ("INPUT", "Raw RGB pixels only — zero filename, host metadata, or lesion mask"),
        ("PREPROCESS", "224×224 full-frame resize + ImageNet normalisation (eval mode, no grad)"),
        ("OUTPUT", "Top-5 host–disease predictions with uncalibrated softmax scores"),
    ]
    for idx, (lbl, desc) in enumerate(demo_checks):
        cy = 4.02 + idx * 0.78
        s3.textbox(
            0.72, cy, 7.15, 0.62,
            [_para_xml([(f"{lbl}   ", 10.0, "93C5FD", True), (desc, 11.5, WHITE, False)])],
            fill="1B4268", border="335D85", border_pt=0.8, rounded=True, radius=6000,
            pad_lr=0.16, pad_tb=0.08, valign="ctr",
        )

    # Right notebook cue card (kept above bottom-right PiP area)
    s3.rect(8.35, 1.45, 4.30, 3.90, fill=WHITE, border="93C5FD", border_pt=1.5, rounded=True, radius=10000)
    s3.textbox(
        8.58, 1.65, 3.84, 2.85,
        [
            _para_xml([("NOTEBOOK LIVE CELL", 9.5, BERRY, True)], space_after=8),
            _para_xml([("Try the selected model on one image", 17.5, INK, True)], space_after=12),
            _para_xml([("Checkpoint:  ", 11.0, MUTED, True), ("augmented.pt (ep 8)", 11.0, INK, False)], space_after=6),
            _para_xml([("Default image:  ", 11.0, MUTED, True), ("apple black rot (test #1)", 11.0, INK, False)], space_after=6),
            _para_xml([("Expected top-1:  ", 11.0, MUTED, True), ("apple black rot (~0.71)", 11.0, TEAL, True)], space_after=6),
            _para_xml([("Runner-up:  ", 11.0, MUTED, True), ("tomato late blight (~0.27)", 11.0, INK, False)]),
        ],
        pad_lr=0.0, pad_tb=0.0, valign="t",
    )
    s3.textbox(
        8.65, 4.65, 3.70, 0.44,
        [_para_xml([("Switch to Jupyter & Run Cell", 11.0, WHITE, True)], align="ctr")],
        fill=NAVY, rounded=True, radius=30000, pad_lr=0.10, pad_tb=0.06, valign="ctr",
    )
    s3.textbox(
        0.72, 7.05, 7.0, 0.28,
        [_para_xml([("AIP304 CW2 · Option 1  |  Slide 3 / 6  ·  Switch to Jupyter Notebook", 8.5, "94A3B8", False)])],
        pad_lr=0.0, pad_tb=0.0,
    )
    slides.append(s3)

    # ------------------------------------------------------------------
    # SLIDE 4: Held-Out Benchmark Results & Learning Curves (1:32–1:48 · Speaker A)
    # ------------------------------------------------------------------
    s4 = SlideBuilder(
        bg_color=WHITE,
        notes=(
            "[1:32–1:48 · Speaker A: Chenrui Zhu — Part 1]\n"
            "On all 853 test images, unfreezing stage 4 gave the biggest leap—up 10 points in macro-F1 over frozen features, "
            "weighting all 43 classes equally.\n"
            "Adding mild augmentation raised test macro-F1 another 4.36 points to 69.04%, with 73.51% accuracy.\n"
            "[Click to Slide 5 for WHY augmentation beat class weighting]"
        ),
    )
    s4.header("Held-Out Test Results (NVIDIA A800 · n = 853)", "Stage-4 Fine-Tuning + RGB Augmentation Reaches 69.04% Macro-F1", "Speaker A", 4)

    # Top-left stacked KPI cards
    s4.rect(0.55, 1.24, 0.10, 1.18, fill=BERRY)
    s4.textbox(
        0.65, 1.24, 3.30, 1.18,
        [
            _para_xml([("SELECTED MODEL TEST MACRO-F1", 8.2, BERRY, True)], space_after=1),
            _para_xml([("69.04%", 28.0, BERRY, True)], space_after=1),
            _para_xml([("+4.36 pp vs. Fine-tuned  (73.51% acc.)", 9.8, INK, True)]),
        ],
        fill=BERRY_SOFT, border=BERRY_BORDER, border_pt=0.85, pad_lr=0.14, pad_tb=0.06, valign="ctr",
    )
    s4.rect(0.55, 2.54, 0.10, 1.06, fill=TEAL)
    s4.textbox(
        0.65, 2.54, 3.30, 1.06,
        [
            _para_xml([("STAGE-4 FINE-TUNING LEAP", 8.2, TEAL, True)], space_after=1),
            _para_xml([("+10.04 pp", 24.0, TEAL, True)], space_after=1),
            _para_xml([("54.65% Frozen to 64.68% Fine-tuned", 9.8, MUTED, False)]),
        ],
        fill=TEAL_SOFT, border=TEAL_BORDER, border_pt=0.85, pad_lr=0.14, pad_tb=0.06, valign="ctr",
    )

    # Top-right compact A800 results table
    t4_rows = [
        [
            ("Model", WHITE, True, "l", NAVY),
            ("Ep.", WHITE, True, "ctr", NAVY),
            ("Val F1", WHITE, True, "r", NAVY),
            ("Test F1", WHITE, True, "r", NAVY),
            ("Test Acc.", WHITE, True, "r", NAVY),
            ("Δ Test (pp)", WHITE, True, "r", NAVY),
        ],
        [
            ("Majority", MUTED, False, "l", WHITE),
            ("–", MUTED, False, "ctr", WHITE),
            ("0.31%", MUTED, False, "r", WHITE),
            ("0.33%", MUTED, False, "r", WHITE),
            ("7.62%", MUTED, False, "r", WHITE),
            ("–", MUTED, False, "r", WHITE),
        ],
        [
            ("Frozen CNN", SLATE, True, "l", SURFACE),
            ("8", INK, False, "ctr", SURFACE),
            ("56.22%", INK, False, "r", SURFACE),
            ("54.65%", INK, False, "r", SURFACE),
            ("60.14%", INK, False, "r", SURFACE),
            ("baseline", MUTED, False, "r", SURFACE),
        ],
        [
            ("Fine-tuned", TEAL, True, "l", WHITE),
            ("6", INK, False, "ctr", WHITE),
            ("67.84%", INK, False, "r", WHITE),
            ("64.68%", INK, True, "r", WHITE),
            ("70.69%", INK, False, "r", WHITE),
            ("+10.04", TEAL, True, "r", WHITE),
        ],
        [
            ("Fine-tuned + weights", AMBER, True, "l", SURFACE),
            ("6", INK, False, "ctr", SURFACE),
            ("68.17%", INK, False, "r", SURFACE),
            ("64.14%", INK, False, "r", SURFACE),
            ("70.46%", INK, False, "r", SURFACE),
            ("-0.54", AMBER, True, "r", SURFACE),
        ],
        [
            ("Fine-tuned + augmentation *", BERRY, True, "l", BERRY_SOFT),
            ("8", BERRY, True, "ctr", BERRY_SOFT),
            ("68.45%", BERRY, True, "r", BERRY_SOFT),
            ("69.04%", BERRY, True, "r", BERRY_SOFT),
            ("73.51%", BERRY, True, "r", BERRY_SOFT),
            ("+4.36", BERRY, True, "r", BERRY_SOFT),
        ],
    ]
    s4.table(
        4.18, 1.24,
        col_widths=[2.75, 0.65, 1.15, 1.25, 1.30, 1.50],
        row_heights=[0.38, 0.37, 0.39, 0.39, 0.39, 0.44],
        rows=t4_rows,
        font_pt=10.8,
    )

    # Bottom hero Figure 2 (learning_curves.png, ratio 2.749 -> fits cleanly left of PiP corner)
    s4.picture_fit(FIG_DIR / "learning_curves.png", 0.55, 3.78, 9.75, 3.22, align_x="left", align_y="center", border=LINE)
    slides.append(s4)

    # ------------------------------------------------------------------
    # SLIDE 5: Why Augmentation Beat Class Weighting (1:48–2:06 · Speaker A)
    # ------------------------------------------------------------------
    s5 = SlideBuilder(
        bg_color=WHITE,
        notes=(
            "[1:48–2:06 · Speaker A: Chenrui Zhu — Part 2]\n"
            "Why did augmentation beat class weighting? Stage 4 quickly memorises training data, washing out class weights "
            "(-1 point on the 11 rarest classes), whereas augmentation regularises overfitting and gains +8.7 points on those "
            "exact rare classes—with identical rankings after near-duplicate checks. Over to Yize."
        ),
    )
    s5.header("Mechanistic Insight & Robustness", "Why Augmentation Beat Class Weighting (+8.7 pp on Rare Classes)", "Speaker A", 5)

    # Top 3 concise insight banners
    banners = [
        (AMBER, AMBER_SOFT, AMBER_BORDER, "Weight Washout (-1.01 pp Rare)", "At 99.7% train accuracy, loss weights stop shaping boundaries (Byrd & Lipton, 2019)."),
        (BERRY, BERRY_SOFT, BERRY_BORDER, "Rare-Class Lift (+8.69 pp Rare)", "RGB flips & jitter target scarcity overfitting; Spearman ρ drops 0.538 to 0.423."),
        (NAVY, NAVY_SOFT, NAVY_BORDER, "Robust to Residual Overlap", "Removing 50 near-duplicates or 77 shared URLs keeps every model ranking intact."),
    ]
    bw = 3.92
    bgap = 0.235
    for idx, (acc, bg, bd, htxt, btxt) in enumerate(banners):
        bx = 0.55 + idx * (bw + bgap)
        s5.rect(bx, 1.24, 0.08, 0.84, fill=acc)
        s5.textbox(
            bx + 0.08, 1.24, bw - 0.08, 0.84,
            [
                _para_xml([(htxt, 11.2, acc, True)], space_after=2),
                _para_xml([(btxt, 9.4, INK, False)], line_pct=112000),
            ],
            fill=bg, border=bd, border_pt=0.75, pad_lr=0.10, pad_tb=0.06, valign="ctr",
        )

    # Center Hero Visual: Figure 3 (support_and_hosts.png, ratio 2.538)
    s5.picture_fit(FIG_DIR / "support_and_hosts.png", 0.55, 2.24, 10.35, 3.98, align_x="left", align_y="center", border=LINE)

    # Bottom-left sensitivity strip (leaving bottom-right open for PiP)
    s5.textbox(
        0.55, 6.38, 10.35, 0.58,
        [
            _para_xml([
                ("Post-Hoc Sensitivity (Selected Model):  ", 10.2, NAVY, True),
                ("Official test (n=853): ", 10.2, MUTED, False), ("69.04%   |   ", 10.2, BERRY, True),
                ("Excl. near-duplicates (n=803): ", 10.2, MUTED, False), ("67.90%   |   ", 10.2, INK, True),
                ("Excl. shared train URL (n=776): ", 10.2, MUTED, False), ("68.17%", 10.2, INK, True),
            ]),
        ],
        fill=SURFACE, border=LINE, border_pt=0.8, rounded=True, radius=6000,
        pad_lr=0.16, pad_tb=0.06, valign="ctr",
    )
    slides.append(s5)

    # ------------------------------------------------------------------
    # SLIDE 6: Error Analysis, Limitations & Next Steps (2:06–2:34 · Speaker B)
    # ------------------------------------------------------------------
    s6 = SlideBuilder(
        bg_color=WHITE,
        notes=(
            "[2:06–2:34 · Speaker B: Yize Zheng]\n"
            "Looking at errors, the model gets the plant host right 88.3% of the time, so most mistakes are fine-grained "
            "diseases on the same crop.\n"
            "Two key limitations remain: 26.5% of errors still score 0.80 or higher in confidence, so closed-set predictions "
            "need calibration and open-set rejection; and our single-seed, 8-epoch budget left augmentation still climbing, "
            "calling for multi-seed longer runs.\n"
            "Everything regenerates from our notebook—thanks for watching!"
        ),
    )
    s6.header("Error Analysis, Limitations & Next Steps", "88.3% Host Accuracy, Overconfident Errors, and Clear Next Steps", "Speaker B", 6)

    # Left hero visual: Figure 5 (prediction_gallery.png, ratio 1.776 -> 7.65 x 4.31)
    s6.picture_fit(FIG_DIR / "prediction_gallery.png", 0.55, 1.24, 7.65, 4.35, align_x="left", align_y="top", border=LINE)

    # Bottom-left error hierarchy & reproducibility bar
    s6.textbox(
        0.55, 5.74, 7.65, 1.18,
        [
            _para_xml([("Error Structure (226 errors / 853 test images)", 11.0, NAVY, True)], space_after=3),
            _para_xml([
                ("• 88.3% host accuracy (753/853): ", 10.0, INK, True),
                ("55.8% of errors are within-host (Wheat 81.8%, Tomato 60.4%).", 10.0, MUTED, False),
            ], space_after=2),
            _para_xml([
                ("• Cross-host errors follow taxonomy: ", 10.0, INK, True),
                ("Poaceae (Corn / Wheat: 15) & Solanaceae (Potato / Tomato: 9).", 10.0, MUTED, False),
            ]),
        ],
        fill=SURFACE, border=LINE, border_pt=0.8, rounded=True, radius=6000,
        pad_lr=0.14, pad_tb=0.08, valign="ctr",
    )

    # Right column: 3 compact limitation / next-step cards (ending cleanly at y=5.38 above PiP webcam zone!)
    lims = [
        (BERRY, BERRY_SOFT, BERRY_BORDER, "1 · Overconfident Closed-Set Errors", "26.5% (60/226) of errors score ≥0.80 softmax.\nNext: temperature scaling + open-set rejection."),
        (AMBER, AMBER_SOFT, AMBER_BORDER, "2 · Single Seed & 8-Epoch Budget", "Augmentation was still climbing at epoch 8.\nNext: multi-seed 15–20 epochs + cosine decay."),
        (NAVY, NAVY_SOFT, NAVY_BORDER, "3 · Downsampling & Lesion Grounding", "224 px blurs small distant spots (30.1% AR).\nNext: 384 px inputs + PlantSeg mask supervision."),
    ]
    for idx, (acc, bg, bd, head, body) in enumerate(lims):
        cy = 1.24 + idx * 1.38
        s6.rect(8.46, cy, 0.09, 1.22, fill=acc)
        s6.textbox(
            8.55, cy, 4.23, 1.22,
            [
                _para_xml([(head, 11.5, acc, True)], space_after=4),
                _para_xml([(body.splitlines()[0], 10.0, INK, False)], space_after=2),
                _para_xml([(body.splitlines()[1], 10.0, MUTED, True)]),
            ],
            fill=bg, border=bd, border_pt=0.8, pad_lr=0.13, pad_tb=0.08, valign="ctr",
        )

    # Compact thank-you / reproducibility badge under right cards, left-shifted slightly to stay clear of corner PiP
    s6.textbox(
        8.46, 5.44, 2.35, 0.44,
        [_para_xml([("Thank you for watching!", 10.5, WHITE, True)], align="ctr")],
        fill=NAVY_DARK, rounded=True, radius=30000, pad_lr=0.08, pad_tb=0.05, valign="ctr",
    )
    slides.append(s6)

    return slides


# ----------------------------------------------------------------------
# Standard OOXML Package Boilerplate
# ----------------------------------------------------------------------

CONTENT_TYPES_HEAD = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
    '<Default Extension="xml" ContentType="application/xml"/>'
    '<Default Extension="png" ContentType="image/png"/>'
    '<Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>'
    '<Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>'
    '<Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>'
    '<Override PartName="/ppt/notesMasters/notesMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.notesMaster+xml"/>'
    '<Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>'
    '<Override PartName="/ppt/presProps.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presProps+xml"/>'
    '<Override PartName="/ppt/viewProps.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.viewProps+xml"/>'
    '<Override PartName="/ppt/tableStyles.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.tableStyles+xml"/>'
    '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>'
    '<Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>'
)

ROOT_RELS = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
    '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>'
    '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>'
    '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>'
    '</Relationships>'
)

CORE_XML = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
    'xmlns:dc="http://purl.org/dc/elements/1.1/" '
    'xmlns:dcterms="http://purl.org/dc/terms/" '
    'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
    '<dc:title>Plant Disease Recognition in the Wild — AIP304 CW2 Presentation</dc:title>'
    '<dc:creator>Chenrui Zhu, Yize Zheng, Qi Chen</dc:creator>'
    '</cp:coreProperties>'
)

THEME_XML = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="AIP304 Editorial">'
    '<a:themeElements>'
    '<a:clrScheme name="AIP304">'
    '<a:dk1><a:srgbClr val="0F172A"/></a:dk1><a:lt1><a:srgbClr val="FFFFFF"/></a:lt1>'
    '<a:dk2><a:srgbClr val="1E4E79"/></a:dk2><a:lt2><a:srgbClr val="F8FAFC"/></a:lt2>'
    '<a:accent1><a:srgbClr val="1E4E79"/></a:accent1><a:accent2><a:srgbClr val="9D174D"/></a:accent2>'
    '<a:accent3><a:srgbClr val="0D9488"/></a:accent3><a:accent4><a:srgbClr val="D97706"/></a:accent4>'
    '<a:accent5><a:srgbClr val="64748B"/></a:accent5><a:accent6><a:srgbClr val="3B82F6"/></a:accent6>'
    '<a:hlink><a:srgbClr val="1E4E79"/></a:hlink><a:folHlink><a:srgbClr val="9D174D"/></a:folHlink>'
    '</a:clrScheme>'
    '<a:fontScheme name="Editorial">'
    '<a:majorFont><a:latin typeface="Helvetica Neue"/><a:ea typeface="PingFang SC"/><a:cs typeface="Arial"/></a:majorFont>'
    '<a:minorFont><a:latin typeface="Helvetica Neue"/><a:ea typeface="PingFang SC"/><a:cs typeface="Arial"/></a:minorFont>'
    '</a:fontScheme>'
    '<a:fmtScheme name="Clean">'
    '<a:fillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:fillStyleLst>'
    '<a:lnStyleLst><a:ln w="9525"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln><a:ln w="12700"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln><a:ln w="19050"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln></a:lnStyleLst>'
    '<a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst>'
    '<a:bgFillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:bgFillStyleLst>'
    '</a:fmtScheme>'
    '</a:themeElements><a:objectDefaults/><a:extraClrSchemeLst/>'
    '</a:theme>'
)

SLIDE_MASTER_XML = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<p:sldMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
    'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
    'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
    '<p:cSld><p:bg><p:bgRef idx="1001"><a:schemeClr val="bg1"/></p:bgRef></p:bg>'
    '<p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
    '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
    '</p:spTree></p:cSld>'
    '<p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" '
    'accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>'
    '<p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst>'
    '<p:txStyles><p:titleStyle/><p:bodyStyle/><p:otherStyle/></p:txStyles>'
    '</p:sldMaster>'
)

SLIDE_MASTER_RELS = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
    '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>'
    '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="../theme/theme1.xml"/>'
    '</Relationships>'
)

SLIDE_LAYOUT_XML = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<p:sldLayout xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
    'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
    'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" type="blank" preserve="1">'
    '<p:cSld name="Blank"><p:spTree>'
    '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
    '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
    '</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>'
    '</p:sldLayout>'
)

SLIDE_LAYOUT_RELS = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
    '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="../slideMasters/slideMaster1.xml"/>'
    '</Relationships>'
)

NOTES_MASTER_XML = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<p:notesMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
    'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
    'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
    '<p:cSld><p:spTree>'
    '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
    '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
    '</p:spTree></p:cSld>'
    '<p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" '
    'accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>'
    '<p:notesStyle/>'
    '</p:notesMaster>'
)

NOTES_MASTER_RELS = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
    '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="../theme/theme1.xml"/>'
    '</Relationships>'
)

PRES_PROPS_XML = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<p:presentationPr xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"/>'
)

VIEW_PROPS_XML = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<p:viewPr xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"/>'
)

TABLE_STYLES_XML = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<a:tblStyleLst xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" def="{5C22544A-7EE6-4342-B048-85BDC9FD1C3A}"/>'
)


def write_pptx(slides: list[SlideBuilder], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    n = len(slides)

    ct_overrides = [
        f'<Override PartName="/ppt/slides/slide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
        f'<Override PartName="/ppt/notesSlides/notesSlide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.notesSlide+xml"/>'
        for i in range(1, n + 1)
    ]
    content_types = CONTENT_TYPES_HEAD + "".join(ct_overrides) + "</Types>"

    app_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties">'
        f'<Application>Microsoft Office PowerPoint</Application><Slides>{n}</Slides>'
        '</Properties>'
    )

    pres_rels = [
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>',
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesMaster" Target="notesMasters/notesMaster1.xml"/>',
        '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/presProps" Target="presProps.xml"/>',
        '<Relationship Id="rId4" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/viewProps" Target="viewProps.xml"/>',
        '<Relationship Id="rId5" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/tableStyles" Target="tableStyles.xml"/>',
    ]
    sld_ids = []
    for i in range(1, n + 1):
        rid = f"rId{5 + i}"
        pres_rels.append(
            f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide{i}.xml"/>'
        )
        sld_ids.append(f'<p:sldId id="{255 + i}" r:id="{rid}"/>')

    pres_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        + "".join(pres_rels)
        + "</Relationships>"
    )
    presentation_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" saveSubsetFonts="1">'
        '<p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>'
        '<p:notesMasterIdLst><p:notesMasterId r:id="rId2"/></p:notesMasterIdLst>'
        f'<p:sldIdLst>{"".join(sld_ids)}</p:sldIdLst>'
        f'<p:sldSz cx="{SLIDE_W}" cy="{SLIDE_H}"/>'
        '<p:notesSz cx="6858000" cy="9144000"/>'
        '</p:presentation>'
    )

    media_map: dict[Path, str] = {}

    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", ROOT_RELS)
        zf.writestr("docProps/core.xml", CORE_XML)
        zf.writestr("docProps/app.xml", app_xml)
        zf.writestr("ppt/presentation.xml", presentation_xml)
        zf.writestr("ppt/_rels/presentation.xml.rels", pres_rels_xml)
        zf.writestr("ppt/theme/theme1.xml", THEME_XML)
        zf.writestr("ppt/slideMasters/slideMaster1.xml", SLIDE_MASTER_XML)
        zf.writestr("ppt/slideMasters/_rels/slideMaster1.xml.rels", SLIDE_MASTER_RELS)
        zf.writestr("ppt/slideLayouts/slideLayout1.xml", SLIDE_LAYOUT_XML)
        zf.writestr("ppt/slideLayouts/_rels/slideLayout1.xml.rels", SLIDE_LAYOUT_RELS)
        zf.writestr("ppt/notesMasters/notesMaster1.xml", NOTES_MASTER_XML)
        zf.writestr("ppt/notesMasters/_rels/notesMaster1.xml.rels", NOTES_MASTER_RELS)
        zf.writestr("ppt/presProps.xml", PRES_PROPS_XML)
        zf.writestr("ppt/viewProps.xml", VIEW_PROPS_XML)
        zf.writestr("ppt/tableStyles.xml", TABLE_STYLES_XML)

        for i, slide in enumerate(slides, 1):
            rels = [
                '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>',
                f'<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesSlide" Target="../notesSlides/notesSlide{i}.xml"/>',
            ]
            for rid, img_path in slide.images:
                if img_path not in media_map:
                    media_name = f"image{len(media_map) + 1}.png"
                    media_map[img_path] = media_name
                    zf.write(img_path, f"ppt/media/{media_name}")
                rels.append(
                    f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="../media/{media_map[img_path]}"/>'
                )
            slide_rels = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                + "".join(rels)
                + "</Relationships>"
            )
            notes_rels = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesMaster" Target="../notesMasters/notesMaster1.xml"/>'
                f'<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="../slides/slide{i}.xml"/>'
                '</Relationships>'
            )
            zf.writestr(f"ppt/slides/slide{i}.xml", slide.to_xml())
            zf.writestr(f"ppt/slides/_rels/slide{i}.xml.rels", slide_rels)
            zf.writestr(f"ppt/notesSlides/notesSlide{i}.xml", slide.notes_xml())
            zf.writestr(f"ppt/notesSlides/_rels/notesSlide{i}.xml.rels", notes_rels)

        assert zf.testzip() is None


def main() -> None:
    slides = build_slides()
    write_pptx(slides, OUT_PPTX)
    print(f"Wrote {OUT_PPTX} ({len(slides)} slides, {OUT_PPTX.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
