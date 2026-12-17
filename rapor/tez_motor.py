"""Tez formatında PDF üretim motoru (fpdf2).

Biçim (bölüm rapor şablonu): A4, Arial 12 pt, 1,15 satır aralığı, iki yana yaslı; kenar boşlukları
sol 3 cm, üst, sağ ve alt 2,5 cm; ön sayfalar Roma, ana metin Arap rakamlı.
İçindekiler / şekiller / çizelgeler dizinleri çok geçişli derlemeyle otomatik doldurulur.
"""
from __future__ import annotations

from pathlib import Path

from fpdf import FPDF

LH = 5.0                     # 12 pt × ~1,15 satır aralığı (mm)
FONT_SETS = [                # (normal, kalın, italik, kalın italik) — ilk bulunan kullanılır
    ("/System/Library/Fonts/Supplemental/", "Arial.ttf", "Arial Bold.ttf", "Arial Italic.ttf", "Arial Bold Italic.ttf"),
    ("/Applications/Microsoft Word.app/Contents/Resources/DFonts/", "arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"),
    ("C:/Windows/Fonts/", "arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"),
    ("/usr/share/fonts/truetype/liberation/", "LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf",
     "LiberationSans-Italic.ttf", "LiberationSans-BoldItalic.ttf"),
    ("/usr/share/fonts/truetype/dejavu/", "DejaVuSans.ttf", "DejaVuSans-Bold.ttf",
     "DejaVuSans-Oblique.ttf", "DejaVuSans-BoldOblique.ttf"),
]


class Tez(FPDF):
    def __init__(self, known=None):
        super().__init__(format="A4")
        base = next((f for f in FONT_SETS if Path(f[0], f[1]).exists()), None)
        if base is None:
            raise SystemExit("Arial (ya da Liberation/DejaVu Sans) fontu bulunamadı.")
        for style, name in zip(("", "B", "I", "BI"), base[1:]):
            self.add_font("T", style, base[0] + name)
        self.set_margins(30, 25, 25)
        self.set_auto_page_break(True, 25)
        self.known = known or {"toc": [], "fig": [], "tab": []}   # önceki geçişten gelen dizinler
        self.toc, self.figs, self.tabs = [], [], []
        self.chapter, self.n_fig, self.n_tab, self.n_eq = 0, 0, 0, 0
        self.numbered = False
        self.set_font("T", "", 12)

    # ------------------------------------------------------------ sayfa düzeni
    def footer(self):
        if not self.numbered:
            return
        self.set_y(-15)
        self.set_font("T", "", 11)
        self.cell(0, 6, self.get_page_label(), align="C")

    def start_front(self):
        self.add_page()
        self.set_page_label(label_style="r", label_start=1)
        self.numbered = True

    def start_body(self):
        self._body_pending = True

    # ------------------------------------------------------------ başlıklar
    def front_title(self, title: str, in_toc: bool = True):
        if self.page_no() == 0 or self.get_y() > self.t_margin + 1:
            self.add_page()
        if in_toc:
            self.toc.append((0, title, self.get_page_label()))
        self.set_font("T", "B", 14)
        self.cell(0, LH * 1.3, title, align="L", new_x="LMARGIN", new_y="NEXT")
        self.ln(LH)
        self.set_font("T", "", 12)

    def h1(self, title: str, numbered: bool = True):
        self.add_page()
        if getattr(self, "_body_pending", False):
            self.set_page_label(label_style="D", label_start=1)
            self._body_pending = False
        if numbered:
            self.chapter += 1
            self.sec, self.sub, self.n_fig, self.n_tab, self.n_eq = 0, 0, 0, 0, 0
            title = f"{self.chapter}. {title}"
        self.toc.append((0, title, self.get_page_label()))
        self.set_font("T", "B", 14)
        self.multi_cell(0, LH * 1.3, title, align="L", new_x="LMARGIN", new_y="NEXT")
        self.ln(LH * 0.8)
        self.set_font("T", "", 12)

    def h2(self, title: str):
        self.sec += 1
        self.sub = 0
        self._heading(1, f"{self.chapter}.{self.sec}. {title}")

    def h3(self, title: str):
        self.sub += 1
        self._heading(2, f"{self.chapter}.{self.sec}.{self.sub}. {title}")

    def _heading(self, level: int, title: str):
        if self.get_y() > self.h - self.b_margin - 4 * LH:
            self.add_page()
        self.ln(LH * 0.9)
        self.toc.append((level, title, self.get_page_label()))
        self.set_font("T", "B", 12)
        self.multi_cell(0, LH, title, align="L", new_x="LMARGIN", new_y="NEXT")
        self.ln(LH / 2)
        self.set_font("T", "", 12)

    # ------------------------------------------------------------ gövde metni
    def p(self, text: str, align: str = "J", size: float = 12, after: float = LH * 0.7):
        self.set_font("T", "", size)
        self.multi_cell(0, LH * size / 12, " ".join(text.split()), align=align, markdown=True,
                        new_x="LMARGIN", new_y="NEXT")
        self.ln(after)
        self.set_font("T", "", 12)

    def bullets(self, items: list[str], numbered: bool = False):
        for k, it in enumerate(items, 1):
            x = self.l_margin
            self.set_x(x + 4)
            self.cell(7, LH, f"{k}." if numbered else "•")
            self.multi_cell(0, LH, " ".join(it.split()), align="J", markdown=True, new_x="LMARGIN", new_y="NEXT")
        self.ln(LH / 2)

    def eq(self, text: str):
        self.n_eq += 1
        self.set_font("T", "I", 12)
        w = self.epw
        self.cell(w - 18, LH * 1.2, text, align="C")
        self.set_font("T", "", 12)
        self.cell(18, LH * 1.2, f"({self.chapter}.{self.n_eq})", align="R", new_x="LMARGIN", new_y="NEXT")
        self.ln(LH / 3)

    # ------------------------------------------------------------ şekil ve çizelge
    def fig(self, path, caption: str, w: float | None = None):
        from PIL import Image
        self.n_fig += 1
        label = f"Şekil {self.chapter}.{self.n_fig}"
        w = w or self.epw
        with Image.open(path) as im:
            h = w * im.height / im.width
        max_h = self.h - self.t_margin - self.b_margin - 3 * LH
        if h > max_h:
            w, h = w * max_h / h, max_h
        room = self.h - self.b_margin - self.get_y() - 3 * LH
        if h > room >= 0.62 * h:                 # az küçülterek aynı sayfaya sığdır, boş sayfa bırakma
            w, h = w * room / h, room
        elif h > room:
            self.add_page()
        self.figs.append((f"{label} {caption}", self.get_page_label()))
        self.image(str(path), x=self.l_margin + (self.epw - w) / 2, w=w)
        self.ln(2)
        self.set_font("T", "", 10)
        self.multi_cell(0, 4.6, f"**{label}** {caption}", align="C", markdown=True, new_x="LMARGIN", new_y="NEXT")
        self.ln(LH / 2)
        self.set_font("T", "", 12)

    def tablo(self, caption: str, headers: list[str], rows: list[list], widths: list[float],
              aligns: list[str] | None = None, size: float = 8.5, note: str | None = None,
              label: str | None = None):
        listed = label is None
        if listed:
            self.n_tab += 1
            label = f"Çizelge {self.chapter}.{self.n_tab}"
        need = (len(rows) + 3) * size * 0.5 + 3 * LH
        if self.get_y() + min(need, 70) > self.h - self.b_margin:
            self.add_page()
        if listed:
            self.tabs.append((f"{label} {caption}", self.get_page_label()))
        if label or caption:
            self.set_font("T", "", 10)
            self.multi_cell(0, 4.6, f"**{label}** {caption}" if label else caption, align="L", markdown=True,
                            new_x="LMARGIN", new_y="NEXT")
            self.ln(1)
        self.set_font("T", "", size)
        scale = self.epw / sum(widths)
        al = [{"L": "LEFT", "R": "RIGHT", "C": "CENTER"}[a] for a in (aligns or ["L"] * len(headers))]
        self.set_draw_color(90, 90, 90)
        with super().table(col_widths=tuple(w * scale for w in widths), text_align=tuple(al),
                           line_height=size * 0.47, borders_layout="MINIMAL", padding=0.9,
                           first_row_as_headings=True) as t:
            for r in [headers] + rows:
                row = t.row()
                for c in r:
                    row.cell(str(c))
        if note:
            self.ln(1)
            self.set_font("T", "I", 8.5)
            self.multi_cell(0, 4.2, note, align="L", new_x="LMARGIN", new_y="NEXT")
        self.ln(LH * 0.75)
        self.set_font("T", "", 12)

    # ------------------------------------------------------------ dizinler
    def index(self, title: str, entries: list, leveled: bool = False, in_toc: bool = True):
        self.front_title(title, in_toc=in_toc)
        self.set_font("T", "", 11)
        self.cell(0, LH, "Sayfa", align="R", new_x="LMARGIN", new_y="NEXT")
        for e in entries:
            level, text, page = e if leveled else (0, *e)
            indent = 6 * level
            self.set_font("T", "B" if (leveled and level == 0) else "", 11)
            avail = self.epw - indent - 12
            while self.get_string_width(text) > avail - 4:        # tek satıra sığdır
                text = text[:-2].rstrip() + "…"
            dots = "." * max(3, int((avail - self.get_string_width(text) - 2) / self.get_string_width(".")))
            self.set_x(self.l_margin + indent)
            self.cell(avail, LH * 1.15, f"{text} {dots}")
            self.cell(12, LH * 1.15, page, align="R", new_x="LMARGIN", new_y="NEXT")
        self.set_font("T", "", 12)


def derle(build, out: Path, passes: int = 3) -> Tez:
    """`build(pdf)` fonksiyonunu dizinler yakınsayana kadar yeniden çalıştırır."""
    known = None
    for _ in range(passes):
        pdf = Tez(known)
        build(pdf)
        new = {"toc": pdf.toc, "fig": pdf.figs, "tab": pdf.tabs}
        if new == known:
            break
        known = new
    pdf.output(str(out))
    return pdf
