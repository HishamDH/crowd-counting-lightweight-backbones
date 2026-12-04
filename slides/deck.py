"""Small helper for a clean 16:9 slide deck with python-pptx."""
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

NAVY = RGBColor(0x1F, 0x3A, 0x5F)
ACCENT = RGBColor(0xC8, 0x6B, 0x1E)
INK = RGBColor(0x22, 0x22, 0x22)
MUTED = RGBColor(0x66, 0x66, 0x66)
LIGHT = RGBColor(0xF3, 0xF5, 0xF8)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = 'Calibri'
W, H = 13.333, 7.5


class Deck:
    def __init__(self, footer):
        self.prs = Presentation()
        self.prs.slide_width = Inches(W)
        self.prs.slide_height = Inches(H)
        self.footer = footer
        self.n = 0

    def _text(self, slide, x, y, w, h, text, size=18, bold=False, color=INK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, italic=False):
        tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = anchor
        tf.margin_left = tf.margin_right = Inches(0.05)
        tf.margin_top = tf.margin_bottom = Inches(0.03)
        for i, line in enumerate(text.split('\n')):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            r = p.add_run()
            r.text = line
            r.font.size = Pt(size)
            r.font.bold = bold
            r.font.italic = italic
            r.font.color.rgb = color
            r.font.name = FONT
        return tb

    def _rect(self, slide, x, y, w, h, fill, line=None):
        s = slide.shapes.add_shape(1, Inches(x), Inches(y), Inches(w), Inches(h))
        s.fill.solid()
        s.fill.fore_color.rgb = fill
        if line is None:
            s.line.fill.background()
        else:
            s.line.color.rgb = line
            s.line.width = Pt(0.75)
        s.shadow.inherit = False
        return s

    def new(self, title, notes=''):
        self.n += 1
        s = self.prs.slides.add_slide(self.prs.slide_layouts[6])
        self._rect(s, 0, 0, W, 1.05, NAVY)
        self._rect(s, 0, 1.05, W, 0.06, ACCENT)
        self._text(s, 0.5, 0.12, W - 1.0, 0.85, title, size=30, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
        self._text(s, 0.5, H - 0.42, W - 2.0, 0.3, self.footer, size=11, color=MUTED)
        self._text(s, W - 1.3, H - 0.42, 0.8, 0.3, str(self.n), size=11, color=MUTED, align=PP_ALIGN.RIGHT)
        if notes:
            s.notes_slide.notes_text_frame.text = notes
        return s

    def title_slide(self, title, subtitle, authors, affil, notes='', size=38):
        self.n += 1
        s = self.prs.slides.add_slide(self.prs.slide_layouts[6])
        self._rect(s, 0, 0, W, H, NAVY)
        self._rect(s, 0.8, 3.72, 3.2, 0.07, ACCENT)
        self._text(s, 0.8, 0.9, W - 1.6, 2.7, title, size=size, bold=True, color=WHITE, anchor=MSO_ANCHOR.BOTTOM)
        self._text(s, 0.8, 3.95, W - 1.6, 0.6, subtitle, size=20, color=RGBColor(0xDD, 0xE5, 0xF0))
        self._text(s, 0.8, 4.9, W - 1.6, 0.9, authors, size=18, color=WHITE)
        self._text(s, 0.8, 5.9, W - 1.6, 0.9, affil, size=14, color=RGBColor(0xC5, 0xD0, 0xE0))
        if notes:
            s.notes_slide.notes_text_frame.text = notes
        return s

    def bullets(self, slide, items, x=0.6, y=1.45, w=None, h=5.3, size=20, gap=10):
        """items: strings; a leading '- ' makes a second-level bullet; '**text**' prefix renders that line bold."""
        w = w or (W - 1.2)
        tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        first = True
        for it in items:
            sub = it.startswith('- ')
            text = it[2:] if sub else it
            import re
            parts = [s for s in re.split(r'(\*\*.+?\*\*)', text) if s]
            p = tf.paragraphs[0] if first else tf.add_paragraph()
            first = False
            p.space_after = Pt(gap if not sub else gap * 0.5)
            r0 = p.add_run()
            r0.text = ('      –  ' if sub else '•  ')
            r0.font.size = Pt(size - 3 if sub else size)
            r0.font.color.rgb = ACCENT
            r0.font.name = FONT
            r0.font.bold = True
            for part in parts:
                bold = part.startswith('**') and part.endswith('**') and len(part) > 4
                r = p.add_run()
                r.text = part[2:-2] if bold else part
                r.font.size = Pt(size - 3 if sub else size)
                r.font.color.rgb = MUTED if sub else INK
                r.font.bold = bold
                r.font.name = FONT
        return tb

    def picture(self, slide, path, x, y, w=None, h=None):
        kw = {}
        if w:
            kw['width'] = Inches(w)
        if h:
            kw['height'] = Inches(h)
        return slide.shapes.add_picture(path, Inches(x), Inches(y), **kw)

    def picture_fit(self, slide, path, x, y, w, h):
        """Place a picture inside the box (x, y, w, h), keeping its aspect ratio and centring it."""
        from PIL import Image
        with Image.open(path) as im:
            ar = im.size[0] / im.size[1]
        if w / h > ar:
            ph, pw = h, h * ar
        else:
            pw, ph = w, w / ar
        return slide.shapes.add_picture(path, Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), width=Inches(pw), height=Inches(ph))

    def table(self, slide, header, rows, x, y, w, col_w=None, size=14, row_h=0.4, bold_rows=(), left_cols=(0,)):
        n_r, n_c = len(rows) + 1, len(header)
        gt = slide.shapes.add_table(n_r, n_c, Inches(x), Inches(y), Inches(w), Inches(row_h * n_r)).table
        tot = float(sum(col_w)) if col_w else n_c
        for c in range(n_c):
            gt.columns[c].width = Emu(int(Inches(w) * ((col_w[c] if col_w else 1) / tot)))
        for r in range(n_r):
            gt.rows[r].height = Inches(row_h)
            for c in range(n_c):
                cell = gt.cell(r, c)
                cell.text = ''
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                cell.margin_left = cell.margin_right = Inches(0.06)
                cell.margin_top = cell.margin_bottom = Inches(0.02)
                p = cell.text_frame.paragraphs[0]
                p.alignment = PP_ALIGN.LEFT if c in left_cols else PP_ALIGN.CENTER
                run = p.add_run()
                run.text = str(header[c] if r == 0 else rows[r - 1][c])
                run.font.size = Pt(size)
                run.font.name = FONT
                run.font.bold = (r == 0) or ((r - 1) in bold_rows)
                run.font.color.rgb = WHITE if r == 0 else INK
                cell.fill.solid()
                cell.fill.fore_color.rgb = NAVY if r == 0 else (LIGHT if r % 2 == 0 else WHITE)
        return gt

    def note(self, slide, text, x=0.6, y=6.45, w=None, size=14, color=MUTED, italic=True):
        return self._text(slide, x, y, w or (W - 1.2), 0.5, text, size=size, color=color, italic=italic)

    def callout(self, slide, text, x, y, w, h, size=18):
        self._rect(slide, x, y, w, h, LIGHT, line=RGBColor(0xC9, 0xD3, 0xE0))
        self._rect(slide, x, y, 0.08, h, ACCENT)
        return self._text(slide, x + 0.2, y + 0.05, w - 0.3, h - 0.1, text, size=size, color=INK, anchor=MSO_ANCHOR.MIDDLE)

    def save(self, path):
        self.prs.save(path)
