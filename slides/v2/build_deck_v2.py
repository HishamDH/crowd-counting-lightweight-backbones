# -*- coding: utf-8 -*-
"""Build the animated presentation (version 2), in English and in Arabic, from the result files.

Usage: python build_deck_v2.py
Writes, next to the working files:
  Crowd_Density_Presentation_EN.pptx   English slides (the deck to present)
  Crowd_Density_Presentation_AR.pptx   the same slides in Arabic, mirrored right-to-left
  v2/assets/anim_plan_XX.json          the build steps, applied by animate_v2.py through PowerPoint
  SPEECH_EN_AR.md                      what to say on each slide, in simple English with the Arabic under it
Every number is read from results/summary.json through the helpers of the paper builder, so the slides and the
paper cannot disagree. Each text is written once as T('English', 'Arabic'), so the two decks cannot drift apart.
The speech is written for a slow speaker: short sentences, common words, about 90 words a minute.
"""
import contextlib
import json
import math
import pathlib
import re
import sys

import numpy as np
from lxml import etree
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]                     # 3_WORKING_FILES_DO_NOT_SUBMIT
sys.path.insert(0, str(ROOT / 'paper'))
import build_paper as H                    # noqa: E402  (names, helpers, the list of backbones)
import sections_results as XR             # noqa: E402  (key_facts and remedy_facts: the numbers of the abstract)

# ---------------------------------------------------------------- identity of this deck
INK = RGBColor(0x17, 0x12, 0x2B)           # deep violet ink
VIOLET = RGBColor(0x3B, 0x2A, 0x6E)
LAV = RGBColor(0xB9, 0xAE, 0xDB)           # lavender: bars of the other backbones
LAV_SOFT = RGBColor(0xEE, 0xEA, 0xF8)
CORAL = RGBColor(0xFF, 0x6B, 0x5B)         # main accent (CNN, warnings, the best bar)
CORAL_SOFT = RGBColor(0xFF, 0xE6, 0xE2)
CORAL_DARK = RGBColor(0xD9, 0x45, 0x36)
MINT = RGBColor(0x1F, 0xB5, 0xA6)          # second accent (hybrids, repaired, good)
MINT_SOFT = RGBColor(0xDC, 0xF5, 0xF2)
MINT_DARK = RGBColor(0x12, 0x84, 0x79)
GOLD = RGBColor(0xFF, 0xC4, 0x4D)
GOLD_SOFT = RGBColor(0xFF, 0xF2, 0xD6)
PAPER = RGBColor(0xF8, 0xF6, 0xFC)
GREY = RGBColor(0xE6, 0xE2, 0xEF)
TEXT = RGBColor(0x26, 0x21, 0x3A)
MUTED = RGBColor(0x6E, 0x68, 0x85)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
ICE = RGBColor(0xD9, 0xD2, 0xF2)
FONT = 'Segoe UI'                          # renders Latin and Arabic well in PowerPoint
FONT_HEAD = 'Segoe UI Semibold'
W, Hh = 13.333, 7.5
MX = 0.7
CW = W - 2 * MX
CLICK_EN, CLICK_AR = '[CLICK]', '[نقرة]'
WPM = 90                                   # planned speaking rate of a slow speaker
MDI = pathlib.Path('<other folder>/mobile/node_modules/@expo/vector-icons/build/vendor/react-native-vector-icons')
LANG = 'en'
_GLYPHS, _FONTS = {}, {}


def T(en, ar):
    return ar if LANG == 'ar' else en


def I(v):
    return Inches(v)


def has_ar(s):
    return any('\u0600' <= c <= '\u06ff' for c in s)


LTR = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9.,/%+=\-'() :|×→]*[A-Za-z0-9%])?")


def bidi_segments(txt):
    out, pos = [], 0
    for m in LTR.finditer(txt):
        if m.start() > pos:
            out.append((txt[pos:m.start()], False))
        out.append((m.group(0), True))
        pos = m.end()
    if pos < len(txt):
        out.append((txt[pos:], False))
    return out


def text_width(txt, size, bold=True):
    name = 'segoeuib.ttf' if bold else 'segoeui.ttf'
    if name not in _FONTS:
        _FONTS[name] = ImageFont.truetype('C:/Windows/Fonts/' + name, 100)
    w = _FONTS[name].getlength(txt) / 100 / 72 * size
    return w * (0.85 if has_ar(txt) else 1.0)       # PIL has no Arabic shaping here, so it measures too wide


def fit_size(txt, width, largest, smallest):
    for size in range(largest, smallest - 1, -1):
        if text_width(txt, size) <= width:
            return size
    return smallest


def icon_file(assets, name, rgb, px=320):
    out = assets / 'icons' / ('%s_%02x%02x%02x.png' % (name, rgb[0], rgb[1], rgb[2]))
    if out.exists():
        return out
    if not _GLYPHS:
        _GLYPHS.update(json.loads((MDI / 'glyphmaps' / 'MaterialCommunityIcons.json').read_text(encoding='utf-8')))
    font = ImageFont.truetype(str(MDI / 'Fonts' / 'MaterialCommunityIcons.ttf'), int(px * 0.9))
    glyph = chr(_GLYPHS[name])
    img = Image.new('RGBA', (px, px), (0, 0, 0, 0))
    dr = ImageDraw.Draw(img)
    l, t, r, b = dr.textbbox((0, 0), glyph, font=font)
    dr.text(((px - (r - l)) / 2 - l, (px - (b - t)) / 2 - t), glyph, font=font, fill=tuple(rgb) + (255,))
    out.parent.mkdir(exist_ok=True)
    img.save(out)
    return out


# ---------------------------------------------------------------- backgrounds: a crowd seen as a density map
def crowd_backgrounds(assets):
    """Dark slides: violet gradient with glowing density blobs and a scatter of 'people' dots drawn from them.
    Light slides: near-white paper with a faint dot crowd in the top corner. Synthetic, no real image is used."""
    rng = np.random.default_rng(7)
    h, w = 1080, 1920
    y = np.linspace(0, 1, h)[:, None]
    x = np.linspace(0, 1, w)[None, :]
    base = np.array([18, 14, 38.0]) * (1 - (0.6 * x + 0.4 * y))[..., None] + np.array([46, 31, 92.0]) * (0.6 * x + 0.4 * y)[..., None]
    blobs = [(0.80, 0.30, 0.10, 1.0), (0.68, 0.62, 0.08, 0.8), (0.92, 0.70, 0.07, 0.7), (0.58, 0.20, 0.06, 0.55)]
    dens = np.zeros((h, w))
    for bx, by, r, a in blobs:
        dens += a * np.exp(-(((x - bx) / r) ** 2 + ((y - by) / (r * 1.6)) ** 2))
    glow = np.clip(dens, 0, 1.2)[..., None]
    base += glow * np.array([255, 107, 91.0]) * 0.38 + (glow ** 3) * np.array([255, 196, 77.0]) * 0.25
    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8)).convert('RGBA')
    layer = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    dr = ImageDraw.Draw(layer)
    for bx, by, r, a in blobs:
        for _ in range(int(900 * a)):
            px_, py_ = rng.normal(bx * w, r * w * 0.9), rng.normal(by * h, r * h * 1.3)
            if 0 <= px_ < w and 0 <= py_ < h:
                rr = rng.uniform(2.0, 4.2)
                dr.ellipse([px_ - rr, py_ - rr, px_ + rr, py_ + rr], fill=(255, 255, 255, int(rng.uniform(60, 150))))
    for _ in range(500):                                    # a sparse crowd everywhere
        px_, py_ = rng.uniform(0.35, 1) * w, rng.uniform(0, 1) * h
        rr = rng.uniform(1.5, 3)
        dr.ellipse([px_ - rr, py_ - rr, px_ + rr, py_ + rr], fill=(255, 255, 255, int(rng.uniform(25, 70))))
    img = Image.alpha_composite(img, layer.filter(ImageFilter.GaussianBlur(0.6))).convert('RGB')
    img.save(assets / 'bg_dark.jpg', quality=92)
    img.transpose(Image.FLIP_LEFT_RIGHT).save(assets / 'bg_dark_rtl.jpg', quality=92)
    paper = Image.new('RGB', (w, h), (248, 246, 252))
    layer = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    dr = ImageDraw.Draw(layer)
    for _ in range(420):
        px_, py_ = rng.normal(0.97 * w, 0.07 * w), rng.normal(0.02 * h, 0.12 * h)
        if 0 <= px_ < w and 0 <= py_ < h:
            rr = rng.uniform(2, 4.5)
            col = (255, 107, 91) if rng.random() < 0.35 else (59, 42, 110)
            dr.ellipse([px_ - rr, py_ - rr, px_ + rr, py_ + rr], fill=col + (int(rng.uniform(18, 55)),))
    paper = Image.alpha_composite(paper.convert('RGBA'), layer).convert('RGB')
    paper.save(assets / 'bg_light.jpg', quality=92)
    paper.transpose(Image.FLIP_LEFT_RIGHT).save(assets / 'bg_light_rtl.jpg', quality=92)


# ---------------------------------------------------------------- the shortened talk (2026-12-20)
# Order of each slide in the full talk: 10 result on the checkpoint, 12 result on corruptions, 15 the repair, 17 practices,
# 20 and 21 backup slides. The repair is folded into the slide on the silent failures.
DROP = {10, 12, 15, 17, 20, 21}


# ---------------------------------------------------------------- deck primitives
class Deck:
    def __init__(self, assets, rtl):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = I(W), I(Hh)
        self.assets, self.rtl = assets, rtl
        self.n = self.k = 0
        self.plan, self.notes = {}, []
        self.slide_obj = None
        self.calls, self.dropping = 0, False      # order of the slide in the full talk; True while drawing a dropped slide

    def X(self, x, w):
        return W - x - w if self.rtl else x

    def flip(self, align):
        if not self.rtl:
            return align
        return {PP_ALIGN.LEFT: PP_ALIGN.RIGHT, PP_ALIGN.RIGHT: PP_ALIGN.LEFT}.get(align, align)

    def _bg(self, s, dark):
        name = ('bg_dark' if dark else 'bg_light') + ('_rtl' if self.rtl else '') + '.jpg'
        pic = s.shapes.add_picture(str(self.assets / name), 0, 0, I(W), I(Hh))
        s.shapes._spTree.remove(pic._element)
        s.shapes._spTree.insert(2, pic._element)

    def slide(self, title, note, kicker='', dark=False, frame=True):
        """note: dict(en=..., ar=..., key_en=..., key_ar=...); the clicks in the speech must equal the click steps."""
        self.check_clicks()
        self.calls += 1
        self.dropping = self.calls in DROP
        if self.dropping:          # drawn on a scratch presentation that is never saved
            scratch = Presentation()
            scratch.slide_width, scratch.slide_height = I(W), I(Hh)
            self.slide_obj = scratch.slides.add_slide(scratch.slide_layouts[6])
            return self.slide_obj
        s = self.prs.slides.add_slide(self.prs.slide_layouts[6])
        self.n += 1
        self.slide_obj = s
        self._bg(s, dark)
        if frame:
            if kicker:
                kw = text_width(kicker if self.rtl else kicker.upper(), 12) * (1.0 if self.rtl else 1.22) + 0.6
                self.pill(s, MX, 0.42, kw, 0.34, kicker if self.rtl else kicker.upper(), fill=CORAL_SOFT if not dark else VIOLET,
                          color=CORAL_DARK if not dark else GOLD, size=12, spacing=not self.rtl)
            size = fit_size(title, CW - 0.6, 34, 24)
            self.text(s, MX, 0.86, CW - 0.4, 0.8, title, size=size, bold=True, color=WHITE if dark else INK, font=FONT_HEAD,
                      anchor=MSO_ANCHOR.MIDDLE)
            self.rect(s, MX, 1.72, 1.1, 0.07, CORAL)
            self.rect(s, MX + 1.18, 1.72, 0.45, 0.07, MINT)
            self.rect(s, MX + 1.71, 1.72, 0.18, 0.07, GOLD)
            self.text(s, MX, 7.0, 8, 0.3, T('Lightweight backbones for crowd counting', 'الشبكات الأساسية الخفيفة لعدّ الحشود'),
                      size=11, color=ICE if dark else MUTED)
            hx = s.shapes.add_shape(MSO_SHAPE.HEXAGON, I(self.X(W - MX - 0.46, 0.46)), I(6.92), I(0.46), I(0.4))
            self._fill(hx, CORAL)
            self._tf(hx.text_frame, str(self.n), 11, WHITE, True, FONT, PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        note['title'] = title
        self.notes.append(note)
        self._write_notes(s, note)
        return s

    def check_clicks(self):
        if not self.notes:
            return
        note = self.notes[-1]
        steps = sum(st['on'] == 'click' for st in self.plan.get(self.n, []))
        assert note['en'].count(CLICK_EN) == steps == note['ar'].count(CLICK_AR), (
            'slide %d (%s): %d clicks in the plan, %d in the English speech, %d in the Arabic speech'
            % (self.n, note['title'], steps, note['en'].count(CLICK_EN), note['ar'].count(CLICK_AR)))

    def _write_notes(self, s, note):
        clicks = note['en'].count(CLICK_EN)
        secs = round(len(re.sub(r'\[[^\]]+\]', '', note['en']).split()) / WPM * 60)
        note['secs'] = secs
        if self.rtl:
            parts = [note['ar']]
            if clicks:
                parts.insert(0, 'عدد النقرات: %d. اضغط مرة عند كل %s.' % (clicks, CLICK_AR))
            if note.get('key_ar'):
                parts.append('الفكرة الأهم: ' + note['key_ar'])
        else:
            parts = ['SAY (about %d seconds, speak slowly):\n%s' % (secs, note['en'])]
            if clicks:
                parts.insert(0, 'CLICKS ON THIS SLIDE: %d. Press once at each %s.' % (clicks, CLICK_EN))
            if note.get('key_en'):
                parts.append('KEY IDEA: ' + note['key_en'])
            parts.append('الترجمة: ' + note['ar'])
        ntf = s.notes_slide.notes_text_frame
        ntf.text = '\n\n'.join(parts)
        for p in ntf.paragraphs:
            whole = ''.join(r.text for r in p.runs)
            if has_ar(whole):
                p._p.get_or_add_pPr().set('rtl', '1')
                p.alignment = PP_ALIGN.RIGHT
                for r in list(p.runs):
                    p._p.remove(r._r)
                for piece, ltr in bidi_segments(whole):
                    r = p.add_run()
                    r.text = piece
                    r._r.get_or_add_rPr().set('lang', 'en-US' if ltr else 'ar-SA')

    # ---- shapes
    def _fill(self, sh, fill, line=None):
        if fill is None:
            sh.fill.background()
        else:
            sh.fill.solid()
            sh.fill.fore_color.rgb = fill
        if line is None:
            sh.line.fill.background()
        else:
            sh.line.color.rgb = line
            sh.line.width = Pt(1.5)
        sh.shadow.inherit = False

    def _shadow(self, sh, alpha=16000):
        eff = sh._element.spPr.find(qn('a:effectLst'))
        if eff is None:
            eff = etree.SubElement(sh._element.spPr, qn('a:effectLst'))
        sd = etree.SubElement(eff, qn('a:outerShdw'))
        for k, v in (('blurRad', '177800'), ('dist', '63500'), ('dir', '5400000'), ('algn', 't'), ('rotWithShape', '0')):
            sd.set(k, v)
        c = etree.SubElement(sd, qn('a:srgbClr'))
        c.set('val', '17122B')
        etree.SubElement(c, qn('a:alpha')).set('val', str(alpha))

    def rect(self, s, x, y, w, h, fill):
        sh = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, I(self.X(x, w)), I(y), I(w), I(h))
        self._fill(sh, fill)
        return sh

    def card(self, s, x, y, w, h, fill=WHITE, radius=0.12, line=None, shadow=True):
        sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, I(self.X(x, w)), I(y), I(w), I(h))
        sh.adjustments[0] = radius
        self._fill(sh, fill, line)
        if shadow:
            self._shadow(sh)
        return sh

    def pill(self, s, x, y, w, h, label, fill=CORAL, color=WHITE, size=13, spacing=False):
        sh = self.card(s, x, y, w, h, fill=fill, radius=0.5, shadow=False)
        self._tf(sh.text_frame, label, size, color, True, FONT, PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        if spacing:
            for r in sh.text_frame.paragraphs[0].runs:
                r._r.get_or_add_rPr().set('spc', '150')
        return sh

    def hexagon(self, s, x, y, d, fill, label='', color=WHITE, size=18):
        sh = s.shapes.add_shape(MSO_SHAPE.HEXAGON, I(self.X(x, d)), I(y), I(d), I(d * 0.88))
        self._fill(sh, fill)
        if label:
            self._tf(sh.text_frame, label, size, color, True, FONT_HEAD, PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        return sh

    def dot(self, s, x, y, d, fill, line=None):
        sh = s.shapes.add_shape(MSO_SHAPE.OVAL, I(self.X(x, d)), I(y), I(d), I(d))
        self._fill(sh, fill, line)
        return sh

    def disc(self, s, x, y, d, icon, fill=CORAL_SOFT, color=CORAL, ring=None):
        self.dot(s, x, y, d, fill, line=ring)
        k = d * 0.56
        self.icon(s, icon, x + (d - k) / 2, y + (d - k) / 2, k, color)

    def icon(self, s, name, x, y, size, color):
        return s.shapes.add_picture(str(icon_file(self.assets, name, color)), I(self.X(x, size)), I(y), I(size), I(size))

    def arrow(self, s, x, y, w=0.5, h=0.36, fill=LAV):
        sh = s.shapes.add_shape(MSO_SHAPE.LEFT_ARROW if self.rtl else MSO_SHAPE.RIGHT_ARROW, I(self.X(x, w)), I(y), I(w), I(h))
        self._fill(sh, fill)
        return sh

    def line(self, s, x1, y1, x2, y2, color=LAV, width=2):
        ln = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, I(self.X(x1, 0)), I(y1), I(self.X(x2, 0)), I(y2))
        ln.line.color.rgb = color
        ln.line.width = Pt(width)
        return ln

    def text(self, s, x, y, w, h, content, size=18, color=TEXT, bold=False, font=FONT, align=PP_ALIGN.LEFT,
             anchor=MSO_ANCHOR.TOP, after=0, line_spacing=None):
        box = s.shapes.add_textbox(I(self.X(x, w)), I(y), I(w), I(h))
        tf = box.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        self._tf(tf, content, size, color, bold, font, align, anchor=anchor, after=after, line_spacing=line_spacing)
        return box

    def _tf(self, tf, content, size, color, bold, font, align, anchor=MSO_ANCHOR.TOP, after=0, line_spacing=None):
        tf.word_wrap = True
        tf.vertical_anchor = anchor
        tf.margin_left = tf.margin_right = I(0.04)
        tf.margin_top = tf.margin_bottom = 0
        paras = content if isinstance(content, list) else [content]
        for i, para in enumerate(paras):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            opts = para if isinstance(para, dict) else {}
            para = opts.get('t', para) if opts else para
            runs = para if isinstance(para, list) else [(para, {})]
            arabic = has_ar(''.join(t for t, _ in runs))
            p.alignment = self.flip(opts.get('align', align))
            p.space_after = Pt(opts.get('after', after))
            if line_spacing:
                p.line_spacing = line_spacing
            elif arabic:
                p.line_spacing = 1.0
            if arabic:
                p._p.get_or_add_pPr().set('rtl', '1')
            for txt, ro in runs:
                for piece, ltr in (bidi_segments(txt) if arabic else [(txt, True)]):
                    r = p.add_run()
                    r.text = piece
                    f = r.font
                    f.name = ro.get('font', opts.get('font', font))
                    f.size = Pt(ro.get('size', opts.get('size', size)))
                    f.bold = ro.get('bold', opts.get('bold', bold))
                    f.color.rgb = ro.get('color', opts.get('color', color))
                    rPr = r._r.get_or_add_rPr()
                    if arabic:
                        rPr.set('lang', 'en-US' if ltr else 'ar-SA')
                    etree.SubElement(rPr, qn('a:cs')).set('typeface', FONT)

    # ---- animation: every shape drawn inside the block is one build step
    @contextlib.contextmanager
    def build(self, s, effect='fade', on='click', delay=0.0, dur=0.5, direction=None, stagger=0.0):
        tree = s.shapes._spTree
        first = len(tree)
        yield
        if self.dropping:
            self._last = []
            return
        names = []
        for el in list(tree)[first:]:
            self.k += 1
            name = 'b%04d' % self.k
            next(el.iter(qn('p:cNvPr'))).set('name', name)
            names.append(name)
        if direction == 'start':
            direction = 'right' if self.rtl else 'left'
        if names:
            self.plan.setdefault(self.n, []).append(dict(names=names, effect=effect, on=on, delay=delay, dur=dur, dir=direction,
                                                         stagger=stagger))
        self._last = names

    def emphasis(self, names, on='click', delay=0.0):
        """A pulse on shapes that are already on the slide (GrowShrink with auto-reverse)."""
        if self.dropping:
            return
        self.plan.setdefault(self.n, []).append(dict(names=names, effect='pulse', on=on, delay=delay, dur=0.6, dir=None, stagger=0.0))

    def hbars(self, s, x, y, w, rows, vmax, fmt, pitch, bar_h, label_w, value_w, size, colors, log=False, vmin=1.0):
        """Horizontal bars drawn from shapes. rows = [(label, value)]. Returns the bar shapes' names via build blocks."""
        track = w - label_w - value_w
        for i, (lab, v) in enumerate(rows):
            yy = y + i * pitch
            self.text(s, x, yy, label_w - 0.12, bar_h, lab, size=size, bold=True, color=INK, anchor=MSO_ANCHOR.MIDDLE,
                      align=PP_ALIGN.RIGHT)
            self.card(s, x + label_w, yy, track, bar_h, fill=GREY, radius=0.5, shadow=False)
        for i, (lab, v) in enumerate(rows):
            yy = y + i * pitch
            frac = (math.log10(v / vmin) / math.log10(vmax / vmin)) if log else v / vmax
            with self.build(s, 'wipe', on='after' if i == 0 else 'with', delay=0.12 * i, dur=0.7, direction='start'):
                self.card(s, x + label_w, yy, max(track * frac, 0.08), bar_h, fill=colors[i], radius=0.5, shadow=False)
                self.text(s, x + label_w + track + 0.1, yy, value_w - 0.1, bar_h, fmt(v) if callable(fmt) else fmt % v, size=size, bold=True, color=INK,
                          anchor=MSO_ANCHOR.MIDDLE)

    def save(self, path, plan_path):
        self.check_clicks()
        self.prs.save(str(path))
        plan_path.write_text(json.dumps(self.plan, indent=1), encoding='utf-8')


def rows_slide(d, s, rows, y0=2.05, pitch=0.93, h=0.8, groups=((0, 1), (2, 3), (4,)), head_w=2.9, sizes=(17, 15)):
    """Five numbered rows (label, head, body) built in groups: the first group appears after the title, each later one on a click."""
    for g, idx in enumerate(groups):
        for m, i in enumerate(idx):
            lab, head, body, col = rows[i]
            with d.build(s, 'fly', on=('after' if g == 0 else 'click') if m == 0 else 'with', delay=0.2 * m, dur=0.5,
                         direction='left' if not d.rtl else 'right'):
                y = y0 + i * pitch
                d.hexagon(s, MX, y + 0.02, 0.85, col, lab, size=17, color=WHITE if col != GOLD else INK)
                d.card(s, MX + 1.05, y, CW - 1.05, h, fill=WHITE, radius=0.25)
                d.text(s, MX + 1.3, y, head_w, h, head, size=sizes[0], bold=True, color=INK, anchor=MSO_ANCHOR.MIDDLE)
                d.text(s, MX + 1.3 + head_w + 0.2, y, CW - 1.05 - head_w - 0.75, h, body, size=sizes[1], color=TEXT, anchor=MSO_ANCHOR.MIDDLE)


# ---------------------------------------------------------------- the talk
def build(lang, S):
    global LANG
    LANG = lang
    assets = HERE / 'assets'
    d = Deck(assets, rtl=lang == 'ar')
    F = XR.key_facts(S, H)
    RF = XR.remedy_facts(S, H, F)
    A, B = F['sha'], F['shb']
    M, E, CL, EL = S['main'], S['efficiency']['models'], S['collapse'], S['edge_laptop']['models']
    nm = {k: S['models'][k]['name'] for k in S['models']}
    nwil = sum(1 for v in S['tests']['sha']['sha']['vs_best'].values() if v['p_holm'] < 0.05)
    nsep = max(nwil, len(A['hholm']))
    cross = [r for tr in XR.TRAIN for key, r in S['ranks'][tr].items() if key.startswith('cross_')]
    nsig, ntgt = sum(1 for r in cross if r['p'] < 0.05 and r['rho'] > 0), len(cross)
    rlo, rhi = min(r['rho'] for r in cross), max(r['rho'] for r in cross)
    fast = min(H.CORE, key=lambda k: E[k]['cpu_fp32_4t']['median_ms'])
    bad = F['collapsed']
    ratios = [CL[tr][k]['per_seed'][sd] / CL[tr][k]['median'] for tr, k, sd in bad]
    BF, BC = S['bnft'], S['bnft_ctrl']
    thr = lambda tr, k: 2 * CL[tr][k]['median']
    rep = sum(1 for tr, k, sd in bad if BF[tr][k][str(sd)]['test_mae'] <= thr(tr, k))
    crep = sum(1 for tr, k, sd in bad if BC[tr][k][str(sd)]['test_mae'] <= thr(tr, k))
    W8 = XR.count_word
    pc = lambda v: ('%.1f' % v)
    times = A['lr_cost'] / A['span']

    # 1 ------------------------------------------------------------ title (dark)
    s = d.slide(T('Which lightweight backbone should count the crowd?', 'أيّ شبكة أساسية خفيفة تعدّ الحشود؟'),
                dict(en='Good morning. My name is Abdullah Aloufi. I did this work with Hesham Alsenani. Our paper asks one '
                        'simple question. Which small neural network should we use to count people in a crowd? We tested eight '
                        'small networks in the same fair way. Let me show you what we found.',
                     ar='صباح الخير. اسمي عبدالله العوفي. أنجزتُ هذا العمل مع هشام السناني. ورقتنا تطرح سؤالاً بسيطاً: أيّ شبكة '
                        'عصبية صغيرة نستعمل لعدّ الناس في الحشود؟ اختبرنا ثماني شبكات صغيرة بالطريقة العادلة نفسها. '
                        'وسأعرض عليكم ما وجدناه.',
                     key_en='one question, eight small networks, one fair test.', key_ar='سؤال واحد، ثماني شبكات صغيرة، اختبار عادل واحد.'),
                dark=True, frame=False)
    with d.build(s, 'fade', on='after', dur=0.6):
        d.pill(s, MX, 1.05, text_width(T('RESEARCH PAPER  |  2026', 'ورقة بحثية  |  2026'), 12) * T(1.22, 1.0) + 0.7, 0.38,
               T('RESEARCH PAPER  |  2026', 'ورقة بحثية  |  2026'), fill=VIOLET, color=GOLD, size=12, spacing=not d.rtl)
    with d.build(s, 'rise', on='after', dur=0.8):
        d.text(s, MX, 1.7, 8.4, 2.1, [T('Which lightweight backbone', 'أيّ شبكة أساسية خفيفة'),
                                      T('should count the crowd?', 'تعدّ الحشود؟')],
               size=T(40, 46), bold=True, color=WHITE, font=FONT_HEAD, line_spacing=1.05)
    with d.build(s, 'wipe', on='after', dur=0.6, direction='start'):
        d.rect(s, MX, 3.95, 1.4, 0.08, CORAL)
        d.rect(s, MX + 1.5, 3.95, 0.6, 0.08, MINT)
        d.rect(s, MX + 2.2, 3.95, 0.25, 0.08, GOLD)
    with d.build(s, 'fade', on='after', dur=0.6):
        d.text(s, MX, 4.2, 7.4, 0.9, T('Eight backbones under one protocol: accuracy, transfer, robustness, CPU speed and '
                                       'silent failures', 'ثماني شبكات تحت بروتوكول واحد: الدقة، والانتقال، والمتانة، وسرعة '
                                       'المعالج، والفشل الصامت'), size=19, color=ICE)
    with d.build(s, 'fade', on='after', dur=0.6):
        for i, (n_en, n_ar, af_en, af_ar) in enumerate([
                ('Abdullah Ahmed Aloufi', 'عبدالله أحمد العوفي', 'Taibah University', 'جامعة طيبة'),
                ('Hesham Alsenani', 'هشام السناني', 'Islamic University of Madinah', 'الجامعة الإسلامية بالمدينة المنورة')]):
            x = MX + i * 3.75
            d.card(s, x, 5.45, 3.55, 0.95, fill=VIOLET, radius=0.2, shadow=False)
            d.text(s, x + 0.22, 5.55, 3.2, 0.45, T(n_en, n_ar), size=17, bold=True, color=WHITE)
            d.text(s, x + 0.22, 5.95, 3.2, 0.4, T(af_en, af_ar), size=13, color=GOLD)
    with d.build(s, 'zoom', on='after', dur=0.7):
        d.dot(s, 9.35, 1.7, 3.0, None, line=GOLD)
        d.disc(s, 9.65, 2.0, 2.4, 'account-group', fill=CORAL, color=WHITE)

    # 2 ------------------------------------------------------------ the task
    s = d.slide(T('Counting a crowd: add up a density map', 'عدّ الحشد: نجمع خريطة الكثافة'),
                dict(en='First, how does a computer count a crowd? We start with a camera image. [CLICK] The network turns the '
                        'image into a density map. Bright areas mean many people. [CLICK] Then we add up the whole map. The sum '
                        'is the number of people. [CLICK] Why does this matter? In Hajj and Umrah, crowd safety is very '
                        'important. And cameras need small, fast models.',
                     ar='أولاً، كيف يعدّ الحاسب الحشد؟ نبدأ بصورة من الكاميرا. [نقرة] تحوّل الشبكة الصورة إلى خريطة كثافة؛ '
                        'المناطق المضيئة تعني ناساً كثيرين. [نقرة] ثم نجمع الخريطة كلها، والمجموع هو عدد الناس. [نقرة] ولماذا '
                        'يهمّ هذا؟ في الحج والعمرة سلامة الحشود مهمة جداً، والكاميرات تحتاج نماذج صغيرة وسريعة.',
                     key_en='image, then density map, then sum = count.', key_ar='صورة، ثم خريطة كثافة، ثم المجموع = العدد.'),
                kicker=T('The task', 'المهمة'))
    steps = [('camera-outline', CORAL_SOFT, CORAL, T('1  Camera image', '1  صورة الكاميرا'),
              T('A photo of a crowd', 'صورة لحشد من الناس')),
             ('fire', GOLD_SOFT, RGBColor(0xE0, 0x9A, 0x10), T('2  Density map', '2  خريطة الكثافة'),
              T('Bright = many people', 'المضيء = ناس كثيرون')),
             ('sigma', MINT_SOFT, MINT_DARK, T('3  Count', '3  العدد'), T('Count = sum of the map', 'العدد = مجموع الخريطة'))]
    pw, gap, y0 = 3.35, 0.95, 2.25
    for i, (ic, soft, col, head, body) in enumerate(steps):
        x = MX + 0.25 + i * (pw + gap)
        with d.build(s, 'zoom' if i else 'zoom', on='after' if i == 0 else 'click', dur=0.6):
            if i:
                d.arrow(s, x - gap + 0.2, y0 + 1.15, w=0.55, h=0.42, fill=CORAL)
            d.card(s, x, y0, pw, 3.0, fill=WHITE)
            d.disc(s, x + (pw - 1.45) / 2, y0 + 0.3, 1.45, ic, fill=soft, color=col)
            d.text(s, x + 0.2, y0 + 1.95, pw - 0.4, 0.45, head, size=21, bold=True, color=INK, align=PP_ALIGN.CENTER)
            d.text(s, x + 0.2, y0 + 2.42, pw - 0.4, 0.45, body, size=16, color=MUTED, align=PP_ALIGN.CENTER)
    with d.build(s, 'rise', on='click', dur=0.6):
        d.card(s, MX, 5.6, CW, 0.95, fill=INK, radius=0.25, shadow=False)
        d.icon(s, 'map-marker-radius-outline', MX + 0.3, 5.78, 0.6, GOLD)
        d.text(s, MX + 1.1, 5.6, CW - 1.4, 0.95, T('Why it matters: crowd safety in Hajj and Umrah. Cameras need small, fast models.',
                                                    'لماذا يهمّ: سلامة الحشود في الحج والعمرة. والكاميرات تحتاج نماذج صغيرة وسريعة.'),
               size=19, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)

    # 3 ------------------------------------------------------------ the gap
    s = d.slide(T('The problem: papers change many things at once', 'المشكلة: الأوراق تغيّر أشياء كثيرة معاً'),
                dict(en='Here is the problem. [CLICK] From one paper to the next, the head and the training recipe change with the backbone. '
                        '[CLICK] They measure speed on different hardware. And one public code validates on the test set. '
                        '[CLICK] So our idea is simple. We change only the backbone. Everything else stays the same.',
                     ar='هذه هي المشكلة. [نقرة] من ورقة إلى أخرى يتغيّر الرأس ووصفة التدريب مع الشبكة الأساسية. [نقرة] وتقيس السرعة على أجهزة '
                        'مختلفة، ويوجد كود منشور يتحقق على مجموعة الاختبار نفسها. [نقرة] ففكرتنا بسيطة: نغيّر الشبكة الأساسية فقط، '
                        'ويبقى كل شيء آخر كما هو.',
                     key_en='change only the backbone.', key_ar='نغيّر الشبكة الأساسية فقط.'),
                kicker=T('The problem', 'المشكلة'))
    cards = [('swap-horizontal', T('A new head each time', 'رأس جديد في كل مرة')),
             ('tune-variant', T('A different training recipe', 'وصفة تدريب مختلفة')),
             ('chip', T('Speed on different hardware', 'السرعة على أجهزة مختلفة')),
             ('eye-off-outline', T('Settings chosen on the test set', 'إعدادات تُختار على الاختبار'))]
    cw2, ch2 = (CW - 0.4) / 2, 1.3
    for g in range(2):
        for j in range(2):
            with d.build(s, 'fly', on='click' if j == 0 else 'with', delay=0.25 * j, dur=0.6, direction='bottom'):
                ic, lab = cards[g * 2 + j]
                x, y = MX + j * (cw2 + 0.4), 2.15 + g * (ch2 + 0.3)
                d.card(s, x, y, cw2, ch2, fill=WHITE)
                d.disc(s, x + 0.3, y + 0.2, 0.9, ic, fill=CORAL_SOFT, color=CORAL)
                d.text(s, x + 1.45, y, cw2 - 2.25, ch2, lab, size=20, bold=True, color=INK, anchor=MSO_ANCHOR.MIDDLE)
                d.icon(s, 'close-circle', x + cw2 - 0.62, y + 0.42, 0.45, CORAL)
    with d.build(s, 'zoom', on='click', dur=0.6):
        d.card(s, MX, 5.5, CW, 1.05, fill=MINT, radius=0.3)
        d.icon(s, 'lightbulb-on-outline', MX + 0.35, 5.7, 0.65, WHITE)
        d.text(s, MX + 1.2, 5.5, CW - 1.5, 1.05, T('Our idea: change only the backbone. Keep everything else the same.',
                                                   'فكرتنا: نغيّر الشبكة الأساسية فقط، ونُبقي كل شيء آخر كما هو.'),
               size=22, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)

    # 3b ----------------------------------------------------------- objectives and research questions (doctor's round, 2026-12-20)
    s = d.slide(T('Five objectives, five research questions', 'خمسة أهداف وخمسة أسئلة بحثية'),
                dict(en='Our study has five objectives, and each objective has one research question. The first two are about '
                        'accuracy: which backbone counts best, and how much the learning rate and the checkpoint rule change the '
                        'error. [CLICK] The next two are about the real world: other datasets, damaged images, and speed on a CPU. '
                        '[CLICK] The last one is about runs that fail without any warning, and how to repair them.',
                     ar='لدراستنا خمسة أهداف، ولكل هدف سؤال بحثي واحد. الهدفان الأولان عن الدقة: أيّ شبكة تعدّ أفضل، وكم يغيّر معدل '
                        'التعلم وقاعدة نقطة الحفظ من الخطأ. [نقرة] والهدفان التاليان عن الواقع: مجموعات بيانات أخرى، وصور تالفة، '
                        'والسرعة على المعالج. [نقرة] والهدف الأخير عن التشغيلات التي تفشل دون أي إنذار، وكيف نصلحها.',
                     key_en='five objectives, each with one research question.', key_ar='خمسة أهداف، لكل هدف سؤال بحثي.'),
                kicker=T('Objectives', 'الأهداف'))
    rows_slide(d, s, [
        ('O1', T('Compare 8 backbones', 'مقارنة 8 شبكات'), T('RQ1: Which counts best, and is its lead larger than the seed-to-seed variation?',
                                                              'س1: أيّها يعدّ أفضل، وهل تفوّقه أكبر من التباين بين البذور؟'), CORAL),
        ('O2', T('Settings around it', 'الإعدادات المحيطة'), T('RQ2: How much do the learning rate and the checkpoint rule change the error?',
                                                               'س2: كم يغيّر معدل التعلم وقاعدة نقطة الحفظ من الخطأ؟'), GOLD),
        ('O3', T('Transfer and damage', 'الانتقال والتلف'), T('RQ3: Does the ranking hold on 6 other datasets and under 9 image damages?',
                                                               'س3: هل يصمد الترتيب على 6 مجموعات أخرى وتحت 9 أنواع من التلف؟'), MINT),
        ('O4', T('Speed on a CPU', 'السرعة على المعالج'), T('RQ4: What does each model cost after ONNX export and 8-bit quantization?',
                                                             'س4: كم يكلّف كل نموذج بعد التصدير إلى ONNX والتكميم إلى 8 بت؟'), VIOLET),
        ('O5', T('Silent failures', 'الفشل الصامت'), T('RQ5: Where does a silent failure come from, and can a short phase repair it?',
                                                        'س5: من أين يأتي الفشل الصامت، وهل تصلحه مرحلة قصيرة؟'), CORAL_DARK)])

    # 3c ----------------------------------------------------------- literature review and the gap
    s = d.slide(T('What earlier work did, and what is missing', 'ماذا قدّمت الأبحاث السابقة، وما الناقص؟'),
                dict(en='Here is what earlier work did. Density-map counters are accurate, but they use heavy backbones like VGG. '
                        'Lightweight counters are fast, but each paper builds a new design and measures speed on its own hardware. '
                        '[CLICK] Studies of robustness and transfer use heavy backbones, or train each model with its own recipe. And '
                        'the studies on Hajj use private images or zero-shot counters only. [CLICK] So no study keeps everything fixed, '
                        'changes only the backbone, repeats the training, and then tests transfer, damage and speed. That is our gap.',
                     ar='هذا ما قدّمته الأبحاث السابقة. عدّادات خرائط الكثافة دقيقة لكنها تستعمل شبكات ثقيلة مثل VGG. والعدّادات '
                        'الخفيفة سريعة، لكن كل ورقة تبني تصميماً جديداً وتقيس السرعة على أجهزتها. [نقرة] ودراسات المتانة والانتقال '
                        'تستعمل شبكات ثقيلة أو تدرّب كل نموذج بوصفته الخاصة. ودراسات الحج تستعمل صوراً غير منشورة أو عدّادات بلا '
                        'تدريب فقط. [نقرة] إذن لا توجد دراسة تثبّت كل شيء وتغيّر الشبكة الأساسية فقط وتكرّر التدريب ثم تختبر '
                        'الانتقال والتلف والسرعة. هذه هي الفجوة.',
                     key_en='no study changes only the backbone and then tests transfer, damage and speed.',
                     key_ar='لا توجد دراسة تغيّر الشبكة الأساسية فقط ثم تختبر الانتقال والتلف والسرعة.'),
                kicker=T('Literature review', 'مراجعة الأدبيات'))
    lit = [('chart-bell-curve', T('Density-map counters', 'عدّادات خرائط الكثافة'), T('MCNN, CSRNet, Bayesian loss, DM-Count', 'MCNN و CSRNet والخسارة البايزية و DM-Count'),
            T('accurate, but heavy VGG backbones', 'دقيقة لكن بشبكات VGG ثقيلة')),
           ('feather', T('Lightweight counters', 'العدّادات الخفيفة'), T('SANet, MobileCount, SKT, FFNet, ZIP', 'SANet و MobileCount و SKT و FFNet و ZIP'),
            T('a new design each time; speed on different hardware', 'تصميم جديد كل مرة؛ والسرعة على أجهزة مختلفة')),
           ('shield-half-full', T('Robustness and transfer', 'المتانة والانتقال'), T('DCCUS, MPCount, AWCC-Net, CrowdCC', 'DCCUS و MPCount و AWCC-Net و CrowdCC'),
            T('heavy backbones, or each model with its own recipe', 'شبكات ثقيلة، أو لكل نموذج وصفته')),
           ('mosque', T('Hajj crowd analysis', 'تحليل حشود الحج'), T('Bhuiyan et al., HAJJv2, AlYabis et al.', 'بهويان وآخرون، و HAJJv2، واليابس وآخرون'),
            T('private images, or zero-shot counters only', 'صور غير منشورة، أو عدّادات بلا تدريب فقط'))]
    lw, lh = (CW - 0.4) / 2, 1.55
    for g in range(2):
        for j in range(2):
            ic, head, works, lim = lit[g * 2 + j]
            with d.build(s, 'fly', on=('after' if g == 0 else 'click') if j == 0 else 'with', delay=0.25 * j, dur=0.6, direction='bottom'):
                x, y = MX + j * (lw + 0.4), 2.05 + g * (lh + 0.22)
                d.card(s, x, y, lw, lh, fill=WHITE)
                d.disc(s, x + 0.25, y + 0.3, 0.9, ic, fill=LAV_SOFT, color=VIOLET)
                d.text(s, x + 1.35, y + 0.12, lw - 1.55, 0.45, head, size=19, bold=True, color=INK)
                d.text(s, x + 1.35, y + 0.55, lw - 1.55, 0.45, works, size=14, color=MUTED)
                d.text(s, x + 1.35, y + 0.98, lw - 1.55, 0.45, lim, size=15, bold=True, color=CORAL_DARK)
    with d.build(s, 'zoom', on='click', dur=0.6):
        d.card(s, MX, 5.75, CW, 0.95, fill=MINT, radius=0.3)
        d.icon(s, 'magnify', MX + 0.35, 5.9, 0.62, WHITE)
        d.text(s, MX + 1.2, 5.75, CW - 1.5, 0.95, T('The gap: no study changes only the backbone, repeats the training, and tests transfer, damage and CPU speed.',
                                                    'الفجوة: لا دراسة تغيّر الشبكة الأساسية فقط وتكرّر التدريب ثم تختبر الانتقال والتلف وسرعة المعالج.'),
               size=18, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)

    # 4 ------------------------------------------------------------ eight backbones
    s = d.slide(T('Eight small backbones, one heavy reference', 'ثماني شبكات أساسية صغيرة، ومرجع ثقيل واحد'),
                dict(en='We chose eight small backbones. A backbone is the part of the network that looks at the image. Four are '
                        'classic CNNs. [CLICK] Four are hybrids. They mix a CNN with transformer ideas. [CLICK] We also trained one big '
                        'network, VGG-19, only as a reference. It has about ten times more parameters.',
                     ar='اخترنا ثماني شبكات أساسية صغيرة. الشبكة الأساسية هي الجزء الذي ينظر إلى الصورة. أربع منها شبكات CNN '
                        'تقليدية. [نقرة] وأربع هجينة تجمع CNN مع أفكار المحوّلات (Transformer). [نقرة] ودرّبنا أيضاً شبكة كبيرة واحدة، VGG-19، '
                        'مرجعاً فقط، وفيها نحو عشرة أضعاف المعاملات.',
                     key_en='4 CNN + 4 hybrid, and VGG-19 as a heavy reference.', key_ar='4 CNN و4 هجينة، و VGG-19 مرجعاً ثقيلاً.'),
                kicker=T('What we compare', 'ما نقارنه'))
    rows = [(['mnv2', 'mnv3', 'effb0', 'mnv4'], CORAL, CORAL_SOFT, T('CNN', 'CNN')),
            (['mvit_xs', 'mvit_s', 'evit_b1', 'fastvit'], MINT, MINT_SOFT, T('Hybrid', 'هجينة'))]
    bw = (CW - 2.6 - 3 * 0.25) / 4
    for r, (ks, col, soft, lab) in enumerate(rows):
        y = 2.2 + r * 1.65
        with d.build(s, 'fade', on='after' if r == 0 else 'click', dur=0.5):
            d.pill(s, MX, y + 0.3, 2.3, 0.5, lab, fill=col, size=16)
            d.text(s, MX, y + 0.88, 2.3, 0.4, T('classic convolutions', 'التفافات تقليدية') if r == 0 else T('CNN + transformer ideas', 'CNN + أفكار المحوّلات'),
                   size=13, color=MUTED, align=PP_ALIGN.CENTER)
        for j, k in enumerate(ks):
            with d.build(s, 'zoom', on='with', delay=0.15 * (j + 1), dur=0.5):
                x = MX + 2.6 + j * (bw + 0.25)
                d.card(s, x, y, bw, 1.35, fill=WHITE, line=soft)
                d.rect(s, x + 0.25, y + 0.22, 0.5, 0.08, col)
                d.text(s, x + 0.25, y + 0.4, bw - 0.4, 0.45, nm[k], size=fit_size(nm[k], bw - 0.75, 19, 12), bold=True, color=INK)
                d.text(s, x + 0.25, y + 0.85, bw - 0.4, 0.4, T('%.1f M parameters' % (E[k]['parameters'] / 1e6),
                                                                '%.1f مليون معامل' % (E[k]['parameters'] / 1e6)), size=14, color=MUTED)
    with d.build(s, 'fade', on='click', dur=0.6):
        d.card(s, MX + 2.6, 5.65, CW - 2.6, 0.8, fill=LAV_SOFT, radius=0.3, shadow=False)
        d.text(s, MX + 2.9, 5.65, CW - 3.2, 0.8, T('Heavy reference: VGG-19, %.1f M parameters' % (E[H.REF]['parameters'] / 1e6),
                                                   'المرجع الثقيل: VGG-19، %.1f مليون معامل' % (E[H.REF]['parameters'] / 1e6)),
               size=18, bold=True, color=VIOLET, anchor=MSO_ANCHOR.MIDDLE)

    # 5 ------------------------------------------------------------ protocol
    s = d.slide(T('One fair protocol for every backbone', 'بروتوكول عادل واحد لكل شبكة'),
                dict(en='Here is our fair protocol. Every backbone gets the same decoder, the same loss, and the same training '
                        'time. [CLICK] We chose the learning rate on held-out images, not on the test images. And we trained '
                        'every model five times, with five different seeds. [CLICK] Then we tested the models in four ways: '
                        'their own test set, six other datasets, nine kinds of image damage, and speed on a CPU.',
                     ar='هذا بروتوكولنا العادل. كل شبكة تأخذ المفكّك نفسه، والخسارة نفسها، ووقت التدريب نفسه. [نقرة] واخترنا معدل '
                        'التعلم على صور محجوزة، لا على صور الاختبار. ودرّبنا كل نموذج خمس مرات ببذور مختلفة. [نقرة] ثم اختبرنا '
                        'النماذج بأربع طرق: مجموعة الاختبار الخاصة بها، وست مجموعات أخرى، وتسعة أنواع من تلف الصور، والسرعة على المعالج.',
                     key_en='same decoder, loss and budget; rate chosen on held-out images; five seeds; four tests.',
                     key_ar='المفكّك والخسارة والميزانية نفسها؛ المعدل يُختار على صور محجوزة؛ خمس بذور؛ أربعة اختبارات.'),
                kicker=T('How we test', 'كيف نختبر'))
    nodes = [('layers-triple-outline', T('Same decoder', 'المفكّك نفسه')),
             ('target', T('Same loss and budget', 'الخسارة والميزانية نفسها')),
             ('tune-vertical', T('Rate on held-out images', 'المعدل على صور محجوزة')),
             ('dice-multiple-outline', T('5 seeds each', '5 بذور لكل نموذج'))]
    nw, ngap = (CW - 3 * 0.45) / 4, 0.45
    groups = [[0, 1], [2, 3]]
    for g, idx in enumerate(groups):
        for m, i in enumerate(idx):
            with d.build(s, 'wipe', on=('after' if g == 0 else 'click') if m == 0 else 'with', delay=0.35 * m, dur=0.6, direction='start'):
                x = MX + i * (nw + ngap)
                if i:
                    d.arrow(s, x - ngap + 0.06, 2.95, w=0.34, h=0.32, fill=CORAL)
                d.card(s, x, 2.15, nw, 1.95, fill=WHITE)
                d.disc(s, x + (nw - 0.95) / 2, 2.32, 0.95, nodes[i][0], fill=LAV_SOFT, color=VIOLET)
                d.text(s, x + 0.15, 3.38, nw - 0.3, 0.6, nodes[i][1], size=18, bold=True, color=INK, align=PP_ALIGN.CENTER)
    tests = [('clipboard-check-outline', T('Own test set', 'الاختبار الخاص')), ('database-outline', T('6 other datasets', '6 مجموعات أخرى')),
             ('image-filter-drama', T('9 image damages', '9 أنواع تلف')), ('speedometer', T('Speed on a CPU', 'السرعة على المعالج'))]
    with d.build(s, 'fade', on='click', dur=0.4):
        d.text(s, MX, 4.45, CW, 0.4, T('Four tests', 'أربعة اختبارات'), size=16, bold=True, color=CORAL_DARK)
    for i, (ic, lab) in enumerate(tests):
        with d.build(s, 'rise', on='with', delay=0.15 * (i + 1), dur=0.5):
            x = MX + i * (nw + ngap)
            d.card(s, x, 4.95, nw, 1.25, fill=INK, radius=0.25, shadow=False)
            d.icon(s, ic, x + 0.25, 5.27, 0.6, GOLD)
            d.text(s, x + 1.0, 4.95, nw - 1.15, 1.25, lab, size=17, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)

    # 6 ------------------------------------------------------------ result 1: accuracy
    order = sorted(H.CORE, key=lambda k: M['sha'][k]['mae']['mean'])
    s = d.slide(T('Result 1: the backbones are close', 'النتيجة 1: الشبكات متقاربة'),
                dict(en='Result one: accuracy. The bars show the error on Part A. Lower is better. %s has the lowest error on '
                        'both parts. But look at the gap. [CLICK] The best and the worst are only %s people apart. [CLICK] And the '
                        'statistics separate the best from at most %s of the other seven. With five seeds, the backbones are '
                        'hard to separate.' % (nm[A['best']], pc(A['span']), W8(nsep)),
                     ar='النتيجة الأولى: الدقة. الأعمدة تُظهر الخطأ على الجزء A، والأقل أفضل. %s أقل خطأً على الجزأين. لكن انظروا '
                        'إلى الفرق. [نقرة] بين الأفضل والأسوأ %s شخصاً فقط. [نقرة] والإحصاء يميّز الأفضل عن نموذج واحد على الأكثر '
                        'من السبعة الباقية. فبخمس بذور يصعب التمييز بين الشبكات.' % (nm[A['best']], pc(A['span'])),
                     key_en='%s is best, but the gap is small (%s people).' % (nm[A['best']], pc(A['span'])),
                     key_ar='%s الأفضل، لكن الفرق صغير (%s شخصاً).' % (nm[A['best']], pc(A['span']))),
                kicker=T('Result 1  |  Accuracy', 'النتيجة 1  |  الدقة'))
    d.text(s, MX, 2.0, 7.4, 0.4, T('Mean absolute error on Part A (people), five seeds; lower is better',
                                   'متوسط الخطأ المطلق على الجزء A (أشخاص)، خمس بذور؛ الأقل أفضل'), size=14, color=MUTED)
    d.hbars(s, MX, 2.5, 7.6, [(nm[k], M['sha'][k]['mae']['mean']) for k in order], 90, '%.1f', 0.5, 0.36, 2.3, 0.8, 15,
            [CORAL if k == A['best'] else LAV for k in order])
    for j, (big, lab, col) in enumerate([(pc(A['span']), T('people between the best and the worst', 'شخصاً بين الأفضل والأسوأ'), CORAL),
                                         (T('≤ %d of 7' % nsep, '%d من 7' % nsep),
                                          T('backbones separated from the best by statistical tests',
                                            'على الأكثر: نماذج تميّزت عن الأفضل إحصائياً'), MINT_DARK)]):
        with d.build(s, 'zoom', on='click', dur=0.6):
            y = 2.45 + j * 2.05
            d.card(s, 8.85, y, CW - 8.15, 1.8, fill=WHITE)
            d.text(s, 9.1, y + 0.15, CW - 8.6, 0.85, big, size=44, bold=True, color=col, font=FONT_HEAD)
            d.text(s, 9.1, y + 1.0, CW - 8.6, 0.7, lab, size=15, color=TEXT)

    # 7 ------------------------------------------------------------ result 2: learning rate
    s = d.slide(T('Result 2: the learning rate matters as much as the backbone', 'النتيجة 2: معدل التعلم مهم بقدر الشبكة'),
                dict(en='Result two: the learning rate. The gap between the backbones is %s people. [CLICK] But one backbone with '
                        'a poor learning rate loses up to %s people. That is %.1f times the gap. [CLICK] So tune the learning '
                        'rate for each backbone and each dataset.' % (pc(A['span']), pc(A['lr_cost']), times),
                     ar='النتيجة الثانية: معدل التعلم. الفرق بين الشبكات %s شخصاً. [نقرة] لكن شبكة واحدة بمعدل تعلم سيئ تخسر حتى %s '
                        'شخصاً، أي %.1f ضعف الفرق. [نقرة] فاضبطوا معدل التعلم لكل شبكة ولكل مجموعة بيانات.'
                        % (pc(A['span']), pc(A['lr_cost']), times),
                     key_en='a poor learning rate costs more than the choice of backbone.', key_ar='معدل التعلم السيئ يكلّف أكثر من اختيار الشبكة.'),
                kicker=T('Result 2  |  Learning rate', 'النتيجة 2  |  معدل التعلم'))
    vmax = A['lr_cost'] * 1.08
    for j, (lab, v, col) in enumerate([(T('Gap between the eight backbones', 'الفرق بين الشبكات الثماني'), A['span'], LAV),
                                       (T('One backbone, a poor learning rate', 'شبكة واحدة بمعدل تعلم سيئ'), A['lr_cost'], CORAL)]):
        y = 2.35 + j * 1.55
        with d.build(s, 'fade', on='after' if j == 0 else 'click', dur=0.4):
            d.text(s, MX, y, CW, 0.45, lab, size=19, bold=True, color=INK)
            d.card(s, MX, y + 0.55, CW - 1.8, 0.62, fill=GREY, radius=0.5, shadow=False)
        with d.build(s, 'wipe', on='with', delay=0.2, dur=0.9, direction='start'):
            d.card(s, MX, y + 0.55, (CW - 1.8) * v / vmax, 0.62, fill=col, radius=0.5, shadow=False)
            d.text(s, MX + CW - 1.65, y + 0.5, 1.65, 0.7, pc(v), size=30, bold=True, color=CORAL_DARK if j else VIOLET, font=FONT_HEAD)
    with d.build(s, 'rise', on='click', dur=0.6):
        d.card(s, MX, 5.55, CW, 0.95, fill=INK, radius=0.3, shadow=False)
        d.icon(s, 'tune-vertical', MX + 0.3, 5.73, 0.6, GOLD)
        d.text(s, MX + 1.1, 5.55, CW - 1.4, 0.95, T('Tune the learning rate for each backbone and each dataset.',
                                                    'اضبطوا معدل التعلم لكل شبكة ولكل مجموعة بيانات.'),
               size=20, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
    d.text(s, MX, 6.6, CW, 0.3, T('Part A, people. Cost measured against the tuned rate.', 'الجزء A، بالأشخاص. الكلفة مقيسة مقابل المعدل المضبوط.'),
           size=12, color=MUTED)

    # 8 ------------------------------------------------------------ result 3: checkpoint
    s = d.slide(T('Result 3: never pick the checkpoint on the test set', 'النتيجة 3: لا تختاروا نقطة الحفظ على الاختبار'),
                dict(en='Result three: the checkpoint. A checkpoint is a saved copy of the model during training. If you pick it '
                        'using the test set, the error looks %s percent lower on Part A. [CLICK] On Part B, it looks %s percent '
                        'lower. The model did not change at all. [CLICK] So never pick the checkpoint on the test set.'
                        % (pc(A['opt']), pc(B['opt_ok'])),
                     ar='النتيجة الثالثة: نقطة الحفظ. نقطة الحفظ نسخة محفوظة من النموذج أثناء التدريب. إذا اخترتها باستعمال مجموعة '
                        'الاختبار، يبدو الخطأ أقل بنسبة %s بالمئة على الجزء A. [نقرة] وعلى الجزء B أقل بنسبة %s بالمئة، مع أن '
                        'النموذج لم يتغير أبداً. [نقرة] فلا تختاروا نقطة الحفظ على مجموعة الاختبار.' % (pc(A['opt']), pc(B['opt_ok'])),
                     key_en='a choice on the test set flatters the result.', key_ar='الاختيار على الاختبار يجمّل النتيجة.'),
                kicker=T('Result 3  |  Checkpoint', 'النتيجة 3  |  نقطة الحفظ'))
    for j, (v, lab) in enumerate([(A['opt'], T('Part A', 'الجزء A')), (B['opt_ok'], T('Part B (without failed runs)', 'الجزء B (دون التشغيلات المنهارة)'))]):
        x = MX + 0.6 + j * 5.6
        with d.build(s, 'zoom', on='after' if j == 0 else 'click', dur=0.7):
            d.dot(s, x, 2.15, 2.6, WHITE, line=CORAL if j else GOLD)
            d.text(s, x, 2.75, 2.6, 0.9, '−%s%%' % pc(v), size=40, bold=True, color=CORAL_DARK, font=FONT_HEAD, align=PP_ALIGN.CENTER)
            d.text(s, x - 0.4, 3.6, 3.4, 0.5, T('lower error, on paper', 'خطأ أقل على الورق'), size=15, color=MUTED, align=PP_ALIGN.CENTER)
            d.text(s, x + 2.85, 3.05, 2.4, 0.9, lab, size=20, bold=True, color=INK, anchor=MSO_ANCHOR.MIDDLE)
    with d.build(s, 'rise', on='click', dur=0.6):
        d.card(s, MX, 5.35, CW, 1.05, fill=CORAL, radius=0.3)
        d.icon(s, 'eye-off-outline', MX + 0.35, 5.55, 0.65, WHITE)
        d.text(s, MX + 1.25, 5.35, CW - 1.5, 1.05, T('Same model, better number: an error picked on the test set is not a fair result.',
                                                     'النموذج نفسه ورقم أفضل: خطأ يُختار على الاختبار ليس نتيجة عادلة.'),
               size=19, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)

    # 9 ------------------------------------------------------------ result 4: transfer
    s = d.slide(T('Result 3: a ranking does not travel well', 'النتيجة 3: الترتيب لا ينتقل جيداً'),
                dict(en='Result three: other datasets. We tested every model on six other datasets, without any new training. '
                        '[CLICK] The ranking did not travel well. Only %d of %d rank correlations were significant. [CLICK] So a '
                        'model that wins on one dataset may not win on another.' % (nsig, ntgt),
                     ar='النتيجة الثالثة: مجموعات بيانات أخرى. اختبرنا كل نموذج على ست مجموعات أخرى دون أي تدريب جديد. [نقرة] '
                        'والترتيب لم ينتقل جيداً: %d فقط من %d معاملات ارتباط كانت دالة. [نقرة] فالنموذج الذي يفوز على مجموعة قد '
                        'لا يفوز على أخرى.' % (nsig, ntgt),
                     key_en='only %d of %d correlations significant.' % (nsig, ntgt), key_ar='%d فقط من %d ارتباطاً دال.' % (nsig, ntgt)),
                kicker=T('Result 3  |  Other datasets', 'النتيجة 3  |  مجموعات أخرى'))
    dsets = ['UCF-QNRF', 'JHU-CROWD++', 'UCF_CC_50', 'Mall', 'HAJJv2', T('The other part', 'الجزء الآخر')]
    for i, lab in enumerate(dsets):
        with d.build(s, 'zoom', on='after' if i == 0 else 'with', delay=0.12 * i, dur=0.45):
            x = MX + (i % 3) * 2.45
            y = 2.3 + (i // 3) * 1.25
            d.card(s, x, y, 2.25, 1.0, fill=WHITE, line=LAV_SOFT)
            d.icon(s, 'database-outline', x + 0.18, y + 0.25, 0.5, VIOLET)
            d.text(s, x + 0.75, y, 1.45, 1.0, lab, size=fit_size(lab, 1.4, 16, 11), bold=True, color=INK, anchor=MSO_ANCHOR.MIDDLE)
    with d.build(s, 'zoom', on='click', dur=0.7):
        d.card(s, 8.4, 2.25, CW - 7.7, 2.3, fill=INK, radius=0.15)
        d.text(s, 8.4, 2.4, CW - 7.7, 1.1, T('%d of %d' % (nsig, ntgt), '%d من %d' % (nsig, ntgt)), size=50, bold=True, color=GOLD,
               font=FONT_HEAD, align=PP_ALIGN.CENTER)
        d.text(s, 8.6, 3.5, CW - 8.1, 0.9, T('rank correlations significant (before correction)', 'ارتباطات رتبية دالة (قبل التصحيح)'),
               size=15, color=WHITE, align=PP_ALIGN.CENTER)
        d.text(s, 8.4, 4.65, CW - 7.7, 0.4, T('range %+.2f to %+.2f' % (rlo, rhi), 'المدى من %+.2f إلى %+.2f' % (rlo, rhi)),
               size=14, color=MUTED, align=PP_ALIGN.CENTER)
    with d.build(s, 'rise', on='click', dur=0.6):
        d.card(s, MX, 5.4, CW, 1.0, fill=MINT, radius=0.3)
        d.icon(s, 'swap-horizontal', MX + 0.35, 5.58, 0.65, WHITE)
        d.text(s, MX + 1.25, 5.4, CW - 1.5, 1.0, T('A winner on one dataset may not win on another.', 'الفائز على مجموعة قد لا يفوز على أخرى.'),
               size=20, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)

    # 10 ----------------------------------------------------------- result 5: corruptions
    kinds = {c: sum(S['corruption']['sha'][k]['rd_by_kind'][c] for k in H.CORE) / len(H.CORE) for c in S['corruptions']}
    korder = sorted(kinds, key=kinds.get, reverse=True)
    CN = {'noise': T('Sensor noise', 'ضجيج الحسّاس'), 'low_light': T('Low light', 'إضاءة ضعيفة'), 'overexposure': T('Over-exposure', 'إضاءة زائدة'),
          'low_contrast': T('Low contrast', 'تباين منخفض'), 'haze': T('Haze', 'ضباب'), 'defocus': T('Defocus', 'عدم التركيز'),
          'motion': T('Motion blur', 'ضبابية الحركة'), 'jpeg': T('JPEG', 'ضغط JPEG'), 'low_res': T('Low resolution', 'دقة منخفضة')}
    s = d.slide(T('Result 5: blur hurts the most', 'النتيجة 5: الضبابية تضرّ أكثر'),
                dict(en='Result five: damaged images. We added nine kinds of damage, like noise, blur and darkness. The bars show '
                        'how much the error grows. %s and %s hurt the most. [CLICK] %s hurt the least. The error grew by only %d '
                        'percent.' % (CN[korder[0]], CN[korder[1]].lower(), CN[korder[-1]], round(kinds[korder[-1]])),
                     ar='النتيجة الخامسة: الصور التالفة. أضفنا تسعة أنواع من التلف مثل الضجيج والضبابية والظلام. والأعمدة تُظهر كم '
                        'يزيد الخطأ. %s و%s تضرّان أكثر. [نقرة] و%s تضرّ أقل، فالخطأ زاد %d بالمئة فقط.'
                        % (CN[korder[0]], CN[korder[1]], CN[korder[-1]], round(kinds[korder[-1]])),
                     key_en='blur hurts most; train with augmentation if the camera can shake.', key_ar='الضبابية تضرّ أكثر.'),
                kicker=T('Result 5  |  Damaged images', 'النتيجة 5  |  الصور التالفة'))
    d.text(s, MX, 2.0, CW, 0.4, T('Error increase under each damage, Part A, mean of the eight backbones (%)',
                                  'زيادة الخطأ تحت كل نوع تلف، الجزء A، متوسط الشبكات الثماني (%)'), size=14, color=MUTED)
    cols = [CORAL if i < 2 else (MINT if i == len(korder) - 1 else LAV) for i in range(len(korder))]
    d.hbars(s, MX, 2.45, CW - 4.0, [(CN[c], kinds[c]) for c in korder], max(kinds.values()) * 1.05, '+%.0f%%', 0.47, 0.34, 2.6, 1.1, 15, cols)
    with d.build(s, 'zoom', on='click', dur=0.6):
        d.card(s, MX + CW - 3.6, 2.6, 3.6, 3.4, fill=INK, radius=0.15)
        d.icon(s, 'blur', MX + CW - 2.25, 2.9, 0.9, GOLD)
        d.text(s, MX + CW - 3.4, 3.95, 3.2, 1.0, T('Blur hurts most.', 'الضبابية تضرّ أكثر.'), size=22, bold=True, color=WHITE,
               align=PP_ALIGN.CENTER)
        d.text(s, MX + CW - 3.4, 4.75, 3.2, 1.0, T('Over-exposure hurts least.', 'والإضاءة الزائدة تضرّ أقل.'), size=17, color=ICE,
               align=PP_ALIGN.CENTER)

    # 11 ----------------------------------------------------------- result 6: CPU
    lorder = sorted(H.CORE + [H.REF], key=lambda k: E[k]['cpu_fp32_4t']['median_ms'])
    s = d.slide(T('Result 4: speed on a CPU', 'النتيجة 4: السرعة على المعالج'),
                dict(en='Result four: speed on a CPU. The bars show the time for one frame. The fastest model is %s. [CLICK] It needs '
                        '%s milliseconds per frame on a desktop CPU. [CLICK] On a laptop CPU, it needs %d milliseconds. [CLICK] '
                        'But be careful with 8-bit compression. Only %d of %d models kept their accuracy.'
                        % (nm[fast], pc(E[fast]['cpu_fp32_4t']['median_ms']), round(EL[fast]['cpu_fp32_4t']['median_ms']),
                           len(F['int8_keep']), F['int8_n']),
                     ar='النتيجة الرابعة: السرعة على المعالج. الأعمدة تُظهر زمن الإطار الواحد. أسرع نموذج %s. [نقرة] يحتاج %s جزءاً من '
                        'الألف من الثانية للإطار على معالج مكتبي. [نقرة] وعلى معالج لابتوب يحتاج %d. [نقرة] لكن انتبهوا للضغط إلى 8 '
                        'بت: %d فقط من %d نماذج حافظ على دقته.'
                        % (nm[fast], pc(E[fast]['cpu_fp32_4t']['median_ms']), round(EL[fast]['cpu_fp32_4t']['median_ms']),
                           len(F['int8_keep']), F['int8_n']),
                     key_en='%s is fastest; 8-bit compression often breaks accuracy.' % nm[fast], key_ar='%s الأسرع؛ والضغط إلى 8 بت يكسر الدقة غالباً.' % nm[fast]),
                kicker=T('Result 4  |  CPU speed', 'النتيجة 4  |  سرعة المعالج'))
    d.text(s, MX, 2.0, 7.6, 0.4, T('Milliseconds per 768 × 1024 frame, desktop CPU, 4 threads (log scale)',
                                   'زمن الإطار الواحد بأجزاء من الألف من الثانية، معالج مكتبي، 4 خيوط، بمقياس لوغاريتمي'), size=13, color=MUTED)
    d.hbars(s, MX, 2.45, 7.6, [(nm[k], E[k]['cpu_fp32_4t']['median_ms']) for k in lorder], 700, lambda v: ('%.1f' % v) if v < 10 else '%.0f' % v,
            0.44, 0.32, 2.3, 0.75, 14,
            [MINT if k == fast else (GREY if k == H.REF else LAV) for k in lorder], log=True, vmin=4)
    stats = [(T('%s ms' % pc(E[fast]['cpu_fp32_4t']['median_ms']), '%s ms' % pc(E[fast]['cpu_fp32_4t']['median_ms'])),
              T('%s on a desktop CPU' % nm[fast], '%s على معالج مكتبي' % nm[fast]), MINT_DARK),
             (T('%d ms' % round(EL[fast]['cpu_fp32_4t']['median_ms']), '%d ms' % round(EL[fast]['cpu_fp32_4t']['median_ms'])),
              T('the same model on a laptop CPU', 'النموذج نفسه على معالج لابتوب'), VIOLET),
             (T('%d of %d' % (len(F['int8_keep']), F['int8_n']), '%d من %d' % (len(F['int8_keep']), F['int8_n'])),
              T('kept accuracy after 8-bit compression', 'حافظ على الدقة بعد الضغط إلى 8 بت'), CORAL_DARK)]
    for j, (big, lab, col) in enumerate(stats):
        with d.build(s, 'fly', on='click', dur=0.5, direction='right' if not d.rtl else 'left'):
            y = 2.35 + j * 1.38
            d.card(s, 8.85, y, CW - 8.15, 1.22, fill=WHITE)
            d.text(s, 9.1, y + 0.08, CW - 8.6, 0.6, big, size=30, bold=True, color=col, font=FONT_HEAD)
            d.text(s, 9.1, y + 0.7, CW - 8.6, 0.45, lab, size=14, color=TEXT)

    # 12 ----------------------------------------------------------- result 7: silent failures
    s = d.slide(T('Result 5: some runs fail silently, and a short phase repairs them', 'النتيجة 5: تشغيلات تنهار بصمت، ومرحلة قصيرة تصلحها'),
                dict(en='Result five is a surprise. Each dot is one training run on Part B. [CLICK] Four of the forty runs failed '
                        'silently. On Part A, none failed. [CLICK] The training looked normal. But the test error was %.0f to %.0f '
                        'times the usual. The good news: the validation error showed all four, before any test. And a short '
                        'repair of %s steps, with the normalization layers in test mode, fixed all four.'
                        % (min(ratios), max(ratios), H.num(BF['shb'][H.CORE[0]]['0']['steps'])),
                     ar='النتيجة الخامسة مفاجأة. كل نقطة تشغيل تدريب واحد على الجزء B. [نقرة] أربعة من أربعين تشغيلاً انهارت بصمت، '
                        'وعلى الجزء A لم ينهر شيء. [نقرة] التدريب بدا طبيعياً، لكن خطأ الاختبار كان من %.0f إلى %.0f أضعاف المعتاد. '
                        'والخبر الجيد: خطأ التحقق كشف الأربعة كلها قبل أي اختبار. ومرحلة إصلاح قصيرة من %s خطوة، وطبقات التطبيع '
                        'في وضع الاختبار، أصلحت الأربعة كلها.' % (min(ratios), max(ratios), H.num(BF['shb'][H.CORE[0]]['0']['steps'])),
                     key_en='4 of 40 runs on Part B; the validation error catches them.', key_ar='4 من 40 تشغيلاً على الجزء B؛ وخطأ التحقق يكشفها.'),
                kicker=T('Result 5  |  Silent failures', 'النتيجة 5  |  الفشل الصامت'))
    d.text(s, MX, 2.0, 6.5, 0.4, T('Part B: 8 backbones × 5 seeds = 40 runs', 'الجزء B: ثماني شبكات، خمس بذور لكل منها، 40 تشغيلاً'),
           size=14, color=MUTED)
    failed_names = []
    for r, k in enumerate(H.CORE):
        y = 2.5 + r * 0.47
        d.text(s, MX, y, 2.2, 0.4, nm[k], size=14, bold=True, color=INK, anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.RIGHT)
        with d.build(s, 'zoom', on='after' if r == 0 else 'with', delay=0.08 * r, dur=0.35, stagger=0.04):
            for sd in range(5):
                f = sd in CL['shb'][k]['collapsed_seeds']
                d.dot(s, MX + 2.45 + sd * 0.62, y + 0.02, 0.36, CORAL if f else MINT)
        failed_names += [d._last[sd] for sd in CL['shb'][k]['collapsed_seeds']]
    d.emphasis(failed_names, on='click')
    with d.build(s, 'fade', on='with', dur=0.5):
        d.pill(s, MX + 2.4, 6.35, 3.1, 0.4, T('Part A: 0 of 40 failed', 'لم ينهر أي تشغيل على الجزء A'), fill=MINT_SOFT, color=MINT_DARK, size=13)
    facts = [('chart-line', T('Training loss looked normal', 'خسارة التدريب بدت طبيعية'), MINT_DARK),
             ('alert-octagon-outline', T('Test error %.0f to %.0f × the usual' % (min(ratios), max(ratios)),
                                         'خطأ الاختبار من %.0f إلى %.0f أضعاف المعتاد' % (min(ratios), max(ratios))), CORAL_DARK),
             ('shield-check-outline', T('Validation error flagged all four', 'خطأ التحقق كشف الأربعة كلها'), VIOLET),
             ('wrench-outline', T('A %s-step repair fixed %s of %s' % (H.num(BF['shb'][H.CORE[0]]['0']['steps']), W8(rep), W8(len(bad))),
                                  'إصلاح بـ %s خطوة عالج %d من %d' % (H.num(BF['shb'][H.CORE[0]]['0']['steps']), rep, len(bad))), MINT_DARK)]
    assert rep == len(bad), 'the speech says the repair fixed all four'
    for j, (ic, lab, col) in enumerate(facts):
        with d.build(s, 'fly', on='click' if j == 0 else 'with', delay=0.3 * j, dur=0.5, direction='bottom'):
            y = 2.35 + j * 1.02
            d.card(s, 6.6, y, CW - 5.9, 0.88, fill=WHITE)
            d.icon(s, ic, 6.85, y + 0.16, 0.56, col)
            d.text(s, 7.65, y, CW - 7.1, 0.88, lab, size=17, bold=True, color=INK, anchor=MSO_ANCHOR.MIDDLE)

    # 13 ----------------------------------------------------------- result 8: the repair
    s = d.slide(T('Result 8: a short repair works', 'النتيجة 8: إصلاح قصير ينجح'),
                dict(en='Can we repair them? Yes. We trained each model for %s more steps, with the normalization layers in test '
                        'mode. [CLICK] This repaired all four failures. [CLICK] As a control, we did the same steps in training mode. '
                        'It repaired only %s. [CLICK] Then we tried runs that we never used for tuning. The repair fixed all four '
                        'failures there too.' % (H.num(BF['shb'][H.CORE[0]]['0']['steps']), W8(crep)),
                     ar='هل نستطيع إصلاحها؟ نعم. درّبنا كل نموذج %s خطوة إضافية وطبقات التطبيع في وضع الاختبار. [نقرة] فأصلح ذلك '
                        'الانهيارات الأربعة كلها. [نقرة] وتجربةً ضابطة، كرّرنا الخطوات نفسها في وضع التدريب، فأصلحت واحداً فقط. [نقرة] '
                        'ثم جرّبنا على تشغيلات لم نستعملها في الضبط، فأصلح الانهيارات الأربعة هناك أيضاً.'
                        % H.num(BF['shb'][H.CORE[0]]['0']['steps']),
                     key_en='1,000 steps with normalization in test mode repair the failures.', key_ar='1,000 خطوة والتطبيع في وضع الاختبار تصلح الانهيارات.'),
                kicker=T('Result 8  |  Repair', 'النتيجة 8  |  الإصلاح'))
    d.text(s, MX, 2.0, 6.0, 0.4, T('Test error of the four failed runs: before → after', 'خطأ الاختبار للتشغيلات المنهارة الأربعة: قبل ← بعد'),
           size=14, color=MUTED)
    with d.build(s, 'fade', on='after', dur=0.5, stagger=0.2):
        for j, (tr, k, sd) in enumerate(bad):
            y = 2.5 + j * 0.95
            d.card(s, MX, y, 5.9, 0.78, fill=WHITE)
            d.text(s, MX + 0.2, y, 2.4, 0.78, T('%s, seed %d' % (nm[k], sd + 1), '%s، البذرة %d' % (nm[k], sd + 1)), size=14, bold=True, color=INK,
                   anchor=MSO_ANCHOR.MIDDLE)
            d.text(s, MX + 2.65, y, 1.15, 0.78, pc(CL[tr][k]['per_seed'][sd]), size=20, bold=True, color=CORAL_DARK, anchor=MSO_ANCHOR.MIDDLE,
                   align=PP_ALIGN.RIGHT)
            d.arrow(s, MX + 3.95, y + 0.24, w=0.5, h=0.3, fill=LAV)
            d.text(s, MX + 4.6, y, 1.15, 0.78, pc(BF[tr][k][str(sd)]['test_mae']), size=20, bold=True, color=MINT_DARK, anchor=MSO_ANCHOR.MIDDLE)
    verdicts = [(T('Normalization in test mode', 'التطبيع في وضع الاختبار'), T('%d of %d repaired' % (rep, len(bad)), '%d من %d أُصلحت' % (rep, len(bad))), MINT),
                (T('Control: training mode', 'تجربة ضابطة: وضع التدريب'), T('%d of %d repaired' % (crep, len(bad)), '%d من %d أُصلح' % (crep, len(bad))), LAV),
                (T('Runs never used for tuning', 'تشغيلات لم تُستعمل في الضبط'), T('%d of %d repaired' % (RF['ho_rep'], RF['ho_n']),
                                                                             '%d من %d أُصلحت' % (RF['ho_rep'], RF['ho_n'])), MINT)]
    for j, (head, big, col) in enumerate(verdicts):
        with d.build(s, 'zoom', on='click', dur=0.6):
            y = 2.45 + j * 1.3
            d.card(s, 7.0, y, CW - 6.3, 1.12, fill=col if col != LAV else LAV_SOFT, radius=0.2)
            d.text(s, 7.3, y + 0.1, CW - 6.9, 0.45, head, size=15, bold=True, color=WHITE if col != LAV else VIOLET)
            d.text(s, 7.3, y + 0.5, CW - 6.9, 0.55, big, size=24, bold=True, color=WHITE if col != LAV else VIOLET, font=FONT_HEAD)

    # 13b ---------------------------------------------------------- objectives and findings (doctor's round, 2026-12-20)
    best = A['best']
    nbad = len(bad)
    s = d.slide(T('Each objective has an answer', 'لكل هدف جواب'),
                dict(en='Let me go back to the five objectives. Each one has an answer. One: MobileNetV2 is the best on both parts, but the '
                        'lead is small. Two: the learning rate and the checkpoint rule change the error as much as the backbone. '
                        '[CLICK] Three: the ranking does not travel well to other datasets. Four: the fastest model and the effect of '
                        '8-bit quantization. [CLICK] Five: the silent failures, and the repair that fixed them.',
                     ar='لنعد إلى الأهداف الخمسة؛ لكل هدف جواب. الأول: MobileNetV2 الأفضل على الجزأين لكن الفارق صغير. الثاني: معدل '
                        'التعلم وقاعدة نقطة الحفظ يغيّران الخطأ بقدر ما تغيّره الشبكة الأساسية. [نقرة] الثالث: الترتيب لا ينتقل جيداً '
                        'إلى مجموعات أخرى. الرابع: أسرع نموذج وأثر التكميم إلى 8 بت. [نقرة] الخامس: الفشل الصامت والإصلاح الذي عالجه.',
                     key_en='all five objectives were met; each has a number.', key_ar='تحققت الأهداف الخمسة، ولكل هدف رقم.'),
                kicker=T('Objectives and findings', 'الأهداف والنتائج'))
    rows_slide(d, s, [
        ('O1', T('Best backbone', 'أفضل شبكة'),
         T('%s: MAE %.1f on Part A and %.1f on Part B; on Part A it is separated from at most %s of the other seven' % (nm[best], M['sha'][best]['mae']['mean'], M['shb'][best]['mae']['mean'], W8(nsep)),
           '%s: الخطأ %.1f على الجزء A و%.1f على الجزء B؛ وعلى الجزء A لا يتميّز إحصائياً إلا عن %s من السبع الأخرى على الأكثر' % (nm[best], M['sha'][best]['mae']['mean'], M['shb'][best]['mae']['mean'],
                                                                                    {0: 'لا شيء', 1: 'واحدة', 2: 'اثنتين'}.get(nsep, str(nsep)))), CORAL),
        ('O2', T('Settings', 'الإعدادات'),
         T('On Part A, a poor rate costs up to %.1f people; a checkpoint chosen on the test set lowers the error by %.1f%%' % (A['lr_cost'], A['opt']),
           'على الجزء A: معدل سيئ يكلّف حتى %.1f شخصاً، ونقطة حفظ تُختار على الاختبار تخفض الخطأ %.1f%%' % (A['lr_cost'], A['opt'])), GOLD),
        ('O3', T('Transfer', 'الانتقال'),
         T('Rank correlation from %+.2f to %+.2f; significant for %d of %d targets' % (rlo, rhi, nsig, ntgt),
           'ارتباط الترتيب بين %s و%s؛ دالّ في %d من %d' % (('سالب %.2f' % -rlo) if rlo < 0 else '%.2f' % rlo, ('سالب %.2f' % -rhi) if rhi < 0 else '%.2f' % rhi, nsig, ntgt)), MINT),
        ('O4', T('CPU speed', 'سرعة المعالج'),
         T('Fastest: %s at %.1f ms per frame; 8-bit keeps the error within 5%% for %d of %d' % (nm[fast], E[fast]['cpu_fp32_4t']['median_ms'], len(F['int8_keep']), F['int8_n']),
           'الأسرع: %s بـ %.1f ms للإطار؛ والتكميم يحفظ الخطأ ضمن 5%% في %d من %d' % (nm[fast], E[fast]['cpu_fp32_4t']['median_ms'], len(F['int8_keep']), F['int8_n'])), VIOLET),
        ('O5', T('Silent failures', 'الفشل الصامت'),
         T('%d of %d runs on Part B; flagged by validation; the repair fixed %d of %d' % (nbad, F['n_runs']['shb'], rep, nbad),
           '%d من %d تشغيلاً على الجزء B؛ يكشفها التحقق؛ والإصلاح عالج %d من %d' % (nbad, F['n_runs']['shb'], rep, nbad)), CORAL_DARK)],
        head_w=2.2, sizes=(17, 15))

    # 14 ----------------------------------------------------------- practices
    s = d.slide(T('What a team should do', 'ماذا يفعل الفريق؟'),
                dict(en='So, what should a team do? First, tune the learning rate for each backbone and each dataset. [CLICK] '
                        'Second, fix the checkpoint rule before you start. [CLICK] Third, train at least five seeds, and report '
                        'the median and the failures. [CLICK] Fourth, check the validation error, and repair a failed model with '
                        'a short phase.',
                     ar='إذن ماذا يفعل الفريق؟ أولاً: اضبطوا معدل التعلم لكل شبكة ولكل مجموعة بيانات. [نقرة] ثانياً: ثبّتوا قاعدة '
                        'نقطة الحفظ قبل البدء. [نقرة] ثالثاً: درّبوا خمس بذور على الأقل، واذكروا الوسيط والانهيارات. [نقرة] رابعاً: '
                        'افحصوا خطأ التحقق، وأصلحوا النموذج المنهار بمرحلة قصيرة.',
                     key_en='four simple practices.', key_ar='أربع ممارسات بسيطة.'),
                kicker=T('Take-home', 'الخلاصة'))
    prs = [(T('Tune the learning rate for each backbone and dataset', 'اضبطوا معدل التعلم لكل شبكة ولكل مجموعة'), CORAL),
           (T('Fix the checkpoint rule before you start', 'ثبّتوا قاعدة نقطة الحفظ قبل البدء'), GOLD),
           (T('Train at least five seeds; report the median and the failures', 'خمس بذور على الأقل؛ اذكروا الوسيط والانهيارات'), MINT),
           (T('Check the validation error; repair with a short phase', 'افحصوا خطأ التحقق؛ وأصلحوا بمرحلة قصيرة'), VIOLET)]
    for j, (lab, col) in enumerate(prs):
        with d.build(s, 'fly', on='after' if j == 0 else 'click', dur=0.5, direction='left' if not d.rtl else 'right'):
            y = 2.15 + j * 1.15
            d.hexagon(s, MX, y, 1.0, col, str(j + 1), size=24, color=WHITE if col != GOLD else INK)
            d.card(s, MX + 1.25, y + 0.02, CW - 1.25, 0.86, fill=WHITE, radius=0.3)
            d.text(s, MX + 1.55, y + 0.02, CW - 1.85, 0.86, lab, size=20, bold=True, color=INK, anchor=MSO_ANCHOR.MIDDLE)

    # 14b ---------------------------------------------------------- conclusion and future work (doctor's round, 2026-12-20)
    s = d.slide(T('Conclusion and future work', 'الخاتمة والعمل المستقبلي'),
                dict(en='To conclude. The eight backbones are close, so the choice of backbone matters less than we expected. The '
                        'settings around the backbone change the error as much. And silent failures exist, but validation images '
                        'catch them and a short phase repairs them. [CLICK] For future work, we want to prevent the failures, for '
                        'example with group normalization or a larger batch. We want to test on a small ARM board. And we want to '
                        'train on larger data, including labelled images from Hajj.',
                     ar='في الختام: الشبكات الثماني متقاربة، فاختيار الشبكة الأساسية أقل أهمية مما توقعنا. والإعدادات المحيطة بها '
                        'تغيّر الخطأ بالقدر نفسه. والفشل الصامت موجود، لكن صور التحقق تكشفه ومرحلة قصيرة تصلحه. [نقرة] وفي العمل '
                        'المستقبلي نريد منع الفشل، مثلاً بالتطبيع الجماعي أو بدفعة أكبر، ونريد الاختبار على لوحة ARM صغيرة، والتدريب '
                        'على بيانات أكبر منها صور موسومة من الحج.',
                     key_en='the backbones are close; the settings matter; failures can be caught and repaired.',
                     key_ar='الشبكات متقاربة؛ والإعدادات مهمة؛ والفشل يُكشف ويُصلَح.'),
                kicker=T('Conclusion', 'الخاتمة'))
    halves = [(T('What we found', 'ما وجدناه'), CORAL, 'check-decagram',
               [T('The eight backbones are close: the choice of backbone matters less than expected', 'الشبكات الثماني متقاربة: اختيار الشبكة أقل أهمية مما توقعنا'),
                T('The settings around the backbone change the error as much', 'الإعدادات المحيطة بها تغيّر الخطأ بالقدر نفسه'),
                T('Silent failures exist; validation catches them; a short phase repairs them', 'الفشل الصامت موجود؛ يكشفه التحقق؛ وتصلحه مرحلة قصيرة')]),
              (T('Future work', 'العمل المستقبلي'), MINT_DARK, 'rocket-launch-outline',
               [T('Prevent the failures: group normalization or a larger batch', 'منع الفشل: التطبيع الجماعي أو دفعة أكبر'),
                T('Measure speed on a small ARM board', 'قياس السرعة على لوحة ARM صغيرة'),
                T('Train on larger data, including labelled Hajj images', 'التدريب على بيانات أكبر، منها صور موسومة من الحج')])]
    hw = (CW - 0.4) / 2
    for i, (head, col, ic, items) in enumerate(halves):
        with d.build(s, 'fly', on='after' if i == 0 else 'click', dur=0.6, direction='bottom'):
            x = MX + i * (hw + 0.4)
            d.card(s, x, 2.05, hw, 4.0, fill=WHITE, line=col)
            d.disc(s, x + 0.3, 2.4, 0.85, ic, fill=CORAL_SOFT if i == 0 else MINT_SOFT, color=col)
            d.text(s, x + 1.35, 2.4, hw - 1.6, 0.85, head, size=22, bold=True, color=INK, anchor=MSO_ANCHOR.MIDDLE)
            d.text(s, x + 0.35, 3.5, hw - 0.7, 3.0, [dict(t=[('●  ', dict(color=col)), (it, {})], after=10) for it in items],
                   size=17, color=TEXT)

    # 15 ----------------------------------------------------------- thank you (dark)
    s = d.slide(T('Thank you', 'شكراً لكم'),
                dict(en='Thank you for listening. We are happy to answer your questions.',
                     ar='شكراً لحسن استماعكم، ويسعدنا أن نجيب عن أسئلتكم.', key_en='', key_ar=''), dark=True, frame=False)
    with d.build(s, 'rise', on='after', dur=0.8):
        d.text(s, MX, 2.1, 7.5, 1.3, T('Thank you', 'شكراً لكم'), size=60, bold=True, color=WHITE, font=FONT_HEAD)
    with d.build(s, 'wipe', on='after', dur=0.6, direction='start'):
        d.rect(s, MX, 3.5, 1.4, 0.08, CORAL)
        d.rect(s, MX + 1.5, 3.5, 0.6, 0.08, MINT)
        d.rect(s, MX + 2.2, 3.5, 0.25, 0.08, GOLD)
    with d.build(s, 'fade', on='after', dur=0.6):
        d.text(s, MX, 3.8, 7.5, 0.6, T('Questions are welcome', 'نرحّب بأسئلتكم'), size=26, color=GOLD, bold=True)
        d.text(s, MX, 4.6, 7.5, 1.2, [T('Abdullah Ahmed Aloufi  |  Taibah University', 'عبدالله أحمد العوفي  |  جامعة طيبة'),
                                      T('Hesham Alsenani  |  Islamic University of Madinah', 'هشام السناني  |  الجامعة الإسلامية بالمدينة المنورة')],
               size=17, color=ICE, after=6)
    with d.build(s, 'zoom', on='after', dur=0.7):
        d.dot(s, 9.35, 1.9, 3.0, None, line=GOLD)
        d.disc(s, 9.65, 2.2, 2.4, 'help-circle-outline', fill=MINT, color=WHITE)

    # backup slides (no animation)
    s = d.slide(T('Backup: limits of the study', 'احتياطي: حدود الدراسة'),
                dict(en='Use this slide only if someone asks about the limits.', ar='استعمل هذه الشريحة فقط إذا سُئلت عن الحدود.'),
                kicker=T('Backup', 'احتياطي'))
    lim = [T('One recipe: batch of 8 crops, 10,000 steps, one loss. Another recipe may change the ranking.',
             'وصفة واحدة: دفعة من 8 قطع، 10,000 خطوة، خسارة واحدة. وصفة أخرى قد تغيّر الترتيب.'),
           T('Small validation sets (30 and 40 images): the choice of the rate is itself noisy.',
             'مجموعات تحقق صغيرة (30 و40 صورة): اختيار المعدل نفسه فيه ضجيج.'),
           T('Speed measured on two x86 CPUs only; no embedded board.', 'السرعة مقيسة على معالجَي x86 فقط؛ لا لوحة مدمجة.'),
           T('Some rules were set during the study; every change is dated in the protocol.', 'بعض القواعد وُضعت أثناء الدراسة؛ وكل تغيير مؤرَّخ في البروتوكول.'),
           T('The repair fixes failures after training; it does not prevent them.', 'الإصلاح يعالج الانهيار بعد التدريب ولا يمنع حدوثه.')]
    for j, t in enumerate(lim):
        y = 2.1 + j * 0.92
        d.card(s, MX, y, CW, 0.78, fill=WHITE)
        d.hexagon(s, MX + 0.2, y + 0.12, 0.6, CORAL_SOFT, str(j + 1), color=CORAL_DARK, size=14)
        d.text(s, MX + 1.0, y, CW - 1.3, 0.78, t, size=17, color=INK, anchor=MSO_ANCHOR.MIDDLE)

    s = d.slide(T('Backup: how the numbers were checked', 'احتياطي: كيف تُحقّق من الأرقام'),
                dict(en='Use this slide only if someone asks how we checked the numbers.', ar='استعمل هذه الشريحة فقط إذا سُئلت كيف تحققنا من الأرقام.'),
                kicker=T('Backup', 'احتياطي'))
    chk = [('file-document-outline', T('A dated protocol, written before the first run', 'بروتوكول مؤرَّخ كُتب قبل أول تشغيل')),
           ('script-text-outline', T('Every number in the paper is read from the result files by a script', 'كل رقم في الورقة يقرؤه سكربت من ملفات النتائج')),
           ('check-decagram', T('An independent script recomputes the numbers from the stored predictions', 'سكربت مستقل يعيد حساب الأرقام من التنبؤات المحفوظة')),
           ('dice-multiple-outline', T('Five seeds per model; paired tests and a bootstrap over seeds and images', 'خمس بذور لكل نموذج؛ اختبارات مزدوجة وإعادة معاينة للبذور والصور'))]
    for j, (ic, t) in enumerate(chk):
        y = 2.1 + j * 1.1
        d.card(s, MX, y, CW, 0.92, fill=WHITE)
        d.disc(s, MX + 0.2, y + 0.11, 0.7, ic, fill=MINT_SOFT, color=MINT_DARK)
        d.text(s, MX + 1.15, y, CW - 1.4, 0.92, t, size=18, color=INK, anchor=MSO_ANCHOR.MIDDLE)
    return d


GLOSSARY = [('backbone', 'باك-بون', 'الشبكة الأساسية'), ('density map', 'دِنسِتي ماب', 'خريطة الكثافة'),
            ('protocol', 'برو-تو-كول', 'بروتوكول'), ('validation', 'فاليديشن', 'التحقق'), ('checkpoint', 'تشِك-بوينت', 'نقطة الحفظ'),
            ('seed', 'سيد', 'بذرة'), ('hybrid', 'هاي-برِد', 'هجين'), ('transformer', 'ترانسفورمر', 'المحوّل'),
            ('correlation', 'كورِليشن', 'ارتباط'), ('significant', 'سِغنِفِكَنت', 'دال إحصائياً'), ('corruption / damage', 'كرَبشن / دامِج', 'تلف'),
            ('milliseconds', 'مِلي-سِكَندز', 'أجزاء من الألف من الثانية'), ('quantization / 8-bit', 'كوانتي-زيشن / إيت بِت', 'التكميم'),
            ('normalization', 'نورمَلاي-زيشن', 'التطبيع'), ('parameters', 'بارامِترز', 'معاملات'), ('learning rate', 'لِرنِنغ ريت', 'معدل التعلم')]


def write_speech(en_deck, ar_deck, path):
    nmain = next(i for i, n in enumerate(en_deck.notes, 1) if n['title'] == 'Thank you')      # backup slides follow it
    total = sum(n['secs'] for n in en_deck.notes[:nmain])
    clicks = sum(n['en'].count(CLICK_EN) for n in en_deck.notes)
    words = sum(len(re.sub(r'\[[^\]]+\]', '', n['en']).split()) for n in en_deck.notes[:nmain])
    out = ['# What to say on each slide (simple English, with the Arabic under it)', '',
           'Planned for a slow speaker: about %d words a minute. Main talk: %d slides, %d words, about %d:%02d minutes, %d clicks.'
           % (WPM, nmain, words, total // 60, total % 60, clicks),
           'Press the clicker once at each [CLICK]. Speak slowly; a pause is better than a fast sentence. The two backup '
           'slides at the end are only for questions.', '',
           '**كيف تستعمل هذا الملف:** اقرأ الجملة الإنجليزية ببطء، وتحتها ترجمتها لتفهم ما تقول. اضغط مرة واحدة عند كل [CLICK]. '
           'الزمن محسوب على سرعة بطيئة (نحو %d كلمة في الدقيقة)، فلا تستعجل. إذا تغيّر المتحدث فغيّر الاسم في الشريحة الأولى فقط.' % WPM, '',
           '## Hard words: how to say them', '', '| English | النطق التقريبي | المعنى |', '|---|---|---|']
    out += ['| %s | %s | %s |' % g for g in GLOSSARY]
    out.append('')
    for i, (ne, na) in enumerate(zip(en_deck.notes, ar_deck.notes), 1):
        out += ['## %d. %s  (about %d seconds)' % (i, ne['title'], ne['secs']), '', ne['en'], '', '> ' + na['ar'], '']
        if ne.get('key_en'):
            out += ['**Key idea:** %s  /  **الفكرة الأهم:** %s' % (ne['key_en'], na.get('key_ar', '')), '']
    path.write_text('\n'.join(out), encoding='utf-8')
    return total, clicks, words


def main():
    S = json.loads((ROOT / 'results' / 'summary.json').read_text())
    (HERE / 'assets').mkdir(exist_ok=True)
    crowd_backgrounds(HERE / 'assets')
    decks = {}
    for lang in ('en', 'ar'):
        d = build(lang, S)
        name = 'Crowd_Density_Presentation_%s.pptx' % lang.upper()
        d.save(ROOT / name, HERE / 'assets' / ('anim_plan_%s.json' % lang))
        decks[lang] = d
        print('saved', name, '| slides', d.n, '| click steps', sum(st['on'] == 'click' for v in d.plan.values() for st in v))
    total, clicks, words = write_speech(decks['en'], decks['ar'], ROOT / 'SPEECH_EN_AR.md')
    print('speech: %d words, %d:%02d at %d wpm, %d clicks' % (words, total // 60, total % 60, WPM, clicks))


if __name__ == '__main__':
    main()
