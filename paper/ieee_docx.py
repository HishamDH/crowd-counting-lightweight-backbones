"""A small builder for an IEEE conference-style two-column Word document (US Letter, Times New Roman 10 pt).

Inline markup in text: **bold**, *italic*, ^{superscript}, _{subscript}, {cite:key1,key2}.
References are numbered in order of first citation.
"""
import os
import re
from xml.sax.saxutils import escape

import docx
from docx.oxml import parse_xml
from docx.shared import Inches, Pt

NS = ('xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
      'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"')
W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
FONT = '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman" w:eastAsia="Times New Roman"/>'
# PAPER_STYLE=springer gives a single-column A4 manuscript in the style of Springer journals (decimal headings, Arabic table
# numbers, "Fig. 1" and "Table 1" captions, page numbers); the default is the IEEE two-column layout.
STYLE = os.environ.get('PAPER_STYLE', 'ieee')
SPRINGER = STYLE == 'springer'
if SPRINGER:
    PAGE_W, PAGE_H = 11906, 16838             # A4 in twips
    M_TOP, M_BOT, M_SIDE = 1440, 1440, 1440   # 1 in
    GUTTER = 0
    TEXT_W = PAGE_W - 2 * M_SIDE
    COL_W = TEXT_W
    ROMAN = [''] + [str(i) for i in range(1, 40)]
elif STYLE == 'ieee_a4':          # the IEEE conference template on A4 (IntelliSecAI 2027 asks for A4)
    PAGE_W, PAGE_H = 11906, 16838                 # A4 in twips
    M_TOP, M_BOT, M_SIDE = 1077, 2438, 812        # 19 mm, 43 mm, 14.3 mm as in the IEEE A4 template
    GUTTER = 204                                  # 3.6 mm between columns
    TEXT_W = PAGE_W - 2 * M_SIDE
    COL_W = (TEXT_W - GUTTER) // 2
    ROMAN = ['', 'I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX', 'X', 'XI', 'XII', 'XIII', 'XIV', 'XV', 'XVI', 'XVII', 'XVIII', 'XIX', 'XX']
else:
    PAGE_W, PAGE_H = 12240, 15840                 # US Letter in twips
    M_TOP, M_BOT, M_SIDE = 1080, 1440, 900        # 0.75 in, 1 in, 0.625 in
    GUTTER = 360                                  # 0.25 in between columns
    TEXT_W = PAGE_W - 2 * M_SIDE                  # 7.25 in
    COL_W = (TEXT_W - GUTTER) // 2                # 3.5 in
    ROMAN = ['', 'I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX', 'X', 'XI', 'XII', 'XIII', 'XIV', 'XV', 'XVI', 'XVII', 'XVIII', 'XIX', 'XX']
ROMAN_NUM = {'I': 1, 'II': 2, 'III': 3, 'IV': 4, 'V': 5, 'VI': 6, 'VII': 7, 'VIII': 8}
LINE = 276 if SPRINGER else 233


def sect_pr(cols, last=False):
    typ = '<w:type w:val="continuous"/>'
    c = '<w:cols w:num="2" w:space="%d"/>' % GUTTER if (cols == 2 and not SPRINGER) else '<w:cols w:space="720"/>'
    return ('<w:sectPr %s>%s<w:pgSz w:w="%d" w:h="%d"/><w:pgMar w:top="%d" w:right="%d" w:bottom="%d" w:left="%d" '
            'w:header="720" w:footer="720" w:gutter="0"/>%s</w:sectPr>' % (NS, typ, PAGE_W, PAGE_H, M_TOP, M_SIDE, M_BOT, M_SIDE, c))


def rpr(size=20, bold=False, italic=False, sup=False, sub=False, caps=False, smallcaps=False):
    s = '<w:rPr>' + FONT
    if bold:
        s += '<w:b/><w:bCs/>'
    if italic:
        s += '<w:i/><w:iCs/>'
    if caps:
        s += '<w:caps/>'
    if smallcaps:
        s += '<w:smallCaps/>'
    s += '<w:sz w:val="%d"/><w:szCs w:val="%d"/>' % (size, size)
    if sup:
        s += '<w:vertAlign w:val="superscript"/>'
    if sub:
        s += '<w:vertAlign w:val="subscript"/>'
    return s + '</w:rPr>'


# ---------------------------------------------------------------- equations (OMML)
def _mrpr(size):
    return '<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/><w:sz w:val="%d"/><w:szCs w:val="%d"/></w:rPr>' % (size, size)


MSIZE = 19
MR = _mrpr(MSIZE)
CTRL = '<m:ctrlPr><w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/><w:i/><w:sz w:val="%d"/><w:szCs w:val="%d"/></w:rPr></m:ctrlPr>' % (MSIZE, MSIZE)


def mr(t, plain=False):
    sty = '<m:rPr><m:sty m:val="p"/></m:rPr>' if plain else ''
    return '<m:r>%s%s<m:t xml:space="preserve">%s</m:t></m:r>' % (sty, MR, escape(t))


def msub(e, s):
    return '<m:sSub><m:sSubPr>%s</m:sSubPr><m:e>%s</m:e><m:sub>%s</m:sub></m:sSub>' % (CTRL, e, s)


def msup(e, s):
    return '<m:sSup><m:sSupPr>%s</m:sSupPr><m:e>%s</m:e><m:sup>%s</m:sup></m:sSup>' % (CTRL, e, s)


def msubsup(e, sb, sp):
    return '<m:sSubSup><m:sSubSupPr>%s</m:sSubSupPr><m:e>%s</m:e><m:sub>%s</m:sub><m:sup>%s</m:sup></m:sSubSup>' % (CTRL, e, sb, sp)


def mfrac(n, d):
    return '<m:f><m:fPr>%s</m:fPr><m:num>%s</m:num><m:den>%s</m:den></m:f>' % (CTRL, n, d)


def msum(sb, sp, e):
    sup_hide = '' if sp else '<m:supHide m:val="1"/>'
    return ('<m:nary><m:naryPr><m:chr m:val="&#8721;"/><m:limLoc m:val="undOvr"/>%s%s</m:naryPr>'
            '<m:sub>%s</m:sub><m:sup>%s</m:sup><m:e>%s</m:e></m:nary>' % (sup_hide, CTRL, sb, sp, e))


def mdelim(e, beg='(', end=')'):
    return ('<m:d><m:dPr><m:begChr m:val="%s"/><m:endChr m:val="%s"/>%s</m:dPr><m:e>%s</m:e></m:d>'
            % (escape(beg), escape(end), CTRL, e))


def mfunc(name, e):
    return '<m:func><m:funcPr>%s</m:funcPr><m:fName>%s</m:fName><m:e>%s</m:e></m:func>' % (CTRL, mr(name, plain=True), e)


class Paper:
    def __init__(self, refs):
        self.doc = docx.Document()
        self.body = self.doc.element.body
        for el in list(self.body):
            self.body.remove(el)
        self.body.append(parse_xml(sect_pr(2, last=True)))
        st = self.doc.styles['Normal']
        st.font.name = 'Times New Roman'
        st.font.size = Pt(10)
        st.element.rPr.rFonts.set(W + 'eastAsia', 'Times New Roman')
        st.paragraph_format.space_after = Pt(0)
        st.paragraph_format.space_before = Pt(0)
        self.refs = refs
        self.order = []
        self.n_h1 = self.n_h2 = self.n_fig = self.n_tab = self.n_eq = 0
        self.n_appx, self.appx = 0, []          # appendix tables: numbered A1, A2, ... and set at the end of the paper
        self.words = 0

    # ------------------------------------------------------------ helpers
    def add(self, el):
        self.body.insert(len(self.body) - 1, el)
        return el

    def P(self, xml):
        return self.add(parse_xml('<w:p %s>%s</w:p>' % (NS, xml)))

    def cite(self, key):
        if key not in self.refs:
            raise KeyError('unknown reference ' + key)
        if key not in self.order:
            self.order.append(key)
        return self.order.index(key) + 1

    def resolve(self, text):
        def rep(m):
            nums = sorted(self.cite(k.strip()) for k in m.group(1).split(','))
            out, i = [], 0
            while i < len(nums):          # compress runs of three or more: [3]-[5]
                j = i
                while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
                    j += 1
                if SPRINGER:
                    out.append('%d–%d' % (nums[i], nums[j]) if j - i >= 2 else ', '.join('%d' % n for n in nums[i:j + 1]))
                else:
                    out.append('[%d]–[%d]' % (nums[i], nums[j]) if j - i >= 2 else ', '.join('[%d]' % n for n in nums[i:j + 1]))
                i = j + 1
            return '[' + ', '.join(out) + ']' if SPRINGER else ', '.join(out)
        return re.sub(r'\{cite:([^}]+)\}', rep, text)

    def runs(self, text, size=20, bold=False, italic=False, smallcaps=False, count=False):
        text = re.sub(r'(?<![\w.{/])-(?=\d)', '−', self.resolve(text))
        if SPRINGER:          # IEEE cross-references ("Section IV-G", "Section III") become decimal ones ("Section 4.7", "Section 3")
            text = re.sub(r'Section (VIII|VII|VI|V|IV|III|II|I)-([A-Z])', lambda m: 'Section %d.%d' % (ROMAN_NUM[m.group(1)], ord(m.group(2)) - 64), text)
            text = re.sub(r'Section (VIII|VII|VI|V|IV|III|II|I)\b', lambda m: 'Section %d' % ROMAN_NUM[m.group(1)], text)
        if count:
            self.words += len(re.findall(r"[A-Za-z0-9][A-Za-z0-9\-'.%]*", re.sub(r'[*^_{}]', '', text)))
        out = ''
        for p in re.split(r'(\*\*.+?\*\*|\*[^*]+?\*|\^\{[^}]+\}|_\{[^}]+\})', text):
            if not p:
                continue
            b, i, sup, sub = bold, italic, False, False
            if p.startswith('**') and p.endswith('**') and len(p) > 4:
                p, b = p[2:-2], True
            elif p.startswith('^{'):
                p, sup = p[2:-1], True
            elif p.startswith('_{'):
                p, sub = p[2:-1], True
            elif p.startswith('*') and p.endswith('*') and len(p) > 2:
                p, i = p[1:-1], not italic
            out += '<w:r>%s<w:t xml:space="preserve">%s</w:t></w:r>' % (rpr(size, b, i, sup, sub, smallcaps=smallcaps), escape(p))
        return out

    # ------------------------------------------------------------ front matter (single column)
    def title(self, text):
        if SPRINGER:
            self.P('<w:pPr><w:spacing w:before="0" w:after="240"/><w:jc w:val="left"/></w:pPr>%s' % self.runs(text, size=32, bold=True))
            return
        self.P('<w:pPr><w:spacing w:before="0" w:after="200"/><w:jc w:val="center"/></w:pPr>%s' % self.runs(text, size=48))

    def authors(self, people, per_row=None):
        if SPRINGER:
            names = ' · '.join('%s^{%d%s}' % (p['name'], i, '*' if p.get('corresponding') else '') for i, p in enumerate(people, 1))
            self.P('<w:pPr><w:spacing w:after="120"/></w:pPr>%s' % self.runs(names, size=22, bold=True))
            for i, p in enumerate(people, 1):
                self.P('<w:pPr><w:spacing w:after="0"/></w:pPr>%s' % self.runs('^{%d} %s, %s' % (i, ', '.join(p['affil']), p['email']), size=18))
            for p in people:
                if p.get('corresponding'):
                    self.P('<w:pPr><w:spacing w:after="0"/></w:pPr>%s' % self.runs('*Corresponding author: %s (%s)%s' % (
                        p['name'], p['email'], ('; ORCID %s' % p['orcid']) if p.get('orcid') else ''), size=18))
            self.P('<w:pPr><w:spacing w:after="200"/></w:pPr>')
            return
        per_row = per_row or len(people)
        for start in range(0, len(people), per_row):
            row = people[start:start + per_row]
            w = TEXT_W // len(row)
            x = ('<w:tbl %s><w:tblPr><w:tblW w:w="%d" w:type="dxa"/><w:jc w:val="center"/><w:tblLayout w:type="fixed"/></w:tblPr><w:tblGrid>'
                 % (NS, w * len(row)) + ''.join('<w:gridCol w:w="%d"/>' % w for _ in row) + '</w:tblGrid><w:tr>')
            for p in row:
                x += '<w:tc><w:tcPr><w:tcW w:w="%d" w:type="dxa"/></w:tcPr>' % w
                for k, (line, size, it) in enumerate([(p['name'], 22, False)] + [(a, 20, True) for a in p['affil']] + [(p['email'], 18, False)]):
                    x += '<w:p><w:pPr><w:spacing w:after="0"/><w:jc w:val="center"/></w:pPr>%s</w:p>' % self.runs(line, size=size, italic=it)
                x += '</w:tc>'
            x += '</w:tr></w:tbl>'
            self.add(parse_xml(x))
            self.P('<w:pPr><w:spacing w:after="60"/></w:pPr>')

    def end_front(self):
        """Close the single-column title block; what follows is set in two columns."""
        if SPRINGER:
            return
        self.P('<w:pPr><w:spacing w:after="0" w:line="120" w:lineRule="exact"/>%s</w:pPr>' % sect_pr(1))

    def abstract(self, text, keywords):
        if SPRINGER:
            self.P('<w:pPr><w:spacing w:after="120" w:line="%d" w:lineRule="auto"/><w:jc w:val="both"/></w:pPr>%s%s'
                   % (LINE, self.runs('Abstract  ', size=20, bold=True), self.runs(text, size=20, count=True)))
            self.P('<w:pPr><w:spacing w:after="240"/><w:jc w:val="both"/></w:pPr>%s%s'
                   % (self.runs('Keywords  ', size=20, bold=True), self.runs(keywords, size=20)))
            return
        self.P('<w:pPr><w:spacing w:after="120"/><w:ind w:firstLine="202"/><w:jc w:val="both"/></w:pPr>%s%s'
               % (self.runs('Abstract—', size=18, bold=True, italic=True), self.runs(text, size=18, bold=True, count=True)))
        self.P('<w:pPr><w:spacing w:after="120"/><w:ind w:firstLine="202"/><w:jc w:val="both"/></w:pPr>%s%s'
               % (self.runs('Index Terms—', size=18, bold=True, italic=True), self.runs(keywords, size=18, bold=True)))

    # ------------------------------------------------------------ body
    def h1(self, text, numbered=True):
        if SPRINGER:
            if numbered:
                self.n_h1 += 1
                self.n_h2 = 0
                text = '%d  %s' % (self.n_h1, text)
            self.P('<w:pPr><w:keepNext/><w:spacing w:before="280" w:after="100"/><w:jc w:val="left"/></w:pPr>%s' % self.runs(text, size=24, bold=True))
            return
        if numbered:
            self.n_h1 += 1
            self.n_h2 = 0
            text = '%s. %s' % (ROMAN[self.n_h1], text)
        self.P('<w:pPr><w:keepNext/><w:spacing w:before="200" w:after="80"/><w:jc w:val="center"/></w:pPr>%s' % self.runs(text, smallcaps=True))

    def h2(self, text):
        self.n_h2 += 1
        if SPRINGER:
            self.P('<w:pPr><w:keepNext/><w:spacing w:before="200" w:after="80"/><w:jc w:val="left"/></w:pPr>%s'
                   % self.runs('%d.%d  %s' % (self.n_h1, self.n_h2, text), size=20, bold=True))
            return
        self.P('<w:pPr><w:keepNext/><w:spacing w:before="140" w:after="60"/><w:jc w:val="left"/></w:pPr>%s'
               % self.runs('%s. %s' % (chr(64 + self.n_h2), text), italic=True))

    def par(self, text, first=True, lead=None):
        ind = '<w:ind w:firstLine="202"/>' if first else ''
        head = self.runs(lead + ' ', italic=True) if lead else ''
        self.P('<w:pPr><w:spacing w:after="%d" w:line="%d" w:lineRule="auto"/>%s<w:jc w:val="both"/></w:pPr>%s%s'
               % (60 if SPRINGER else 0, LINE, ind, head, self.runs(text, count=True)))

    def bullets(self, items):
        for t in items:
            if not t:
                continue
            self.P('<w:pPr><w:tabs><w:tab w:val="left" w:pos="403"/></w:tabs><w:spacing w:after="0" w:line="' + str(LINE) + '" w:lineRule="auto"/>'
                   '<w:ind w:left="403" w:hanging="201"/><w:jc w:val="both"/></w:pPr>%s' % self.runs('•\t' + t, count=True))

    def figure(self, path, caption, width_in=3.4, wide=False):
        self.n_fig += 1
        if wide:
            self.begin_wide()
        if SPRINGER:
            width_in = min(6.2, width_in * 1.45 if not wide else width_in)
        self.doc.add_picture(path, width=Inches(width_in))
        p = self.body[len(self.body) - 2]
        ppr = parse_xml('<w:pPr %s><w:keepNext/><w:spacing w:before="120" w:after="40"/><w:jc w:val="center"/></w:pPr>' % NS)
        old = p.find(W + 'pPr')
        if old is not None:
            p.remove(old)
        p.insert(0, ppr)
        if SPRINGER:
            self.P('<w:pPr><w:spacing w:before="0" w:after="200"/><w:jc w:val="both"/></w:pPr>%s%s'
                   % (self.runs('Fig. %d ' % self.n_fig, size=18, bold=True), self.runs(caption.rstrip('.'), size=18)))
        else:
            self.P('<w:pPr><w:spacing w:before="0" w:after="140"/><w:jc w:val="both"/></w:pPr>%s'
                   % self.runs('Fig. %d.  %s' % (self.n_fig, caption), size=16))
        if wide:
            self.end_wide()
        return self.n_fig

    def next_appx(self, k=0):
        """Label of the appendix table that the next call with appendix=True (plus k) will get, for citing it before it is set."""
        return 'A%d' % (self.n_appx + 1 + k)

    def table(self, caption, header, rows, widths, width=None, size=16, left_cols=(0,), bold_rows=(), wide=False, note=None, appendix=False):
        if appendix:             # detail tables go to Appendix A; the body cites them by label and flush_appendix() sets them
            self.n_appx += 1
            label = 'A%d' % self.n_appx
            self.appx.append((label, (caption, header, rows, widths), dict(width=width, size=size, left_cols=left_cols,
                                                                           bold_rows=bold_rows, wide=wide, note=note)))
            return label
        self.n_tab += 1
        return self._table('%d' % self.n_tab, ROMAN[self.n_tab], caption, header, rows, widths, width, size, left_cols, bold_rows, wide, note)

    def flush_appendix(self):
        for label, a, kw in self.appx:
            self._table(label, label, *a, **kw)
        n, self.appx = len(self.appx), []
        return n

    def _table(self, num, num_ieee, caption, header, rows, widths, width=None, size=16, left_cols=(0,), bold_rows=(), wide=False, note=None):
        if wide:
            self.begin_wide()
        width = width or (TEXT_W if wide else COL_W)
        if SPRINGER:
            width = TEXT_W
            self.P('<w:pPr><w:keepNext/><w:spacing w:before="200" w:after="60"/><w:jc w:val="left"/></w:pPr>%s%s'
                   % (self.runs('Table %s ' % num, size=18, bold=True), self.runs(caption, size=18)))
        else:
            self.P('<w:pPr><w:keepNext/><w:spacing w:before="140" w:after="0"/><w:jc w:val="center"/></w:pPr>%s' % self.runs('TABLE %s' % num_ieee, size=16))
            self.P('<w:pPr><w:keepNext/><w:spacing w:before="0" w:after="60"/><w:jc w:val="center"/></w:pPr>%s' % self.runs(caption, size=16, smallcaps=True))
        tot = float(sum(widths))
        ws = [int(round(w * width / tot)) for w in widths]
        line = '<w:%s w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
        x = ('<w:tbl %s><w:tblPr><w:tblW w:w="%d" w:type="dxa"/><w:jc w:val="center"/><w:tblBorders>%s%s</w:tblBorders>'
             '<w:tblLayout w:type="fixed"/><w:tblCellMar><w:top w:w="15" w:type="dxa"/><w:left w:w="40" w:type="dxa"/>'
             '<w:bottom w:w="15" w:type="dxa"/><w:right w:w="40" w:type="dxa"/></w:tblCellMar></w:tblPr><w:tblGrid>%s</w:tblGrid>'
             % (NS, sum(ws), line % 'top', line % 'bottom', ''.join('<w:gridCol w:w="%d"/>' % w for w in ws)))

        if SPRINGER:
            marks = {'^{†}': '^{a}', '^{z}': '^{b}', '^{f}': '^{a}'}
            rows = [[str(c).replace('^{†}', marks['^{†}']).replace('^{z}', marks['^{z}']).replace('^{f}', marks['^{f}']) for c in r] for r in rows]
            if note:
                note = note.replace('†:', 'a:').replace('z:', 'b:').replace('f:', 'a:')

        def row(cells, is_header, bold, last):
            kn = '' if last else '<w:keepNext/>'
            r = '<w:tr><w:trPr><w:cantSplit/></w:trPr>'
            for ci, c in enumerate(cells):
                bd = '<w:tcBorders><w:bottom w:val="single" w:sz="4" w:space="0" w:color="000000"/></w:tcBorders>' if is_header else ''
                jc = 'left' if (ci in left_cols) else 'center'
                r += ('<w:tc><w:tcPr><w:tcW w:w="%d" w:type="dxa"/>%s<w:vAlign w:val="center"/></w:tcPr>'
                      '<w:p><w:pPr>%s<w:spacing w:before="0" w:after="0"/><w:jc w:val="%s"/></w:pPr>%s</w:p></w:tc>'
                      % (ws[ci], bd, kn, jc, self.runs(str(c), size=size, bold=(is_header or bold))))
            return r + '</w:tr>'

        x += row(header, True, False, False)
        for ri, cells in enumerate(rows):
            x += row(cells, False, ri in bold_rows, ri == len(rows) - 1 and not note)
        x += '</w:tbl>'
        self.add(parse_xml(x))
        if note:
            self.P('<w:pPr><w:spacing w:before="30" w:after="140"/><w:jc w:val="both"/></w:pPr>%s' % self.runs(note, size=14))
        else:
            self.P('<w:pPr><w:spacing w:after="0" w:line="140" w:lineRule="exact"/></w:pPr>')
        if wide:
            self.end_wide()
        return num

    def equation(self, omml):
        self.n_eq += 1
        wn = 500
        wm = COL_W - wn
        x = ('<w:tbl %s><w:tblPr><w:tblW w:w="%d" w:type="dxa"/><w:jc w:val="center"/><w:tblLayout w:type="fixed"/>'
             '<w:tblCellMar><w:left w:w="0" w:type="dxa"/><w:right w:w="0" w:type="dxa"/></w:tblCellMar></w:tblPr>'
             '<w:tblGrid><w:gridCol w:w="%d"/><w:gridCol w:w="%d"/></w:tblGrid><w:tr><w:trPr><w:cantSplit/></w:trPr>' % (NS, COL_W, wm, wn))
        x += ('<w:tc><w:tcPr><w:tcW w:w="%d" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>'
              '<w:p><w:pPr><w:spacing w:before="60" w:after="60"/><w:jc w:val="center"/></w:pPr>'
              '<m:oMathPara><m:oMathParaPr><m:jc m:val="center"/></m:oMathParaPr><m:oMath>%s</m:oMath></m:oMathPara></w:p></w:tc>' % (wm, omml))
        x += ('<w:tc><w:tcPr><w:tcW w:w="%d" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>'
              '<w:p><w:pPr><w:spacing w:after="0"/><w:jc w:val="right"/></w:pPr>%s</w:p></w:tc>' % (wn, self.runs('(%d)' % self.n_eq)))
        x += '</w:tr></w:tbl>'
        self.add(parse_xml(x))
        return self.n_eq

    def begin_wide(self):
        if SPRINGER:
            return
        self.P('<w:pPr><w:spacing w:after="0" w:line="20" w:lineRule="exact"/>%s</w:pPr>' % sect_pr(2))

    def end_wide(self):
        if SPRINGER:
            return
        self.P('<w:pPr><w:spacing w:after="0" w:line="20" w:lineRule="exact"/>%s</w:pPr>' % sect_pr(1))

    def references(self):
        self.h1('References', numbered=False)
        for n, key in enumerate(self.order, 1):
            ppr = ('<w:pPr><w:tabs><w:tab w:val="left" w:pos="%d"/></w:tabs><w:spacing w:after="%d"/><w:ind w:left="%d" w:hanging="%d"/>'
                   '<w:jc w:val="both"/></w:pPr>' % ((440, 40, 440, 440) if SPRINGER else (360, 0, 360, 360)))
            if SPRINGER:
                from springer_refs import convert
                self.P(ppr + self.runs('%d.\t%s' % (n, convert(self.refs[key])), size=18))
            else:
                self.P(ppr + self.runs('[%d]\t%s' % (n, self.refs[key]), size=16))

    def save(self, path):
        if SPRINGER:          # page numbers in the footer (automatic page numbering, as the journal asks)
            ft = self.doc.sections[-1].footer
            fp = ft.paragraphs[0]
            fp._p.append(parse_xml('<w:pPr %s><w:jc w:val="center"/></w:pPr>' % NS))
            fp._p.append(parse_xml('<w:fldSimple %s w:instr=" PAGE "><w:r><w:t>1</w:t></w:r></w:fldSimple>' % NS))
        unused = [k for k in self.refs if k not in self.order]
        self.doc.save(path)
        return unused
