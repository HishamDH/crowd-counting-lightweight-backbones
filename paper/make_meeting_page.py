"""One Arabic page for the meeting with the course instructor: what was done, the instructor's remarks, what is left.

Usage: python make_meeting_page.py
Numbers are read from ../results/summary.json. Writes MEETING_PAGE_AR.docx and .pdf in the project folder and a PNG for checking.
"""
import glob
import json
import os
import re

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PROJECT = os.path.dirname(ROOT)
OUT = os.path.join(PROJECT, 'MEETING_PAGE_AR.docx')
CORE = ['mnv2', 'mnv3', 'effb0', 'mnv4', 'mvit_xs', 'mvit_s', 'evit_b1', 'fastvit']
FONT = 'Sakkal Majalla'
NAVY = RGBColor(0x1F, 0x3A, 0x5F)


def rtl(par):
    """Right-to-left paragraph (paragraph property only; the runs keep their own direction so that Latin text is not reversed)."""
    ppr = par._p.get_or_add_pPr()
    ppr.append(OxmlElement('w:bidi'))
    par.alignment = WD_ALIGN_PARAGRAPH.LEFT          # with w:bidi, "left" is the start side, i.e. the right edge
    par.paragraph_format.space_after = Pt(0)
    par.paragraph_format.space_before = Pt(0)
    par.paragraph_format.line_spacing = 0.92
    return par


LATIN = re.compile(r'[A-Za-z][A-Za-z0-9 ./+\-_]*[A-Za-z0-9+][?!]*|[A-Za-z][?!]*')


def run(par, text, size=12, bold=False, color=None):
    """Add text as a sequence of runs: Arabic stretches are right-to-left runs, Latin names are left-to-right runs.

    Word orders the neutral characters of a run by the direction of the run, so one run for a mixed sentence comes out scrambled,
    and one right-to-left run would reverse the word order of a Latin name of several words.
    """
    pos, parts = 0, []
    for m in LATIN.finditer(text):
        if m.start() > pos:
            parts.append((text[pos:m.start()], True))
        parts.append((m.group(0), False))
        pos = m.end()
    if pos < len(text):
        parts.append((text[pos:], True))
    for chunk, is_rtl in parts:
        r = par.add_run(chunk)
        rpr = r._r.get_or_add_rPr()          # children in the order of the schema: rFonts, b, bCs, color, sz, szCs, rtl
        f = OxmlElement('w:rFonts')
        for a in ('w:ascii', 'w:hAnsi', 'w:cs'):
            f.set(qn(a), FONT)
        rpr.append(f)
        if bold:
            rpr.append(OxmlElement('w:b'))
            rpr.append(OxmlElement('w:bCs'))
        if color is not None:
            c = OxmlElement('w:color')
            c.set(qn('w:val'), '%02X%02X%02X' % (color[0], color[1], color[2]))
            rpr.append(c)
        for tag in ('w:sz', 'w:szCs'):
            e = OxmlElement(tag)
            e.set(qn('w:val'), str(int(size * 2)))
            rpr.append(e)
        if is_rtl:
            rpr.append(OxmlElement('w:rtl'))


def main():
    S = json.load(open(os.path.join(ROOT, 'results', 'summary.json')))
    M, G, CH = S['main'], S['lr_grid'], S['lr_choice']
    nm = {k: v['name'] for k, v in S['models'].items()}
    A = M['sha']
    assert all(k in A for k in CORE)
    best, worst = min(CORE, key=lambda k: A[k]['mae']['mean']), max(CORE, key=lambda k: A[k]['mae']['mean'])
    n_seed = min(A[k]['n_seeds'] for k in CORE)
    rng = []
    for k in CORE:
        ok = [v['test_mae'] for v in G['sha'][k].values() if not v['diverged'] and not v.get('collapsed')]
        rng.append(max(ok) - min(ok))
    span = A[worst]['mae']['mean'] - A[best]['mae']['mean']
    grid_b = sum(len(G.get('shb', {}).get(k, {})) for k in CORE)
    n_grid_a = sum(len(G['sha'][k]) for k in CORE)
    b_done = 'shb' in CH
    d = docx.Document()
    sec = d.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(1.7)
    sec.top_margin = sec.bottom_margin = Cm(1.0)

    def head(text):
        p = rtl(d.add_paragraph())
        p.paragraph_format.space_before = Pt(3)
        run(p, text, size=13.5, bold=True, color=NAVY)

    def bullet(text, lead=None):
        p = rtl(d.add_paragraph())
        p.paragraph_format.right_indent = Cm(0)
        run(p, '•  ', size=11.5, bold=True, color=NAVY)
        if lead:
            run(p, lead + ' ', size=11.5, bold=True)
        run(p, text, size=11.5)

    p = rtl(d.add_paragraph())
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run(p, 'ملخص تقدّم العمل: تقدير كثافة الحشود بنماذج تعلّم عميق خفيفة', size=16, bold=True, color=NAVY)
    p = rtl(d.add_paragraph())
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run(p, 'عبدالله أحمد العوفي (4714396)  |  لاجتماع المشرف، 18 نوفمبر 2026  |  تسليم أولي', size=10.5)

    head('1. ما الذي تغيّر منذ التقرير الأولي')
    bullet('التقرير الأولي كان مقترحاً بلا تجارب. العمل الآن دراسة تجريبية فعلية على بيانات عامة، تُكتب كورقة بقالب IEEE.')
    bullet('أيّ هيكل خفيف جاهز (backbone) نضعه تحت نموذج العدّ، وهل يبقى ترتيب الهياكل صحيحاً عند تغيير مجموعة البيانات، وتشويه الصور، والتشغيل على معالج عادي؟',
           lead='سؤال البحث:')

    head('2. ما نُفّذ')
    bullet('8 هياكل خفيفة (MobileNetV2/V3/V4، EfficientNet-B0، MobileViT-XS/S، EfficientViT-B1، FastViT-T8) تحت مفكّك واحد وخسارة واحدة وميزانية تدريب واحدة، و VGG-19 مرجعاً ثقيلاً.',
           lead='التصميم:')
    bullet('ShanghaiTech A و B للتدريب والاختبار؛ UCF-QNRF و JHU-CROWD++ و UCF_CC_50 و Mall وإطارات من فيديوهات الحج HAJJv2 للاختبار فقط.', lead='البيانات (7 مجموعات عامة):')
    bullet('%d تشغيلاً كاملاً لاختيار معدل التعلم على الجزء A، والبذرة الأولى للهياكل الثمانية و VGG-19 على الجزء A مع اختباراتها الأربعة '
           '(مجموعة الاختبار، مجموعات أخرى دون تكييف، 9 تشويهات × 3 شدّات، التشغيل على المعالج).%s'
           % (n_grid_a, '' if b_done else ' على الجزء B: %d تشغيلاً من 48 في شبكة معدل التعلم.' % grid_b), lead='تجارب مكتملة:')
    bullet('بروتوكول مكتوب قبل أول تشغيل وكل تغيير فيه مؤرَّخ بسببه؛ مجموعة الاختبار لا تدخل في أي اختيار؛ سكربت مستقل يعيد حساب الأرقام؛ المراجع مطابَقة مع Crossref و arXiv.',
           lead='الضبط العلمي:')
    bullet('مسودة ورقة (10 صفحات، 8 جداول) ومسودة 15 شريحة، تُملأ أرقامهما آلياً من ملف النتائج.', lead='الكتابة:')

    # Source of this table: RESPONSE_TO_SUPERVISOR_COMMENTS_2026_11_15.txt in the folder of the preliminary report (eleven comments).
    head('3. تعليقات المشرف الأحد عشر: عولجت كلها في التقرير الأولي المعدَّل (15 نوفمبر، 42 صفحة)')
    rows = [
        ('«أين المراجع؟» (المقدمة) و«references» (صياغة المشكلة)', 'مرجع لكل جملة وقائعية؛ أعيدت صياغة الجمل التي لا مصدر لها'),
        ('«غير دقيق وأين المرجع» (الفجوة البحثية)', 'أعداد دقيقة من جدول الدراسات بدل «أغلب»، ومراجع لحدود الكشف في الحشود الكثيفة'),
        ('«أضف قائمة المجموعات وقارنها»', 'قسم جديد 2.4 وجدولان: مجموعات الدراسات، ومقارنة المجموعات المعيارية'),
        ('«لماذا هذه المجموعات؟»', 'فقرة بأسباب الاختيار وأسباب استبعاد البدائل'),
        ('«أضف كيف ستُنفَّذ» (المعالجة المسبقة)', 'إجراء من سبع خطوات، بأداة كل خطوة وقيمتها'),
        ('«ما هي الخصائص (features)؟»', 'فقرة تعرّف الخصائص وخرائطها وأحجامها'),
        ('«لماذا هذه وهل تكفي؟» (MAE و RMSE)', 'تبرير وثلاثة حدود، وأضيف NAE و GAME والخطأ حسب الكثافة وتكرار التشغيل'),
        ('«use all or some and why???» (الهياكل)', 'فقرة: تُستعمل كلها ولماذا، مع احتمال استبدال EfficientFormer'),
        ('تعليقان معناهما غير واضح: جملة «testing strategy» و«Are you sure??»', 'أضيف جدول حالات الاختبار T1 إلى T9 وتوضيح في أول قسم التصميم؛ يُسأل المشرف عن قصده'),
    ]
    t = d.add_table(rows=len(rows) + 1, cols=2)
    t.style = 'Table Grid'
    tpr = t._tbl.tblPr
    tpr.append(OxmlElement('w:bidiVisual'))
    for i, (a, b) in enumerate([('الملاحظة', 'ما فُعل')] + rows):
        for j, text in enumerate((a, b)):
            c = t.cell(i, j)
            c.width = Cm(6.6 if j == 0 else 11.0)
            cp = rtl(c.paragraphs[0])
            run(cp, text, size=10.3, bold=(i == 0))
    p = rtl(d.add_paragraph())
    p.paragraph_format.space_before = Pt(2)
    run(p, 'ملاحظة: ', size=11, bold=True)
    run(p, 'هذا تسليم أولي. الردّ المفصّل على كل تعليق في ملف مرافق للتقرير، والملاحظات نفسها طُبّقت أيضاً في مسودة الورقة. التجارب تُضاف بعد اكتمالها.', size=11)

    head('4. نتائج أولية (%s، قد تتغيّر)' % ('بذرة واحدة من ثلاث' if n_seed == 1 else '%d بذور' % n_seed))
    bullet('متوسط الخطأ المطلق MAE للهياكل الثمانية بين %.1f (%s) و%.1f (%s)، و VGG-19 في الإطار نفسه %s.'
           % (A[best]['mae']['mean'], nm[best], A[worst]['mae']['mean'], nm[worst],
              ('%.1f' % A['vgg19']['mae']['mean']) if 'vgg19' in A else 'لم يكتمل'), lead='على الجزء A:')
    bullet('تغيير معدل التعلم وحده يحرّك خطأ الهيكل الواحد بما يصل إلى %.1f شخصاً، مقابل %.1f بين أفضل هيكل وأسوئها: مقارنة الهياكل بمعدل واحد غير مضبوط مضلِّلة.'
           % (max(rng), span))
    bullet('ترتيب الهياكل على مجموعة التدريب لا ينتقل إلى المجموعات الأخرى، ومعدلات التعلم المختارة على الجزء A فشلت في 3 من 7 هياكل على الجزء B، فصار المعدل يُختار لكل مجموعة على حدة.')

    head('5. المتبقي والموعد المتوقع')
    bullet('إكمال شبكة معدل التعلم على الجزء B، ثم البذرتان الثانية والثالثة لكل الهياكل، ثم قياسات المعالج (ONNX و 8 بت) وتحليلا الحساسية.', lead='تجارب:')
    bullet('الملخّص، الخاتمة والمحدّدات، شريحة الخلاصة، ثم المراجعة النهائية.', lead='كتابة:')
    bullet('أُوقف العمل على الحاسوب المحمول (ذاكرة GPU 4 غيغابايت) يوم 18 نوفمبر، وتُنفَّذ التجارب كاملة على جهاز أسرع (RTX 5080، 16 غيغابايت)؛ يُحدَّد الموعد بعد قياس السرعة عليه.',
           lead='الموعد:')

    head('6. نقاط نحتاج رأي المشرف فيها')
    bullet('ما المقصود بالتعليقين غير الواضحين (جملة «testing strategy» على جدول إعدادات التدريب، و«Are you sure??» على عنوان System Design)؟')
    bullet('فروق التنفيذ عن خطة التقرير: 8 هياكل بدل 6 و EfficientFormer استُبعد (لا يقبل صوراً بغير 224×224)؛ خسارة بايزية على نقاط الرؤوس بدل خرائط كثافة بنواة؛ مقياس GAME لم يُحسب بعد؛ '
           'والقياس على معالج الحاسوب لعدم توفر لوحة مدمجة. هل تُقبل هذه الفروق أم يُلتزم بنص الخطة؟')
    bullet('الورقة دراسة مقارنة مضبوطة وليست نموذجاً جديداً، وأخطاؤها أعلى من أفضل المنشور لصغر ميزانية التدريب. هل هذا الاتجاه مناسب للنشر، وأين (مجلة أم مؤتمر)؟')
    bullet('قائمة المؤلفين وترتيبها، وسياسة المقرر والمجلة في الإفصاح عن استعمال أدوات الذكاء الاصطناعي في إعداد الشيفرة والنص.')

    cp = d.core_properties
    cp.title, cp.author, cp.last_modified_by, cp.comments = 'ملخص تقدّم العمل', 'Abdullah Ahmed Aloufi', 'Abdullah Ahmed Aloufi', ''
    d.save(OUT)
    print('saved', OUT)
    import win32com.client as win32
    app = win32.DispatchEx('Word.Application')
    try:
        doc = app.Documents.Open(OUT, ReadOnly=True)
        pages = doc.ComputeStatistics(2)
        doc.SaveAs(OUT[:-5] + '.pdf', FileFormat=17)
        doc.Close(False)
    finally:
        app.Quit()
    print('pages', pages)
    assert pages == 1, 'the meeting page must fit on one page'
    import fitz
    for f in glob.glob(os.path.join(HERE, '_render', 'meeting*.png')):
        os.remove(f)
    for i, page in enumerate(fitz.open(OUT[:-5] + '.pdf'), 1):
        page.get_pixmap(dpi=110).save(os.path.join(HERE, '_render', 'meeting%02d.png' % i))


if __name__ == '__main__':
    main()
