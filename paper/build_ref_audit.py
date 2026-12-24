"""Reference check of the conference paper (asked for by the instructor, 2026-12-24): one row per reference with its status, link,
the statement it supports and what was checked. Statuses and evidence were read on 2026-12-24 from Crossref, arXiv, OpenAlex and the
sources themselves. Usage: python build_ref_audit.py -> ../../7_CONFERENCE_IntelliSecAI2027/Reference_Check.docx"""
import os, re, docx
from docx.enum.section import WD_ORIENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
P = [p.text for p in docx.Document(os.path.join(ROOT, 'Crowd_Density_IntelliSecAI2027_with_supervisor.docx')).paragraphs]
k = [i for i, t in enumerate(P) if t.strip().lower() == 'references'][0]
REF = [t.split('\t', 1)[1] for t in P[k + 1:] if t.strip()]
J, C, X, W = 'Peer-reviewed journal', 'Peer-reviewed conference', 'Preprint', 'Not a paper'
A, F, I = 'Abstract', 'Full text', 'Record only'   # what was read
# title fragment -> (status, statement in the paper, what was read, evidence)
E = [
 ('A survey of recent advances', J, 'Counting supports public safety and urban planning', A, 'Abstract lists public safety and urban planning as applications'),
 ('A survey of deep learning methods', J, 'Same statement', A, 'Abstract names urban planning and public safety'),
 ('Hajj statistics publication', W + ' (official statistics)', '1,673,230 pilgrims in 2025', 'Document', 'Total read in the document itself: 1,673,230'),
 ('Dynamics of crowd disasters', J, 'Mina 2006: sudden transitions to turbulent flow', A, 'Abstract reports two sudden transitions, the second to turbulent flow'),
 ('Digital revolution', J, 'Computer vision is among the Hajj technologies', A, 'Abstract lists Computer Vision'),
 ('Learning to count objects', C, 'Density-map counting from dot annotations', A, 'NeurIPS page opened; the paper that introduced the approach'),
 ('multi-column convolutional', C, 'Multi-column network; ShanghaiTech dataset', I, 'Record matches; image and head totals agree with our own count of the data'),
 ('CSRNet', C, 'Dilated network', A, 'Abstract: dilated CNN back-end'),
 ('Bayesian loss', C, 'Training loss; counter on VGG-19', F, 'Trained with VGG-19; point supervision without a density map'),
 ('Very deep convolutional', C, 'VGG-19', A, 'Abstract: 16 to 19 weight layers'),
 ('Edge computing: Vision', J, 'Edge processing for response time, bandwidth, privacy', A, 'Abstract names all three'),
 ('Edge intelligence', J, 'Same statement', A, 'Survey of AI at the network edge; the three reasons themselves are in [11]'),
 ('MobileCount', J, 'Compact counter for real-time use', I, 'Stated in the title; no abstract was accessible'),
 ('LCDnet', J, 'Compact counter for real-time use', A, 'Abstract: real-time video surveillance on edge devices'),
 ('lightweight feature fusion', X, 'Two backbones, one error per model, own head, T400 GPU', F, 'MobileNetV3 and MobileViT; no seeds or spread reported'),
 ('simplified model structure', J, 'Backbone replaced by three networks on Part A', F + ' (arXiv version)', 'MobileNet-v3, ConvNeXt-Tiny, Swin-Small on SHA; no spread reported'),
 ('ZIP: Scalable', J, 'Three sizes of MobileNetV4; speed on other hardware', F + ' (arXiv version)', 'Pico, Nano, Tiny on MobileNetV4; published in IEEE TIP in 2026'),
 ('Framework: An open-source', X + ' (technical report) and code', 'The code validates on the test set', 'Code README', 'README: "the validation is directly on the test set"'),
 ('Leakage and the', J, 'Leakage led to overoptimistic conclusions in other fields', A, 'Abstract: 17 fields, 294 papers'),
 ('Accounting for variance', C, 'Initialization and data sampling affect results markedly', A, 'Stated in the abstract'),
 ('Show your work', C, 'Best model can change with the tuning computation', A, 'Stated in the abstract'),
 ('Distribution matching', C, 'Distribution matching loss', A, 'Abstract matches'),
 ('Scale aggregation', C, 'Compact counter', 'Summary', 'Reports fewer parameters'),
 ('structured knowledge transfer', C, 'Distilled students', A, 'Teacher to lightweight student'),
 ('CrowdCC', 'Peer-reviewed conference (accepted, WACV 2027); read on arXiv', '26 counters, corruptions, TensorRT, own recipes', F, 'All four points found in the text'),
 ('Crowd density estimation using', J + ' (open review, 3 approvals)', 'Images cannot be released', F, 'Data statement: underlying data cannot be disclosed'),
 ('Hybrid classifiers', J, 'HAJJv2 videos', A, 'Abstract introduces HAJJv2'),
 ('HAJJv2-CrowdCount', X, 'Per-second totals and zero-shot baselines', F, '167 test frames in the paper; the 216 training counts are in its repository'),
 ('Batch normalization', C, 'Batch statistics in training, stored at test time', A, 'The paper that introduced the method'),
 ('Group normalization', C, 'Error of batch normalization grows with small batches', A, 'Stated in the abstract'),
 ('Composition loss', C, 'UCF-QNRF dataset', A, 'The paper that introduced the dataset'),
 ('JHU-CROWD++', J, 'JHU-CROWD++ dataset', A, 'Abstract: 4,372 images'),
 ('Multi-source multi-scale', C, 'UCF_CC_50 dataset', I, 'Record matches; 50 images in our copy'),
 ('Feature mining', C, 'Mall dataset', 'Summary', 'Record matches; 2,000 frames in our copy'),
 ('Feature pyramid', C, 'Coarse-to-fine fusion', A, 'Top-down path with lateral connections'),
 ('MobileNetV2', C, 'Backbone; inverted residuals', A, 'Stated in the abstract'),
 ('Searching for MobileNetV3', C, 'Backbone; architecture search', A, 'Stated in the abstract'),
 ('EfficientNet', C, 'Backbone; compound scaling', A, 'Stated in the abstract'),
 ('MobileNetV4', C, 'Backbone; architecture search', A, 'Stated in the abstract'),
 ('MobileViT', C, 'Backbone; attention', A, 'Abstract matches; attention found in the code'),
 ('EfficientViT', C, 'Backbone; attention', A, 'Linear attention in the abstract and the code'),
 ('FastViT', C, 'Backbone; convolutional token mixing', A + ' and code', 'The T8 variant uses RepMixer in all four stages, without attention'),
 ('PyTorch image models', W + ' (software)', 'Source of the weights', 'Repository', 'Link opens'),
 ('ImageNet: A large', C, 'Pretraining data', I, 'Record matches'),
 ('EfficientFormer', C, 'Excluded backbone', A, 'Record matches; the exclusion is our own test of the timm code'),
 ('Decoupled weight', C, 'AdamW', A, 'The paper that introduced the method'),
 ('PyTorch: An', C, 'Software used', A, 'Abstract matches'),
 ('Benchmarking neural', C, 'Corruptions at graded severities', A, 'ImageNet-C benchmark'),
 ('ONNX Runtime', W + ' (software)', 'Software used', 'Website', 'Link opens'),
 ('Quantization and training', C, '8-bit integer inference', A, 'Stated in the abstract'),
 ('Individual comparisons', J, 'Wilcoxon signed-rank test', I, 'Record matches; original paper of the test'),
 ('sequentially rejective', J, 'Holm correction', I, 'No DOI; found in OpenAlex; original paper of the method'),
 ('Bootstrap methods', J, 'Bootstrap', I, 'Record matches; original paper of the method'),
 ('Crowd counting with lightweight', W + ' (our code and results)', 'Code and predictions are public', 'Repository', 'Link opens'),
]
assert len(E) == len(REF) == 54
for (frag, *_), r in zip(E, REF): assert frag.lower() in r.lower(), (frag, r[:90])
def link(r):
    m = re.search(r'doi: (\S+?)\.?$', r)
    if m: return 'https://doi.org/' + m.group(1)
    m = re.search(r'(?:Available|Code): (\S+)', r)
    if m: return m.group(1)
    m = re.search(r'arXiv:(\d{4}\.\d{4,5})', r)
    return 'https://arxiv.org/abs/' + m.group(1) if m else '–'
def title(r): return re.search(r'"(.+?),"', r).group(1)
d = docx.Document(); s = d.sections[0]; s.orientation = WD_ORIENT.LANDSCAPE; s.page_width, s.page_height = Cm(29.7), Cm(21)
for a in ('left_margin', 'right_margin', 'top_margin', 'bottom_margin'): setattr(s, a, Cm(1.3))
d.styles['Normal'].font.name = 'Calibri'; d.styles['Normal'].font.size = Pt(8.5)
h = d.add_heading('Reference Check', 1)
d.add_paragraph('Paper: Which Lightweight Backbone Should Count the Crowd? A Controlled Comparison for Edge Deployment. Checked on 24 December 2026.')
n = lambda f: sum(1 for e in E if f(e[1]))
cnt = (n(lambda t: t.startswith('Peer')), n(lambda t: t.startswith('Preprint')), n(lambda t: t.startswith('Not')))
assert sum(cnt) == 54
d.add_paragraph('All 54 references exist. %d are peer reviewed, %d are preprints and %d are not papers (statistics, software, our repository). "Read" says how '
                'much of the source was read for this check: the full text, the abstract, or only the bibliographic record.' % cnt)
print(cnt)
T = d.add_table(rows=1, cols=6); T.style = 'Table Grid'; T.autofit = False
WD = [1.2, 7.0, 4.0, 5.2, 2.4, 7.2]
def fill(cells, vals, bold=False, color=None):
    for c, v, w in zip(cells, vals, WD):
        c.width = Cm(w); p = c.paragraphs[0]; p.paragraph_format.space_after = Pt(0); r = p.add_run(v); r.bold = bold; r.font.size = Pt(8)
        if color:
            sh = OxmlElement('w:shd'); sh.set(qn('w:val'), 'clear'); sh.set(qn('w:fill'), color); c._tc.get_or_add_tcPr().append(sh)
fill(T.rows[0].cells, ['No.', 'Reference and link', 'Status', 'Statement in the paper', 'Read', 'What was found'], True, 'D9E2F3')
tp = T.rows[0]._tr.get_or_add_trPr(); x = OxmlElement('w:tblHeader'); x.set(qn('w:val'), 'true'); tp.append(x)
for i, (e, r) in enumerate(zip(E, REF), 1):
    row = T.add_row(); cs = OxmlElement('w:cantSplit'); row._tr.get_or_add_trPr().append(cs)
    fill(row.cells, ['[%d]' % i, title(r) + '\n' + link(r), e[1], e[2], e[3], e[4]], False, 'FFF2CC' if e[1].startswith('Preprint') else None)
out = os.path.join(os.path.dirname(ROOT), '7_CONFERENCE_IntelliSecAI2027', 'Reference_Check.docx'); d.save(out); print(out)
