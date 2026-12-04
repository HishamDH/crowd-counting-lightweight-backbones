"""Title page with declarations and a cover letter for Pattern Analysis and Applications (Springer), as Word files.

The journal asks for the declarations (funding, competing interests, ethics, consent, data and code availability, author
contributions) on a title page separate from the manuscript, and for a cover letter. Items that only the authors can state are
left as clearly marked placeholders in square brackets; NOTES_FOR_TEAM_AR.md lists them.
Usage: python make_submission_docs.py
"""
import os

import docx
from docx.shared import Pt

from build_paper import AUTHORS, ROOT, TITLE

JOURNAL = 'Pattern Analysis and Applications'


def doc_base():
    d = docx.Document()
    st = d.styles['Normal']
    st.font.name = 'Times New Roman'
    st.font.size = Pt(11)
    return d


def para(d, text, bold=False, italic=False, size=None, after=6):
    p = d.add_paragraph()
    r = p.add_run(text)
    r.bold, r.italic = bold, italic
    if size:
        r.font.size = Pt(size)
    p.paragraph_format.space_after = Pt(after)
    return p


def title_page():
    d = doc_base()
    para(d, TITLE, bold=True, size=15, after=12)
    for i, a in enumerate(AUTHORS, 1):
        para(d, '%s (%d)' % (a['name'], i), bold=True, after=0)
    for i, a in enumerate(AUTHORS, 1):
        para(d, '(%d) %s' % (i, ', '.join(a['affil'])), after=0)
    para(d, '')
    para(d, 'Corresponding author: [to be confirmed by the authors] – e-mail: [address]', after=0)
    para(d, 'E-mail addresses: ' + '; '.join('%s: %s' % (a['name'], a['email']) for a in AUTHORS), after=0)
    para(d, 'ORCID: [16-digit ORCID of each author, if available]', after=12)
    para(d, 'Statements and Declarations', bold=True, size=13, after=6)
    items = [
        ('Funding', '[To be completed by the authors, e.g. "No funding was received for conducting this study."]'),
        ('Competing interests', '[To be completed by the authors, e.g. "The authors have no competing interests to declare that are '
                                'relevant to the content of this article."]'),
        ('Ethics approval', 'Not applicable. The study uses only public image datasets released by their authors for research, under '
                            'their terms of use; no new images of people were collected and no person is identified.'),
        ('Consent to participate and to publish', 'Not applicable.'),
        ('Data availability', 'All datasets analyzed in this study are public: ShanghaiTech Parts A and B, UCF-QNRF, JHU-CROWD++, '
                              'UCF_CC_50, the Mall dataset and the HAJJv2 videos with the per-second totals published by AlYabis et al.; '
                              'the corresponding references are given in the manuscript.'),
        ('Code availability', 'The code, the dated protocol, the per-image predictions of every run and the verification script are '
                              'available at https://github.com/HishamDH/crowd-counting-lightweight-backbones.'),
        ('Author contributions', '[To be completed by the authors, e.g. with the CRediT taxonomy: Conceptualization; Methodology; '
                                 'Software; Formal analysis; Writing – original draft; Writing – review and editing; Supervision.]'),
        ('Use of AI tools', 'An AI assistant (Claude, Anthropic) helped to write the experiment code, the analysis scripts and the first '
                            'draft of the text under the direction of the authors; it also proposed changes to the protocol, which the '
                            'authors approved, and separate instances of it reviewed drafts. This is documented in Section 3.10 of the '
                            'manuscript. The authors take full responsibility for the content.'),
    ]
    for head, text in items:
        p = d.add_paragraph()
        r = p.add_run(head + ': ')
        r.bold = True
        p.add_run(text)
        p.paragraph_format.space_after = Pt(6)
    cp = d.core_properties
    cp.title, cp.author, cp.last_modified_by = TITLE + ' – title page', '; '.join(a['name'] for a in AUTHORS), AUTHORS[0]['name']
    cp.comments = cp.subject = cp.keywords = cp.category = ''
    out = os.path.join(ROOT, 'Title_Page_and_Declarations_PAA.docx')
    d.save(out)
    return out


def cover_letter():
    d = doc_base()
    para(d, '[Date]', after=12)
    para(d, 'The Editor-in-Chief', after=0)
    para(d, JOURNAL, after=12)
    para(d, 'Dear Editor,', after=10)
    body = [
        'We submit the manuscript "%s" for consideration as an original research article in %s.' % (TITLE, JOURNAL),
        'Compact crowd counters are often built by placing a standard lightweight pretrained backbone under a new head, yet published '
        'comparisons change the backbone together with the head, the training recipe and the hardware, and are made on benchmarks '
        'without a validation split. Our study holds the decoder, the loss and the budget fixed and varies only the backbone and its '
        'learning rate: eight pretrained lightweight backbones, five seeds each, on both parts of ShanghaiTech, with the learning rate '
        'chosen on held-out training images, no checkpoint or learning rate chosen on the test set, paired tests on the same images and a '
        'bootstrap that resamples both images and trained models, and further tests on the other part and five other datasets, on nine '
        'image corruptions and, for the first-seed models, on a CPU after export and 8-bit quantization.',
        'Beyond the comparison itself, the manuscript reports a failure mode that standard reporting hides: 4 of the 40 runs on '
        'ShanghaiTech Part B finish training with a normal loss but give test errors 2.0 to 27.5 times the median over the five seeds of '
        'their backbone. Re-scored with per-image normalization statistics in the backbone, these runs score within or below the range of '
        'the other seeds of their backbone under the same treatment, while re-estimated batch-normalization statistics bring only two of '
        'them below the failure threshold. Their validation error flags all four before any test, and 1,000 further training steps with '
        'the normalization layers in test mode bring all four below the threshold, whereas the same steps in training mode repair one; '
        'applied unchanged, the same phase also repairs the four failures of this kind among 91 runs it was not tuned on. This gives anyone '
        'who deploys such a counter a practical check and repair. We also measure how much the learning rate and a checkpoint chosen on '
        'the test set move the reported error.',
        'We consider Pattern Analysis and Applications a suitable venue because the contribution is methodological: how far an '
        'empirical comparison of pattern-recognition models can be trusted, and which practices make it trustworthy. The closest recent '
        'work, the CrowdCC benchmark, evaluates published counters trained with their own recipes; our study holds everything but the '
        'backbone fixed, repeats every run over five seeds and adds transfer between datasets and CPU deployment.',
        'The protocol of the study was written before the first run and amended during it; every change is dated with its reason and '
        'reported in the manuscript, and an independent script recomputes every reported number from the stored predictions. The manuscript has not been published and is not under '
        'consideration elsewhere, and all authors have approved its submission. [The authors may suggest reviewers here.]',
        'Thank you for considering our work.',
    ]
    for t in body:
        para(d, t, after=10)
    para(d, 'Sincerely,', after=0)
    para(d, '[Name of the corresponding author], on behalf of all authors', after=0)
    cp = d.core_properties
    cp.title, cp.author, cp.last_modified_by = 'Cover letter', '; '.join(a['name'] for a in AUTHORS), AUTHORS[0]['name']
    cp.comments = cp.subject = cp.keywords = cp.category = ''
    out = os.path.join(ROOT, 'Cover_Letter_PAA.docx')
    d.save(out)
    return out


if __name__ == '__main__':
    print('written', title_page())
    print('written', cover_letter())
