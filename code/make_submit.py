"""Copy the finished paper and slides to 1_SUBMIT and rebuild the code-and-results archive in 2_CODE_IF_REQUESTED.

The archive holds the code, the builders, the result files (per-image predictions included), the figures and the logs.
It leaves out the checkpoints, the exported ONNX files, the datasets, the downloaded weights and the rendered page images.
"""
import os
import shutil
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PROJECT = os.path.dirname(ROOT)
SUBMIT = os.path.join(PROJECT, '1_SUBMIT')
CODE = os.path.join(PROJECT, '2_CODE_IF_REQUESTED')
FILES = ['Crowd_Density_Paper_PAA.docx', 'Crowd_Density_Paper_PAA.pdf', 'Title_Page_and_Declarations_PAA.docx', 'Cover_Letter_PAA.docx',
         'Crowd_Density_Paper.docx', 'Crowd_Density_Paper.pdf']
# the animated presentation (slides/v2/build_deck_v2.py), English and Arabic, with the speech and the motion previews
PRESENTATION = ['Crowd_Density_Presentation_EN.pptx', 'Crowd_Density_Presentation_EN.pdf', 'Crowd_Density_Presentation_AR.pptx',
                'Crowd_Density_Presentation_AR.pdf', 'SPEECH_EN_AR.md', 'ANIMATION_PREVIEW_EN.mp4', 'ANIMATION_PREVIEW_AR.mp4']
# the _PAA files are the manuscript for Pattern Analysis and Applications (Springer layout); the other paper files keep the IEEE layout

os.makedirs(SUBMIT, exist_ok=True)
os.makedirs(CODE, exist_ok=True)
for f in FILES:
    shutil.copy2(os.path.join(ROOT, f), os.path.join(SUBMIT, f))
    print('copied', f, os.path.getsize(os.path.join(SUBMIT, f)))
os.makedirs(os.path.join(SUBMIT, 'Presentation'), exist_ok=True)
for f in PRESENTATION:
    shutil.copy2(os.path.join(ROOT, f), os.path.join(SUBMIT, 'Presentation', f))
    print('copied Presentation/' + f, os.path.getsize(os.path.join(SUBMIT, 'Presentation', f)))
for old in ('Crowd_Density_Presentation.pptx', 'Crowd_Density_Presentation.pdf'):      # the first, static deck (kept in the working folder)
    if os.path.exists(os.path.join(SUBMIT, old)):
        os.remove(os.path.join(SUBMIT, old))

KEEP_DIRS = ['code', 'paper', 'slides', 'results', 'results_laptop_2026_11', 'figures', 'logs']      # the laptop results back the repetition paragraph
SKIP_DIRS = {'__pycache__', '_render', '_render_slides', 'onnx_shb', 'onnx_sha', '_probe'}
SKIP_EXT = {'.pt', '.pth', '.pyc', '.tmp', '.onnx'}
SKIP_FILES = {'QUEUE_RUN', 'team_facts.md', 'survey_venues.md', 'venue_scopus_check.md'}      # notes for the team, not part of the code archive
TEXT_EXT = {'.py', '.json', '.log', '.txt', '.md', '.cmd', '.csv'}
import re

USER = os.path.expanduser('~')
# Machine-specific folders are replaced by placeholders in every text file of the archive; the build stops if one is left.
SCRUB = [(r'<project>', '<project>'),      # the folders before the move
         (r'<project>', '<project>'),
         (r'<project folder>', '<project folder>'),
         (r'<project folder>', '<project folder>'),
         (ROOT, '<project>'), (PROJECT, '<project folder>'), (os.path.dirname(PROJECT), '<coursework folder>'), (USER, '<user folder>'),
         (r'<other folder>', '<other folder>'), (r'<python>', '<python>'),
         (r'<coursework folder>', '<coursework folder>'), (r'<data drive>', '<data drive>'),      # D: was a junction to <data drive>
         (r'<coursework folder>', '<coursework folder>'),
         (r'<coursework folder>', '<coursework folder>'), (r'<data drive>', '<data drive>')]      # moved to the archive drive by 2026-12-20
LEFT = re.compile(r'[A-Za-z]:[\\/]+(Users|Taibah|Master-Thesis|DDrive|Archive)|%s' % re.escape(os.path.basename(USER)), re.I)


def scrub(text):
    for path, repl in SCRUB:
        for variant in (path, path.replace('\\', '/'), path.replace('\\', '\\\\')):
            text = re.sub(re.escape(variant), lambda m: repl, text, flags=re.I)
    return text


zpath = os.path.join(CODE, 'Crowd_Density_code_and_results.zip')
tmp = zpath + '.new'
n = size = 0
left = []
with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    def add(full, arc):
        global n, size
        if os.path.splitext(full)[1].lower() in TEXT_EXT:
            text = scrub(open(full, encoding='utf-8', errors='replace').read())
            if LEFT.search(text):
                left.append('%s: %s' % (arc, LEFT.search(text).group(0)))
            z.writestr(arc, text)
        else:
            z.write(full, arc)
        n += 1
        size += os.path.getsize(full)

    for top in ('README.md', 'PROTOCOL.md'):
        add(os.path.join(ROOT, top), top)
    for d in KEEP_DIRS:
        base = os.path.join(ROOT, d)
        for dp, dn, fn in os.walk(base):
            dn[:] = [x for x in dn if x not in SKIP_DIRS and not x.startswith('_backup')]      # builder backups hold old manuscripts
            for f in fn:
                if os.path.splitext(f)[1].lower() in SKIP_EXT or f in SKIP_FILES:
                    continue
                if d in ('logs', 'slides') and os.path.splitext(f)[1].lower() in ('.jpg', '.jpeg', '.png', '.mp4', '.pptx', '.pdf'):
                    continue          # contact sheets of dataset images (one shows HAJJv2 frames with faces) never leave the working folder
                full = os.path.join(dp, f)
                add(full, os.path.relpath(full, ROOT))
with zipfile.ZipFile(tmp) as zz:
    bad_img = [x for x in zz.namelist() if 'hajj' in x.lower() and x.lower().endswith(('.jpg', '.jpeg', '.png', '.mp4'))]
if bad_img:
    os.remove(tmp)
    raise SystemExit('images of HAJJv2 frames would be in the archive: %s' % bad_img)
if left:
    os.remove(tmp)
    raise SystemExit('machine paths or the user name are still in the archive:\n  ' + '\n  '.join(left[:20]))
os.replace(tmp, zpath)
print('archive', zpath, '| files', n, '| %.1f MB unpacked, %.1f MB packed' % (size / 1e6, os.path.getsize(zpath) / 1e6))
