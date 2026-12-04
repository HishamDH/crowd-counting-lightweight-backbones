"""Export the paper to PDF with Word and render every page to PNG for checking.

Usage: python finalize.py [dpi]
"""
import os
import sys

import fitz
import win32com.client as win32

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DOCX = os.environ.get('CROWD_DRY_OUT_PAPER') or os.path.join(ROOT, 'Crowd_Density_Paper.docx')
PDF = DOCX[:-5] + '.pdf'
PNG = os.path.join(HERE, '_render')

word = win32.DispatchEx('Word.Application')
word.Visible = False
word.DisplayAlerts = 0
try:
    d = word.Documents.Open(DOCX, ReadOnly=False, AddToRecentFiles=False)
    d.Repaginate()
    print('pages', d.ComputeStatistics(2), 'words (Word count, whole file)', d.ComputeStatistics(0))
    d.ExportAsFixedFormat(PDF, 17)
    d.Close(False)
finally:
    word.Quit()
os.makedirs(PNG, exist_ok=True)
for f in os.listdir(PNG):
    os.remove(os.path.join(PNG, f))
doc = fitz.open(PDF)
for i, page in enumerate(doc, 1):
    page.get_pixmap(dpi=int(sys.argv[1]) if len(sys.argv) > 1 else 110).save(os.path.join(PNG, 'page%02d.png' % i))
print('rendered', len(doc), 'pages to', PNG)
