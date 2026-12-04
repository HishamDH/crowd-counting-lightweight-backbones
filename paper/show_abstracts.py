"""Write selected abstracts with wrapped lines to ../logs/abstracts_selected.txt. Usage: python show_abstracts.py key [key ...]"""
import io
import json
import os
import sys
import textwrap

HERE = os.path.dirname(os.path.abspath(__file__))
A = json.load(io.open(os.path.join(HERE, 'abstracts.json'), encoding='utf-8'))
with io.open(os.path.join(HERE, '..', 'logs', 'abstracts_selected.txt'), 'w', encoding='utf-8') as fh:
    for k in sys.argv[1:] or list(A):
        v = A[k]
        fh.write('== %s | %s | %s | %s\n%s\n\n' % (k, v['title'], v['published'], v['comment'], textwrap.fill(v['abstract'], 180)))
