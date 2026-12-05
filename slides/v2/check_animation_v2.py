# -*- coding: utf-8 -*-
"""Read the animations back from the saved deck and compare them with the plan.

Usage: python check_animation_v2.py DECK.pptx PLAN.json
Counts, per slide, the entrance and emphasis effects and the click steps that PowerPoint wrote, and checks that
every slide has a transition. Exits with 1 on any difference.
"""
import json
import pathlib
import re
import sys
import zipfile

from pptx import Presentation


def main():
    deck = pathlib.Path(sys.argv[1])
    plan = json.loads(pathlib.Path(sys.argv[2]).read_text(encoding='utf-8'))
    parts = [s.part.partname.lstrip('/') for s in Presentation(str(deck)).slides]
    bad = 0
    with zipfile.ZipFile(deck) as z:
        for n, part in enumerate(parts, 1):
            xml = z.read(part).decode('utf-8')
            entr = re.findall(r'<p:cTn [^>]*presetClass="entr"[^>]*>', xml)
            emph = re.findall(r'<p:cTn [^>]*presetClass="emph"[^>]*>', xml)
            clicks = sum('nodeType="clickEffect"' in t for t in entr + emph)
            steps = plan.get(str(n), [])
            w_entr = sum(len(s['names']) for s in steps if s['effect'] != 'pulse')
            w_emph = sum(len(s['names']) for s in steps if s['effect'] == 'pulse')
            w_clicks = sum(s['on'] == 'click' for s in steps)
            ok = len(entr) == w_entr and len(emph) == w_emph and clicks == w_clicks and '<p:transition' in xml
            bad += not ok
            print('slide %2d: entrance %3d/%3d | emphasis %d/%d | clicks %d/%d | %s' % (
                n, len(entr), w_entr, len(emph), w_emph, clicks, w_clicks, 'ok' if ok else 'MISMATCH'))
    print('slides', len(parts), '| mismatches', bad)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
