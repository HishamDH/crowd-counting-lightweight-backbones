# -*- coding: utf-8 -*-
"""Export what each animated slide shows after 0, 1, 2 ... clicks, so the builds can be reviewed as pictures.

Usage: python render_states.py DECK.pptx PLAN.json OUT_DIR
For every slide with click steps it hides the shapes of the steps that have not been revealed yet and exports
the slide. Nothing is saved to the deck. The motion itself is not shown, only the state after each click.
"""
import json
import pathlib
import sys

import win32com.client
from PIL import Image


def main():
    deck, out = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[3]).resolve()
    plan = json.loads(pathlib.Path(sys.argv[2]).read_text(encoding='utf-8'))
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob('*.png'):
        old.unlink()
    app = win32com.client.DispatchEx('PowerPoint.Application')
    pres = app.Presentations.Open(str(deck), True, False, False)  # read-only, no window
    try:
        for number, steps in sorted(plan.items(), key=lambda kv: int(kv[0])):
            clicks = sum(step['on'] == 'click' for step in steps)
            if not clicks:
                continue
            slide = pres.Slides(int(number))
            for state in range(clicks + 1):
                seen = 0
                for step in steps:
                    seen += step['on'] == 'click'
                    for name in step['names']:
                        slide.Shapes(name).Visible = -1 if seen <= state else 0
                slide.Export(str(out / ('slide_%02d_click%d.png' % (int(number), state))), 'PNG', 1280, 720)
            tiles = [Image.open(out / ('slide_%02d_click%d.png' % (int(number), k))).convert('RGB').resize((800, 450))
                     for k in range(clicks + 1)]
            sheet = Image.new('RGB', (1600, 450 * ((len(tiles) + 1) // 2)), 'white')
            for k, tile in enumerate(tiles):
                sheet.paste(tile, ((k % 2) * 800, (k // 2) * 450))
            sheet.save(out / ('states_%02d.jpg' % int(number)), quality=88)
            print('slide %s: %d clicks' % (number, clicks))
    finally:
        pres.Close()
        app.Quit()


if __name__ == '__main__':
    main()
