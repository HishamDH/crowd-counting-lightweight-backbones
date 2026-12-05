# -*- coding: utf-8 -*-
"""Export every slide of a .pptx to PNG with PowerPoint, then build contact sheets.

Usage: python render_deck.py DECK.pptx OUT_DIR
"""
import pathlib
import sys

import win32com.client
from PIL import Image


def main():
    deck, out = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob('*.png'):
        old.unlink()
    app = win32com.client.DispatchEx('PowerPoint.Application')
    pres = app.Presentations.Open(str(deck), True, False, False)
    try:
        n = pres.Slides.Count
        for i in range(1, n + 1):
            pres.Slides(i).Export(str(out / ('slide_%02d.png' % i)), 'PNG', 1600, 900)
            for sh in pres.Slides(i).Shapes:
                if sh.Type == 16:  # msoMedia: PowerPoint read the clip and reports its length
                    print('slide %d media: %s, %.1f s' % (i, sh.Name, sh.MediaFormat.Length / 1000.0))
        if len(sys.argv) > 3:
            pres.SaveAs(str(pathlib.Path(sys.argv[3]).resolve()), 32)  # 32 = ppSaveAsPDF
    finally:
        pres.Close()
        app.Quit()
    files = sorted(out.glob('slide_*.png'))
    for k in range(0, len(files), 4):
        tiles = [Image.open(f).convert('RGB').resize((800, 450)) for f in files[k:k + 4]]
        sheet = Image.new('RGB', (1600, 900), 'white')
        for j, t in enumerate(tiles):
            sheet.paste(t, ((j % 2) * 800, (j // 2) * 450))
        sheet.save(out / ('sheet_%02d.png' % (k // 4 + 1)))
    print('slides', len(files))


if __name__ == '__main__':
    main()
