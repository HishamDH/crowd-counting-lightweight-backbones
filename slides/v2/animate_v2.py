# -*- coding: utf-8 -*-
"""Add the build steps and the slide transitions to a deck through PowerPoint, and save it in place.

Usage: python animate_v2.py DECK.pptx PLAN.json
build_deck_v2.py names every shape of a build step and writes the steps to a JSON plan; python-pptx cannot write
animations. Entrance effects: fade, wipe, zoom (faded zoom), rise (ascend), fly; emphasis: pulse (grow and shrink back).
Every slide gets a smooth fade transition. Run it once on a freshly built deck. The PowerPoint process is closed by
its own PID if it does not quit, never by image name.
"""
import gc
import json
import pathlib
import subprocess
import sys

import win32com.client

EFFECT = {'fade': 10, 'wipe': 22, 'zoom': 48, 'rise': 39, 'fly': 2, 'pulse': 59}
TRIGGER = {'click': 1, 'with': 2, 'after': 3}
DIRECTION = {'top': 1, 'right': 2, 'bottom': 3, 'left': 4}
FADE_SMOOTHLY = 3849


def pids():
    out = subprocess.run(['tasklist', '/FI', 'IMAGENAME eq POWERPNT.EXE', '/FO', 'CSV', '/NH'], capture_output=True, text=True).stdout
    return {int(line.split('","')[1]) for line in out.splitlines() if 'POWERPNT' in line.upper()}


def work(app, deck, plan):
    pres = app.Presentations.Open(str(deck), False, False, False)
    effects = clicks = 0
    try:
        for slide in pres.Slides:
            tr = slide.SlideShowTransition
            tr.EntryEffect = FADE_SMOOTHLY
            tr.Duration = 0.6
            tr.AdvanceOnClick = True
            tr.AdvanceOnTime = False
            steps = plan.get(str(slide.SlideIndex), [])
            if steps and slide.TimeLine.MainSequence.Count:
                raise SystemExit('slide %d already has effects: build the deck again first' % slide.SlideIndex)
            for step in steps:
                for i, name in enumerate(step['names']):
                    eff = slide.TimeLine.MainSequence.AddEffect(slide.Shapes(name), EFFECT[step['effect']], 0,
                                                                TRIGGER[step['on']] if i == 0 else 2)
                    eff.Timing.Duration = step['dur']
                    eff.Timing.TriggerDelayTime = step['delay'] + i * step['stagger']
                    if step['effect'] == 'pulse':
                        eff.EffectParameters.Size = 135
                        eff.Timing.AutoReverse = True
                    elif step['dir'] and step['effect'] in ('wipe', 'fly'):
                        eff.EffectParameters.Direction = DIRECTION[step['dir']]
                    effects += 1
                clicks += step['on'] == 'click'
        pres.Save()
    finally:
        pres.Close()
    return effects, clicks


def main():
    deck = pathlib.Path(sys.argv[1]).resolve()
    plan = json.loads(pathlib.Path(sys.argv[2]).read_text(encoding='utf-8'))
    before = pids()
    app = win32com.client.DispatchEx('PowerPoint.Application')
    mine = pids() - before
    try:
        effects, clicks = work(app, deck, plan)
        print('animated', deck.name, '| slides with builds', len(plan), '| effects', effects, '| clicks', clicks)
    finally:
        app.Quit()
        del app
        gc.collect()
        for pid in mine & pids():
            subprocess.run(['taskkill', '/PID', str(pid), '/F'], capture_output=True)


if __name__ == '__main__':
    main()
