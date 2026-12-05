# -*- coding: utf-8 -*-
"""Record the main slides of a deck to an MP4 with PowerPoint, so the animations can be watched without PowerPoint.

Usage: python make_preview_video.py DECK.pptx OUT.mp4 [MAIN_SLIDES]
The deck is opened read-only and changed in memory only: the backup slides are dropped, every click step is
replaced by a short pause, and every slide stays for a few seconds after its last build. The embedded demo clips
are not played. The video previews the motion; in the real show the presenter clicks.
"""
import pathlib
import sys
import time

import win32com.client

PAUSE, HOLD = 1.8, 3.0          # seconds before a click step, and on a finished slide
CLICK, WITH, AFTER = 1, 2, 3    # msoAnimTriggerOnPageClick, WithPrevious, AfterPrevious


def main():
    deck, out = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve()
    main_slides = int(sys.argv[3]) if len(sys.argv) > 3 else 11
    app = win32com.client.DispatchEx('PowerPoint.Application')
    pres = app.Presentations.Open(str(deck), True, False, False)  # read-only, no window
    try:
        for i in range(pres.Slides.Count, main_slides, -1):
            pres.Slides(i).Delete()
        for slide in pres.Slides:
            sequence = slide.TimeLine.MainSequence
            total = group = extra = 0.0
            for k in range(1, sequence.Count + 1):
                timing = sequence.Item(k).Timing
                if timing.TriggerType != WITH:      # a new group of effects starts here
                    total, group = total + group, 0.0
                    extra = PAUSE if timing.TriggerType == CLICK else 0.0
                    timing.TriggerType = AFTER
                if extra:                            # delays count from the start of the group
                    timing.TriggerDelayTime = timing.TriggerDelayTime + extra
                group = max(group, timing.TriggerDelayTime + timing.Duration)
            transition = slide.SlideShowTransition
            transition.AdvanceOnTime = True
            transition.AdvanceTime = total + group + HOLD
        pres.CreateVideo(str(out), True, 5, 720, 24, 80)
        while pres.CreateVideoStatus in (1, 2):  # in progress, queued
            time.sleep(3)
        print('status', pres.CreateVideoStatus, '(3 = done)', out.name, out.stat().st_size if out.exists() else 0)
    finally:
        pres.Close()
        app.Quit()


if __name__ == '__main__':
    main()
