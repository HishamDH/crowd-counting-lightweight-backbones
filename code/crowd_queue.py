"""Run the experiments of plan.py one after another on the single GPU. Finished steps are skipped, so the queue can be restarted.

The GPU is shared with another project on this machine; the queue waits until that project's queue has finished.
While it lives, this process asks Windows not to go to sleep. Delete logs/QUEUE_RUN to stop after the current step.
"""
import ctypes
import importlib
import os
import subprocess
import sys
import time

import common as C
import plan

FLAG = os.path.join(C.LOGS, 'QUEUE_RUN')
other_project_busy = C.other_project_busy


def is_done(mark):
    return all(os.path.exists(p) for p in ([mark] if isinstance(mark, str) else mark))


def main():
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)      # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    open(FLAG, 'w').write('delete this file to stop the queue after the current step\n')
    waited = False
    while other_project_busy():
        if not waited:
            print(time.strftime('%Y-%m-%d %H:%M'), 'waiting for the other project to release the GPU', flush=True)
            waited = True
        time.sleep(60)
    print(time.strftime('%Y-%m-%d %H:%M'), 'GPU free, queue starts', flush=True)
    failed = {}          # command line -> number of failures; a step is offered twice (a GPU library error can be transient)
    while os.path.exists(FLAG):
        importlib.reload(plan)
        nxt = None
        for args, mark, log in plan.steps():
            if not is_done(mark) and failed.get(' '.join(args), 0) < 2:
                nxt = (args, mark, log)
                break
        if nxt is None:
            break
        args, mark, log = nxt
        C.battery_pause(40, 90, 'the queue')          # see common.battery_pause: the battery drains under load on this laptop
        print(time.strftime('%H:%M'), '(battery %s%%)' % ('?' if C.battery_percent() is None else '%.0f' % C.battery_percent()), '>>', ' '.join(a if not os.path.isabs(a) else os.path.relpath(a, C.ROOT) for a in args), flush=True)
        t0 = time.time()
        with open(os.path.join(C.LOGS, log), 'a', encoding='utf-8') as fh:
            fh.write('\n>> %s\n' % ' '.join(args))
            fh.flush()
            r = subprocess.run([sys.executable] + args, stdout=fh, stderr=subprocess.STDOUT, cwd=C.HERE)
        if r.returncode != 0 or not is_done(mark):
            failed[' '.join(args)] = failed.get(' '.join(args), 0) + 1
            print('   FAILED (exit %d) after %.1f min, see logs/%s' % (r.returncode, (time.time() - t0) / 60, log), flush=True)
        else:
            print('   ok, %.1f min' % ((time.time() - t0) / 60), flush=True)
    print(time.strftime('%Y-%m-%d %H:%M'), 'QUEUE DONE' if os.path.exists(FLAG) else 'QUEUE STOPPED', '| failed steps: %d' % len(failed), flush=True)


if __name__ == '__main__':
    main()
