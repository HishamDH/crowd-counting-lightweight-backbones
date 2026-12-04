"""Print the experiment plan and what is finished. Usage: python show_plan.py [--all]"""
import os
import sys

import common as C
import plan


def is_done(mark):
    return all(os.path.exists(p) for p in ([mark] if isinstance(mark, str) else mark))


steps = list(plan.steps())
done = [is_done(m) for _, m, _ in steps]
print('%d steps listed, %d finished' % (len(steps), sum(done)))
shown = 0
for (args, mark, log), d in zip(steps, done):
    if d and '--all' not in sys.argv:
        continue
    print(' ', 'done' if d else 'todo', ' '.join(a if not os.path.isabs(a) else os.path.relpath(a, C.ROOT) for a in args))
    shown += 1
    if shown >= 12 and '--all' not in sys.argv:
        print('  ...')
        break
