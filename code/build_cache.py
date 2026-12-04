"""Decode the training images of the given datasets once into memory-mapped arrays (data/<name>/cache), so that the GPU does not wait for it.

Usage: python build_cache.py sha shb qnrf
"""
import os
import sys
import time

import common as C

for name in sys.argv[1:]:
    t0, n, size = time.time(), 0, 0
    for r in C.items(name, 'train'):
        a = C.cached_array(name, r)
        n += 1
        size += a.nbytes
    print('%s: %d training images cached, %.1f GB, %.0f s' % (name, n, size / 2 ** 30, time.time() - t0), flush=True)
print('CACHE DONE', flush=True)
