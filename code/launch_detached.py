"""Start a script of this folder as a detached background process (it keeps running after the console closes).

Usage: python launch_detached.py <log name> <script.py> [args...]
The GPU Python environment is the one named in ../_env/python_path.txt.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
py = open(os.path.join(ROOT, '_env', 'python_path.txt'), encoding='utf-8').read().strip()
os.makedirs(os.path.join(ROOT, 'logs'), exist_ok=True)
log = open(os.path.join(ROOT, 'logs', sys.argv[1]), 'a', encoding='utf-8')
env = dict(os.environ, PYTHONUNBUFFERED='1', HF_HUB_DISABLE_SYMLINKS_WARNING='1', HF_HOME=os.path.join(ROOT, '_env', 'hf_cache'))
# CREATE_NO_WINDOW, not DETACHED_PROCESS: a detached process has no console, so the interpreter it starts opens a new, visible
# console window, and closing that window kills the whole queue (this happened on 2026-11-15 at 15:34). With CREATE_NO_WINDOW the
# process and all its children share one console that has no window.
flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_BREAKAWAY_FROM_JOB
try:
    p = subprocess.Popen([py] + sys.argv[2:], cwd=HERE, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, creationflags=flags)
except OSError:
    flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
    p = subprocess.Popen([py] + sys.argv[2:], cwd=HERE, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, creationflags=flags)
print('started pid', p.pid)
