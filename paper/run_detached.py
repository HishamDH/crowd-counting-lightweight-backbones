"""Start a script of this folder with the system Python as a detached process. Usage: python run_detached.py <log name> <script.py> [args...]"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
log = open(os.path.join(os.path.dirname(HERE), 'logs', sys.argv[1]), 'w', encoding='utf-8')
flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
p = subprocess.Popen([sys.executable, '-u'] + sys.argv[2:], cwd=HERE, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                     env=dict(os.environ, PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8'), creationflags=flags)
print('started pid', p.pid)
