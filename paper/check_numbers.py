"""Fetch the public full texts of cited papers and print the text around their own results on ShanghaiTech.

A published number goes into the paper only if it is seen here in the source. Output: numbers_evidence.txt. No personal data is sent.
"""
import html
import io
import os
import re
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.stdout.reconfigure(encoding='utf-8')
SOURCES = [
    ('Bayesian loss (arXiv 1908.03684)', 'https://ar5iv.labs.arxiv.org/html/1908.03684', ['62.8', '7.7', 'Bayesian+', 'ShanghaiTechA']),
    ('DM-Count (arXiv 2009.13077)', 'https://ar5iv.labs.arxiv.org/html/2009.13077', ['59.7', '7.4', 'DM-Count']),
    ('CSRNet (arXiv 1802.10062)', 'https://ar5iv.labs.arxiv.org/html/1802.10062', ['68.2', '10.6']),
    ('FFNet (arXiv 2404.07847)', 'https://arxiv.org/html/2404.07847', ['48.3', 'MobileCount', 'Ours']),
    ('ZIP (arXiv 2506.19955)', 'https://arxiv.org/html/2506.19955', ['ZIP-P', 'ZIP-N', 'ShanghaiTech A']),
    ('ASFNet (arXiv 2401.05968)', 'https://arxiv.org/html/2401.05968', ['ASFNet', 'Part A', 'SHA']),
]
out = []
for name, url, terms in SOURCES:
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (reference-checker)'}), timeout=60) as r:
            raw = r.read().decode('utf-8', 'replace')
    except Exception as e:  # noqa: BLE001
        out.append('== %s\n   FETCH FAILED %r\n' % (name, e))
        continue
    text = html.unescape(re.sub(r'<[^>]+>', ' ', re.sub(r'<(script|style)[^>]*>.*?</\1>', ' ', raw, flags=re.S)))
    text = re.sub(r'\s+', ' ', text)
    out.append('== %s (%d characters) %s' % (name, len(text), url))
    for t in terms:
        hits = [m.start() for m in re.finditer(re.escape(t), text)]
        out.append('  -- "%s": %d hit(s)' % (t, len(hits)))
        for i in hits[:3]:
            out.append('     ...%s...' % text[max(0, i - 220):i + 260])
    out.append('')
    time.sleep(3)
io.open(os.path.join(HERE, 'numbers_evidence.txt'), 'w', encoding='utf-8').write('\n'.join(out))
print('written', sum(1 for o in out if o.startswith('==')), 'sources')
