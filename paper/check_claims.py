"""Fetch the public full texts behind specific statements of the related-work section and print the sentences that carry them.

Output: claims_evidence.txt (source, search term, surrounding text). No personal data is sent.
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
    ('C3 Framework README', 'https://raw.githubusercontent.com/gjy3035/C-3-Framework/master/README.md', ['test set', 'validation']),
    ('MPCount (arXiv 2403.09124)', 'https://arxiv.org/html/2403.09124', ['VGG', 'seed', 'validation']),
    ('FFNet (arXiv 2404.07847)', 'https://arxiv.org/html/2404.07847', ['MobileNet', 'Backbone replacement', 'replac', 'seed', 'validation set']),
    ('ZIP (arXiv 2506.19955)', 'https://arxiv.org/html/2506.19955', ['seed', 'validation', 'MobileNetV4']),
    ('ASFNet (arXiv 2401.05968)', 'https://arxiv.org/html/2401.05968', ['seed', 'validation', 'MobileViT']),
    ('CrowdCC (arXiv 2610.36340)', 'https://arxiv.org/html/2610.36340', ['seed', 'validation', 'cross-dataset', 'recipe', 'CPU']),
    ('DCCUS (arXiv 2212.02573)', 'https://ar5iv.labs.arxiv.org/html/2212.02573', ['VGG', 'backbone']),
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
        hits = [m.start() for m in re.finditer(re.escape(t), text, flags=re.I)]
        out.append('  -- "%s": %d hit(s)' % (t, len(hits)))
        for i in hits[:4]:
            out.append('     ...%s...' % text[max(0, i - 170):i + 230])
    out.append('')
    time.sleep(3)
io.open(os.path.join(HERE, 'claims_evidence.txt'), 'w', encoding='utf-8').write('\n'.join(out))
print('written', sum(1 for o in out if o.startswith('==')), 'sources')
