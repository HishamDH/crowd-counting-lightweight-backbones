"""Fetch the arXiv abstracts of the papers whose content is described in the related-work section, so that every statement
about them can be checked against the authors' own words. Output: abstracts.json and abstracts.txt. No personal data is sent."""
import io
import json
import os
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
sys.stdout.reconfigure(encoding='utf-8')
IDS = {'crowdcc': '2610.36340', 'zip': '2506.19955', 'mpcount': '2403.09124', 'dccus': '2212.02573', 'hajjcount': '2607.07322', 'c3': '1907.02724',
       'awcc': '2306.01209', 'asfnet': '2401.05968', 'ffnet': '2404.07847', 'zhao2025': '2510.13250', 'skt': '2003.10120', 'lcdnet': '2302.05374',
       'jhu': '2004.03597', 'shivapuja2022': '2204.04653', 'bl': '1908.03684', 'dmcount': '2009.13077', 'efficientvit': '2205.14756',
       'fastvit': '2303.14189', 'mnv4': '2404.10518', 'mobilevit': '2110.02178', 'efficientformer': '2206.01191', 'qnrf': '1808.01050',
       'hendrycks2019': '1903.12261', 'bouthillier2021': '2103.03098', 'picard2021': '2109.08203', 'nwpu': '2001.03360', 'bob': '2310.19909'}
a = '{http://www.w3.org/2005/Atom}'
out = {}
for i in range(0, len(IDS), 10):
    chunk = list(IDS.items())[i:i + 10]
    url = 'http://export.arxiv.org/api/query?max_results=20&id_list=' + ','.join(v for _, v in chunk)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'reference-checker/1.0'}), timeout=60) as r:
                root = ET.fromstring(r.read())
            break
        except Exception as e:  # noqa: BLE001
            print('retry', repr(e)[:100])
            time.sleep(5 + 5 * attempt)
    by_id = {v: k for k, v in chunk}
    for e in root.findall(a + 'entry'):       # the API does not keep the order of the request, so entries are matched by identifier
        aid = e.find(a + 'id').text.split('/abs/')[-1].split('v')[0]
        if aid not in by_id:
            print('unexpected entry', aid)
            continue
        key = by_id[aid]
        cm = e.find('{http://arxiv.org/schemas/atom}comment')
        out[key] = {'id': aid, 'title': ' '.join(e.find(a + 'title').text.split()), 'authors': [x.find(a + 'name').text for x in e.findall(a + 'author')],
                    'published': e.find(a + 'published').text[:10], 'comment': cm.text if cm is not None else '',
                    'abstract': ' '.join(e.find(a + 'summary').text.split()), 'entry_id': e.find(a + 'id').text}
    time.sleep(3.5)
json.dump(out, io.open(os.path.join(HERE, 'abstracts.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
with io.open(os.path.join(HERE, 'abstracts.txt'), 'w', encoding='utf-8') as fh:
    for k, v in out.items():
        fh.write('== %s | arXiv:%s | %s | %s | %s\n%s\n\n' % (k, v['id'], v['title'], v['published'], v['comment'], v['abstract']))
print('abstracts:', len(out), 'of', len(IDS))
for k, v in out.items():
    ok = v['entry_id'].split('/abs/')[-1].split('v')[0] == v['id']
    print('  %-16s %s %s' % (k, 'ok ' if ok else 'ID MISMATCH', v['title'][:90]))
