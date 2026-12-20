"""Fetch the abstracts of the references added in the doctor's round (2026-12-20), so that every sentence about them can be
checked against the authors' own words. Sources, in order: arXiv (by id), Semantic Scholar, Crossref, OpenAlex (by DOI).
Output: abstracts_round2.txt. No personal data is sent."""
import io
import json
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

sys.stdout.reconfigure(encoding='utf-8')
UA = {'User-Agent': 'reference-checker/1.0'}
REC = json.load(io.open('refs_records.json', encoding='utf-8'))
KEYS = ('helbing2007 johansson2008 feliciani2023 memish2019 chan2008 dollar2012 ryan2015 zhang2015 wan2021 lin2022 han2023 '
        'liang2022cltr deng2023 gao2025 wang2024dkd jiang2021 li2025 hu2025 felemban2020 bhuiyan2022peerj alsabei2025 hussain2011 '
        'zhou2019 chen2019 han2016 howard2017 lipton2019 henderson2018 dodge2019 gundersen2018 melis2018 lucic2018 kapoor2023').split()
ARXIV_EXTRA = {'mnv2': '1801.04381', 'mnv3': '1905.02244', 'effnet': '1905.11946'}


def get(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except Exception:  # noqa: BLE001
            time.sleep(3 + 5 * attempt)
    return None


def arxiv(i):
    a = '{http://www.w3.org/2005/Atom}'
    raw = get('http://export.arxiv.org/api/query?id_list=' + i)
    time.sleep(3.2)
    e = ET.fromstring(raw).find(a + 'entry') if raw else None
    return ' '.join(e.find(a + 'summary').text.split()) if e is not None else None


def by_doi(doi):
    raw = get('https://api.semanticscholar.org/graph/v1/paper/DOI:%s?fields=abstract' % urllib.parse.quote(doi))
    time.sleep(1.5)
    if raw and json.loads(raw).get('abstract'):
        return json.loads(raw)['abstract'], 'Semantic Scholar'
    raw = get('https://api.crossref.org/works/' + urllib.parse.quote(doi))
    if raw and json.loads(raw)['message'].get('abstract'):
        return re.sub(r'<[^>]+>', ' ', json.loads(raw)['message']['abstract']), 'Crossref'
    raw = get('https://api.openalex.org/works/doi:' + doi)
    if raw:
        inv = json.loads(raw).get('abstract_inverted_index') or {}
        if inv:
            pos = sorted((p, w) for w, ps in inv.items() for p in ps)
            return ' '.join(w for _, w in pos), 'OpenAlex'
    return None, None


out = []
for k in KEYS + list(ARXIV_EXTRA):
    r = REC.get(k, {})
    cr, ax = r.get('crossref'), r.get('arxiv')
    text, src = None, None
    if k in ARXIV_EXTRA or (ax and not cr):
        text, src = arxiv(ARXIV_EXTRA.get(k) or ax['id']), 'arXiv'
    if not text and cr:
        text, src = by_doi(cr['doi'])
    if not text and ax:
        text, src = arxiv(ax['id']), 'arXiv'
    out.append('== %s | %s\n%s\n' % (k, src, ' '.join((text or 'NO ABSTRACT FOUND').split())))
    print(k, src, len(text or ''), flush=True)
io.open('abstracts_round2.txt', 'w', encoding='utf-8').write('\n'.join(out))
