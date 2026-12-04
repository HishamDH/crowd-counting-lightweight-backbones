"""Second source (OpenAlex) for references whose Crossref record lacks the venue details. Output: refs_extra.json and a printed summary."""
import io
import json
import os
import sys
import time
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.stdout.reconfigure(encoding='utf-8')
UA = {'User-Agent': 'reference-checker/1.0'}
BY_DOI = {'jhu': '10.1109/TPAMI.2020.3035969', 'wilcoxon1945': '10.2307/3001968', 'khan2023': '10.1016/j.imavis.2022.104597',
          'zhao2025': '10.1007/s44336-025-00025-w', 'bhuiyan2022': '10.12688/f1000research.73156.2', 'ffnet': '10.1109/TIM.2025.3554288'}
BY_TITLE = {'mpcount': 'Single Domain Generalization for Crowd Counting', 'dmcount': 'Distribution Matching for Crowd Counting',
            'holm1979': 'A simple sequentially rejective multiple test procedure',
            'effnet': 'EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks',
            'mobilevit': 'MobileViT: Light-weight, General-purpose, and Mobile-friendly Vision Transformer',
            'pytorch': 'PyTorch: An Imperative Style, High-Performance Deep Learning Library',
            'adamw': 'Decoupled Weight Decay Regularization', 'efficientformer': 'EfficientFormer: Vision Transformers at MobileNet Speed'}


def get(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return json.loads(r.read())
        except Exception as e:  # noqa: BLE001
            err = e
            time.sleep(3 + 3 * attempt)
    raise err


def rec(w):
    loc = w.get('primary_location') or {}
    src = (loc.get('source') or {}).get('display_name')
    return {'title': w.get('title'), 'year': w.get('publication_year'), 'source': src, 'biblio': w.get('biblio'), 'doi': w.get('doi'), 'type': w.get('type'),
            'authors': [a['author']['display_name'] for a in w.get('authorships', [])][:12], 'n_authors': len(w.get('authorships', [])),
            'other_sources': sorted({(l.get('source') or {}).get('display_name') or '' for l in w.get('locations', [])})[:6]}


out = {}
for k, doi in BY_DOI.items():
    try:
        out[k] = [rec(get('https://api.openalex.org/works/doi:' + urllib.parse.quote(doi)))]
    except Exception as e:  # noqa: BLE001
        out[k] = [{'error': repr(e)[:150]}]
    time.sleep(0.5)
for k, t in BY_TITLE.items():
    try:
        res = get('https://api.openalex.org/works?per-page=4&filter=title.search:' + urllib.parse.quote(t.replace(':', ' ').replace(',', ' ')))['results']
        out[k] = [rec(w) for w in res]
    except Exception as e:  # noqa: BLE001
        out[k] = [{'error': repr(e)[:150]}]
    time.sleep(0.5)
json.dump(out, io.open(os.path.join(HERE, 'refs_extra.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
for k, rs in out.items():
    print('==', k)
    for r in rs:
        print('   ', json.dumps(r, ensure_ascii=False)[:520])
