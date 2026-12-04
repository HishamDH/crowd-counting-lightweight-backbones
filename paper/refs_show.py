"""Print the fetched reference records in a compact form (for writing refs.py by hand from verified records)."""
import io
import json
import os
import sys

sys.stdout.reconfigure(encoding='utf-8')
R = json.load(io.open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'refs_records.json'), encoding='utf-8'))
for k, v in R.items():
    if sys.argv[1:] and k not in sys.argv[1:]:
        continue
    print('==', k, '| wanted:', v['wanted_title'])
    c = v.get('crossref')
    if c:
        print('   CR  score %.2f | %s | %s | %s | vol %s no %s pp %s art %s | %s | %s | %s' % (
            c['score'], '; '.join(c['authors'][:8]) + (' ...(%d)' % len(c['authors']) if len(c['authors']) > 8 else ''), c['title'], c['container'],
            c['volume'], c['issue'], c['page'], c['article_number'], c['years'], c['doi'], c.get('event_location')))
    for s in v.get('crossref_search', [])[:1]:
        print('   CRS score %.2f | %s | %s | %s | %s | %s | pp %s vol %s' % (s['score'], '; '.join(s['authors'][:4]), s['title'], s['container'], s['years'], s['doi'],
                                                                 s['page'], s['volume']))
    a = v.get('arxiv')
    if a:
        print('   AX  score %.2f | %s | %s | %s | jref: %s | comment: %s' % (
            a['score'], '; '.join(a['authors'][:8]) + (' ...(%d)' % len(a['authors']) if len(a['authors']) > 8 else ''), a['title'], a['year'],
            a['journal_ref'], (a['comment'] or '')[:120]))
    for e in ('error', 'doi_error'):
        if e in v:
            print('   %s: %s' % (e.upper(), v[e]))
