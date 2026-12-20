"""Compare every entry of refs.py with the stored Crossref / arXiv / OpenAlex records. Exits with code 1 on a mismatch.

Checked per entry: title, family name of the first author, number of authors (unless "et al."), year, volume, issue, page range,
DOI or arXiv identifier. A detail listed in refs.NOT_IN_RECORD is reported as "not in record" instead of being compared.
Also checked: the LNCS volume ("lncs" record), the volume, pages and URL of a proceedings version ("proceedings" record, from the
official proceedings page), and for every entry with seven or more authors the three names of refs.ETAL_FIRST_AUTHORS (in order).
Output: verify_refs.txt (one line per reference) and verify_refs.json.
"""
import difflib
import io
import json
import os
import re
import sys
import unicodedata

from refs import ETAL_FIRST_AUTHORS, NOT_IN_RECORD, REFS

HERE = os.path.dirname(os.path.abspath(__file__))
sys.stdout.reconfigure(encoding='utf-8')
REC = json.load(io.open(os.path.join(HERE, 'refs_records.json'), encoding='utf-8'))
EXTRA = json.load(io.open(os.path.join(HERE, 'refs_extra.json'), encoding='utf-8')) if os.path.exists(os.path.join(HERE, 'refs_extra.json')) else {}
SOFTWARE = {'timm', 'onnxruntime', 'gastat2025'}      # web sources without a bibliographic record


def norm(s):
    s = unicodedata.normalize('NFKD', s or '').encode('ascii', 'ignore').decode()
    return re.sub(r'[^a-z0-9]+', ' ', s.lower()).strip()


def family(name):
    return norm(name).split()[-1] if norm(name) else ''


lines, out, fails = [], {}, 0
for key, text in REFS.items():
    if key in SOFTWARE:
        lines.append('INFO %-18s software entry, no bibliographic record' % key)
        continue
    r = REC.get(key, {})
    cr, ax, proc = r.get('crossref'), r.get('arxiv'), r.get('proceedings')
    ex = next((e for e in EXTRA.get(key, []) if 'error' not in e and difflib.SequenceMatcher(None, norm(e.get('title')), norm(r.get('wanted_title'))).ratio() > 0.9), None)
    problems, notes = [], []
    title_in = re.search(r'"(.+?),?"', text)
    t = norm(title_in.group(1)) if title_in else ''
    src_title = (cr or {}).get('title') or (ax or {}).get('title') or (ex or {}).get('title') or (proc or {}).get('title') or ''
    if difflib.SequenceMatcher(None, t.replace('c 3 framework', 'c 3 framework'), norm(src_title)).ratio() < 0.9:
        problems.append('title differs from the record: %r' % src_title)
    authors = ((r.get('author_order') or {}).get('authors') or (proc or {}).get('authors') or (cr or {}).get('authors') or (ax or {}).get('authors')
               or (ex or {}).get('authors') or [])
    head = text.split(', "')[0]
    if authors:
        if family(authors[0]) not in norm(head):
            problems.append('first author %r not in %r' % (authors[0], head))
        if 'et al.' not in head:
            n = len([p for p in re.split(r',\s*(?:and\s+)?|\s+and\s+', head) if p.strip()])
            n_rec = (ex or {}).get('n_authors') if (not cr and not ax and ex) else len(authors)
            if n != n_rec:
                problems.append('%d authors in the entry, %d in the record' % (n, n_rec))
            if key in ETAL_FIRST_AUTHORS:
                problems.append('ETAL_FIRST_AUTHORS given for an entry without "et al."')
        else:
            first = ETAL_FIRST_AUTHORS.get(key)
            if len(authors) < 7:
                problems.append('"et al." with %d authors in the record (the rule lists all authors up to six)' % len(authors))
            elif not first or [family(a) for a in first] != [family(a) for a in authors[:3]]:
                problems.append('ETAL_FIRST_AUTHORS %r differ from the record %r' % (first, authors[:3]))
    years = (set((cr or {}).get('years', {}).values()) | ({int(ax['year'])} if ax else set()) | ({ex['year']} if ex else set())
             | ({proc['year']} if proc else set()))
    if ax:      # the venue year stated by the authors on arXiv ("ICLR 2019", "ICLR'22")
        note = '%s %s' % (ax.get('comment') or '', ax.get('journal_ref') or '')
        years |= {int(y) for y in re.findall(r'\b((?:19|20)\d\d)\b', note)} | {2000 + int(y) for y in re.findall(r"[A-Za-z]'(\d\d)\b", note)}
    # a published version found by title (Crossref search with a full title match, or OpenAlex)
    alt_dois = [s['doi'].lower() for s in r.get('crossref_search', []) if s.get('score', 0) >= 0.95 and s.get('doi')]
    if ex and ex.get('doi'):
        alt_dois.append(ex['doi'].lower().replace('https://doi.org/', ''))
    alt_dois = [d for d in alt_dois if 'arxiv' not in d and 'thesis' not in d]
    if not any(str(y) in text for y in years):
        problems.append('year: record has %s' % sorted(years))
    elif cr and str(max(cr['years'].values())) not in text and str(cr['years'].get('published-print', '')) not in text:
        notes.append('year in the entry is not the print year %s' % cr['years'])
    if cr:
        if cr['doi'].lower() not in text.lower():
            problems.append('DOI %s missing' % cr['doi'])
        if cr.get('volume') and cr['type'] == 'journal-article' and ('vol. %s,' % cr['volume']) not in text:
            problems.append('volume: record has %s' % cr['volume'])
        if cr.get('issue') and cr['type'] == 'journal-article' and ('no. %s,' % cr['issue']) not in text:
            problems.append('issue: record has %s' % cr['issue'])
        pg = cr.get('page')
        if pg and '-' in pg and key not in NOT_IN_RECORD:
            a, b = pg.split('-', 1)
            if ('%s–%s' % (a, b)) not in text and not ('Art. no.' in text and (cr.get('article_number') or a) in text):
                problems.append('pages: record has %s' % pg)
        if cr.get('article_number') and 'Art. no. %s' % cr['article_number'] not in text and 'pp.' not in text:
            problems.append('article number: record has %s' % cr['article_number'])
    elif proc:
        if proc['url'] not in text:
            problems.append('proceedings URL %s missing' % proc['url'])
        if proc.get('volume') and ('vol. %s,' % proc['volume']) not in text:
            problems.append('volume: proceedings page has %s' % proc['volume'])
        if proc.get('first_page') and ('pp. %s–%s' % (proc['first_page'], proc['last_page'])) not in text:
            problems.append('pages: proceedings page has %s-%s' % (proc['first_page'], proc['last_page']))
        if str(proc['year']) not in text:
            problems.append('year: proceedings page has %s' % proc['year'])
        notes.append('cites the proceedings version (%s)' % proc['venue'])
    elif ax:
        published = [d for d in alt_dois if d in text.lower()]
        if ax['id'] not in text and not published:
            problems.append('neither the arXiv id %s nor the DOI of a published version (%s) is in the entry' % (ax['id'], alt_dois))
        if published:
            notes.append('cites the published version, DOI found by title search')
        if ex and ex.get('biblio', {}).get('first_page') and ('%s–%s' % (ex['biblio']['first_page'], ex['biblio']['last_page'])) not in text and 'pp.' in text:
            problems.append('pages: OpenAlex has %s-%s' % (ex['biblio']['first_page'], ex['biblio']['last_page']))
    elif ex:
        b = ex.get('biblio') or {}
        if b.get('volume') and ('vol. %s,' % b['volume']) not in text:
            problems.append('volume: OpenAlex has %s' % b['volume'])
        if b.get('first_page') and ('%s–%s' % (b['first_page'], b['last_page'])) not in text:
            problems.append('pages: OpenAlex has %s-%s' % (b['first_page'], b['last_page']))
    else:
        problems.append('no stored record')
    if r.get('lncs') and ('Lecture Notes in Computer Science, vol. %s.' % r['lncs']['volume']) not in text:
        problems.append('LNCS volume: Springer page has %s' % r['lncs']['volume'])
    if key in NOT_IN_RECORD:
        notes.append('not in record: ' + NOT_IN_RECORD[key])
    src = 'Crossref' if cr else ('proceedings page' if proc else ('arXiv' + (' + OpenAlex' if ex else '') if ax else ('OpenAlex' if ex else 'none')))
    fails += bool(problems)
    out[key] = {'source': src, 'problems': problems, 'notes': notes}
    lines.append('%-4s %-18s %-16s %s' % ('FAIL' if problems else 'PASS', key, src, '; '.join(problems + notes)))
lines.append('RESULT: %d references, %d with a mismatch, %d with a detail that is not in a fetched record' % (
    len(REFS), fails, sum(1 for k in REFS if k in NOT_IN_RECORD)))
io.open(os.path.join(HERE, 'verify_refs.txt'), 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
json.dump(out, io.open(os.path.join(HERE, 'verify_refs.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('\n'.join(lines))
sys.exit(1 if fails else 0)
