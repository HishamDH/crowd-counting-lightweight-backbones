"""Turn the IEEE-style reference strings of refs.py into the numbered Springer basic style (sn-basic) for the PAA manuscript.

IEEE:     A. B. Last, C. Other, and D. Third, "Title," *J. Name*, vol. 3, no. 2, pp. 1–9, 2020, doi: 10.x/y.
Springer: Last AB, Other C, Third D (2020) Title. J Name 3(2):1–9. https://doi.org/10.x/y

Rules applied to every entry (PAA submission guidelines, reference list):
- authors: all names up to six; with seven or more, the first three (refs.ETAL_FIRST_AUTHORS) and "et al", as in the journal's
  example "Smith J, Jones M Jr, Houghton L et al (1999)";
- journal and proceedings abbreviations without full stops ("Pattern Recognit Lett");
- proceedings: no conference location; "In: <proceedings>, vol 33, pp 1–9";
- LNCS: "Lecture Notes in Computer Science, vol 11209. Springer, Cham";
- web pages: the URL followed by "Accessed 1 December 2026".
Entries that do not follow the IEEE pattern are returned unchanged.
"""
import re

from refs import ETAL_FIRST_AUTHORS, REFS

KEY_OF = {v: k for k, v in REFS.items()}
MONTHS = {'Jan': 'January', 'Feb': 'February', 'Mar': 'March', 'Apr': 'April', 'May': 'May', 'Jun': 'June', 'Jul': 'July',
          'Aug': 'August', 'Sep': 'September', 'Oct': 'October', 'Nov': 'November', 'Dec': 'December'}
LNCS = r'Lecture Notes in Computer Science, vol\. (\d+)\. Cham, Switzerland: Springer'
KEEP = re.compile(r'^(vol\.|no\.|pp\.|Art\. no\.|PMLR$|LNCS§)')   # proceedings details kept; anything else (the location) is dropped


def author(a):
    a = a.strip()
    parts = a.split()
    if len(parts) == 1 or '.' not in a:        # a corporate author such as "ONNX Runtime developers" stays as written
        return a
    last, firsts = parts[-1], parts[:-1]
    # keep particles such as "van", "de" with the family name
    while firsts and firsts[-1][0].islower():
        last = firsts.pop() + ' ' + last
    ini = ''.join(re.sub(r'[^A-Za-z]', '', f)[:1] if '-' not in f else '-'.join(x[:1] for x in f.replace('.', '').split('-'))
                  for f in firsts)
    return ('%s %s' % (last, ini)).strip()


def authors(s, key):
    if '*et al.*' in s:
        if key not in ETAL_FIRST_AUTHORS:
            raise ValueError('%s: "et al." entry without ETAL_FIRST_AUTHORS' % key)
        return ', '.join(author(a) for a in ETAL_FIRST_AUTHORS[key]) + ' et al'
    s = re.sub(r',?\s+and\s+', ', ', s.strip().rstrip(','))
    names = [author(x) for x in s.split(',') if x.strip()]
    if len(names) > 6:
        raise ValueError('%s: %d authors listed; the rule is "et al." from seven authors' % (key, len(names)))
    return ', '.join(names)


def no_stops(name):
    """Journal or proceedings abbreviation without full stops: "Pattern Recognit. Lett." -> "Pattern Recognit Lett"."""
    return re.sub(r'\.(?=[\s,)]|$)', '', name)


def convert(ref):
    m = re.match(r'^(?P<au>.+?), "(?P<ti>.+?),?" (?P<rest>.*)$', ref)
    if not m:
        return ref
    key = KEY_OF.get(ref, '?')
    au, ti, rest = m.group('au'), m.group('ti').rstrip(','), m.group('rest')
    acc = re.search(r'\s*Accessed: (\w{3})\w*\.? (\d{1,2}), (\d{4})\.', rest)
    if acc:
        rest = rest.replace(acc.group(0), '')
        acc = 'Accessed %s %s %s' % (acc.group(2), MONTHS[acc.group(1)], acc.group(3))
    doi = re.search(r'doi:\s*(\S+?)\.?$', rest)
    arx = re.search(r'\*?arXiv:(\S+?)\*?\.?$', rest)
    url = re.search(r'\[Online\]\. Available: (\S+)$', rest)
    venue = rest
    venue = re.sub(r',?\s*doi:\s*\S+$', '', venue)
    venue = re.sub(r',?\s*\*?arXiv:\S+\*?\.?$', '', venue)
    venue = re.sub(r'\.?\s*\[Online\]\. Available: \S+$', '', venue)
    years = re.findall(r'\b(19\d\d|20\d\d)\b', re.sub(r'pp\. \d+–\d+', '', venue))      # page ranges such as 1974–1983 are not years
    year = years[-1] if years else 'n.d.'
    if year != 'n.d.':        # drop the last occurrence of the year (with a month before it, if any)
        months = r'(?:(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.?\s+)?'
        venue = re.sub(r'(,\s*)?' + months + year + r'\b(?!.*\b' + year + r'\b)', '', venue)
    venue = re.sub(r'\*([^*]+)\*', lambda x: '*' + no_stops(x.group(1)) + '*', venue.strip())
    if venue.startswith('in '):           # proceedings: keep volume, issue, pages, series; drop the location
        venue = re.sub(LNCS, r'LNCS§\1', venue)
        mm = re.match(r'^in (\*[^*]+\*)(.*)$', venue)
        head, tail = (mm.group(1), mm.group(2)) if mm else (venue[3:], '')
        kept = [t.strip() for t in tail.split(',') if t.strip() and KEEP.match(t.strip())]
        venue = 'In: ' + ', '.join([head] + kept)
        venue = re.sub(r'LNCS§(\d+)', r'Lecture Notes in Computer Science, vol \1. Springer, Cham', venue)
        venue = re.sub(r'\b(vol|no)\. ', r'\1 ', venue)
    else:                                 # journal: Name vol(issue):pages
        venue = re.sub(r'\bvol\. (\d+), no\. (\d+), (?:pp\. |Art\. no\. )?([\w–\-]+)', r'\1(\2):\3', venue)
        venue = re.sub(r'\bvol\. (\d+), (?:pp\. |Art\. no\. )([\w–\-]+)', r'\1:\2', venue)
        venue = re.sub(r'\bvol\. (\d+)', r'\1', venue)
        venue = re.sub(r'\b(\d+), no\. (\d+)', r'\1(\2)', venue)
        venue = re.sub(r'\*, (\d)', r'* \1', venue)
    venue = venue.replace('pp. ', 'pp ').strip().strip(',').strip('.').strip()
    out = '%s (%s) %s.' % (authors(au, key), year, ti[0].upper() + ti[1:])
    if venue:
        out += ' ' + venue + '.'
    if doi:
        out += ' https://doi.org/' + doi.group(1).rstrip('.')
    elif arx:
        aid = arx.group(1).rstrip('*.')
        out += ' arXiv:%s. https://doi.org/10.48550/arXiv.%s' % (aid, aid)
    elif url:
        out += ' ' + url.group(1)
        if acc:
            out += '. ' + acc
    return out


if __name__ == '__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    for k, v in REFS.items():
        c = convert(v)
        print(('SAME ' if c == v else '     ') + k + ': ' + c)
