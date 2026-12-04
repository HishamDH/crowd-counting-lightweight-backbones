"""Turn the IEEE-style reference strings of refs.py into the numbered Springer basic style (sn-basic) for the PAA manuscript.

IEEE:     A. B. Last, C. Other, and D. Third, "Title," *Journal*, vol. 3, no. 2, pp. 1–9, 2020, doi: 10.x/y.
Springer: Last AB, Other C, Third D (2020) Title. Journal 3(2):1–9. https://doi.org/10.x/y
Entries that do not follow the IEEE pattern are returned unchanged (the check in springer_refs_check prints them).
"""
import re


def author(a):
    a = a.strip()
    if a in ('*et al.*', 'et al.'):
        return 'et al'
    a = a.replace('*et al.*', '').strip()
    parts = a.split()
    if len(parts) == 1 or '.' not in a:        # a corporate author such as "ONNX Runtime developers" stays as written
        return a
    last, firsts = parts[-1], parts[:-1]
    # keep particles such as "van", "de" with the family name
    while firsts and firsts[-1][0].islower():
        last = firsts.pop() + ' ' + last
    ini = ''.join(re.sub(r'[^A-Za-z\-]', '', f).replace('-', '-')[:1] if '-' not in f else
                  '-'.join(x[:1] for x in re.sub(r'\.', '', f).split('-')) for f in firsts)
    return ('%s %s' % (last, ini)).strip()


def authors(s):
    etal = '*et al.*' in s
    s = s.replace('*et al.*', '')
    s = re.sub(r',?\s+and\s+', ', ', s.strip().rstrip(','))
    names = [author(x) for x in s.split(',') if x.strip()]
    return ', '.join(names) + (', et al' if etal else '')


def convert(ref):
    m = re.match(r'^(?P<au>.+?), "(?P<ti>.+?),?" (?P<rest>.*)$', ref)
    if not m:
        return ref
    au, ti, rest = m.group('au'), m.group('ti').rstrip(','), m.group('rest')
    doi = re.search(r'doi:\s*(\S+?)\.?$', rest)
    arx = re.search(r'\*?arXiv:(\S+?)\*?\.?$', rest)
    url = re.search(r'\[Online\]\. Available: (\S+)$', rest)
    venue = rest
    venue = re.sub(r',?\s*doi:\s*\S+$', '', venue)
    venue = re.sub(r',?\s*\*?arXiv:\S+\*?\.?$', '', venue)
    venue = re.sub(r'\.?\s*\[Online\]\. Available: \S+$', '', venue)
    years = re.findall(r'\b(19\d\d|20\d\d)\b', venue)
    year = years[-1] if years else 'n.d.'
    if year != 'n.d.':        # drop the last occurrence of the year (with a month before it, if any)
        months = r'(?:(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.?\s+)?'
        venue = re.sub(r'(,\s*)?' + months + year + r'\b(?!.*\b' + year + r'\b)', '', venue)
    venue = re.sub(r'^in\s+', 'In: ', venue.strip())
    venue = re.sub(r'\bvol\. (\d+), no\. (\d+), (?:pp\. |Art\. no\. )?([\w–\-]+)', r'\1(\2):\3', venue)
    venue = re.sub(r'\bvol\. (\d+), (?:pp\. |Art\. no\. )([\w–\-]+)', r'\1:\2', venue)
    venue = re.sub(r'\bvol\. (\d+)', r'\1', venue)
    venue = re.sub(r'\b(\d+), no\. (\d+)', r'\1(\2)', venue)
    venue = re.sub(r'\*, (\d)', r'* \1', venue)
    venue = venue.replace('pp. ', 'pp ').strip().strip(',').strip('.').strip()
    out = '%s (%s) %s.' % (authors(au), year, ti[0].upper() + ti[1:])
    if venue:
        out += ' ' + venue + '.'
    if doi:
        out += ' https://doi.org/' + doi.group(1).rstrip('.')
    elif arx:
        aid = arx.group(1).rstrip('*.')
        out += ' arXiv:%s. https://doi.org/10.48550/arXiv.%s' % (aid, aid)
    elif url:
        out += ' ' + url.group(1)
    return out


if __name__ == '__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    from refs import REFS
    for k, v in REFS.items():
        c = convert(v)
        print(('SAME ' if c == v else '     ') + k + ': ' + c)
