"""Download files over HTTP with resume and retries. Usage: python fetch.py <url> <destination file> [<url> <destination> ...]

Progress is printed about every 20 seconds; a finished download ends with the line 'OK <file> <bytes>'.
"""
import os
import sys
import time
import urllib.request

UA = 'Mozilla/5.0 (research data download)'


def fetch(url, dst, tries=30):
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    part = dst + '.part'
    if os.path.exists(dst):
        print('OK', dst, os.path.getsize(dst), '(already there)', flush=True)
        return True
    for attempt in range(tries):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        req = urllib.request.Request(url, headers={'User-Agent': UA, **({'Range': 'bytes=%d-' % have} if have else {})})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if have and r.status != 206:
                    have = 0                      # the server ignored the range: start again
                total = have + int(r.headers.get('Content-Length') or 0)
                t0, last, got = time.time(), time.time(), have
                with open(part, 'ab' if have else 'wb') as fh:
                    while True:
                        buf = r.read(1 << 20)
                        if not buf:
                            break
                        fh.write(buf)
                        got += len(buf)
                        if time.time() - last > 20:
                            last = time.time()
                            print('  %s  %.0f / %.0f MB  %.2f MB/s' % (os.path.basename(dst), got / 2 ** 20, total / 2 ** 20,
                                                                    (got - have) / 2 ** 20 / (time.time() - t0)), flush=True)
            if total and got < total:
                raise IOError('connection closed early at %d of %d bytes' % (got, total))
            os.replace(part, dst)
            print('OK', dst, os.path.getsize(dst), flush=True)
            return True
        except Exception as e:  # noqa: BLE001
            print('  attempt %d failed: %r' % (attempt + 1, e), flush=True)
            time.sleep(min(60, 5 * (attempt + 1)))
    print('FAILED', url, flush=True)
    return False


if __name__ == '__main__':
    a = sys.argv[1:]
    ok = all([fetch(a[i], a[i + 1]) for i in range(0, len(a), 2)])
    print('ALL DONE' if ok else 'SOME FAILED', flush=True)
