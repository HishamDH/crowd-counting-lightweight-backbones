"""Convert a downloaded crowd-counting dataset into the common layout used by the experiments.

Usage: python prepare_data.py <name> <folder with the extracted original files>
    name: sha, shb (ShanghaiTech Part A / B), qnrf (UCF-QNRF), jhu (JHU-CROWD++), mall, cc50 (UCF_CC_50), nwpu (NWPU-Crowd)

Output in data/<name>/:
    images/<id>.jpg     the original file, byte for byte, unless its longer side exceeds MAX_SIDE (then a resized copy, JPEG quality 95)
    points/<id>.npy     N x 3 float32: head x, head y (pixels of the stored image), mean distance to the three nearest heads
    manifest.json       one record per image: id, file, split (train / val / test), n (head count), w, h, sha1 of the original file
The official training images are split once into train and val (C.VAL_FRACTION, seed C.SPLIT_SEED); official test sets stay test.
"""
import glob
import hashlib
import json
import os
import shutil
import sys

import numpy as np
from PIL import Image
from scipy.io import loadmat
from scipy.spatial import cKDTree

import common as C

MAX_SIDE = 2048
Image.MAX_IMAGE_PIXELS = None


def nearest_dis(xy):
    """Mean distance to the three nearest other heads (fewer when the image has fewer heads; 128 for a single head)."""
    n = len(xy)
    if n < 2:
        return np.full(n, 128.0, np.float32)
    k = min(4, n)
    d, _ = cKDTree(xy).query(xy, k=k)
    return d[:, 1:].mean(axis=1).astype(np.float32)


def readers(name, src):
    """Yield (id, image path, points N x 2, official split, extra attributes)."""
    if name in ('sha', 'shb'):
        part = 'part_A' if name == 'sha' else 'part_B'
        hits = [p for p in glob.glob(os.path.join(src, '**', part + '*'), recursive=True) if os.path.isdir(p)]
        base = sorted(hits, key=len)[0]
        for split, sub in (('train', 'train_data'), ('test', 'test_data')):
            for f in sorted(glob.glob(os.path.join(base, sub, 'images', '*.jpg'))):
                stem = os.path.splitext(os.path.basename(f))[0]
                gt_dir = [d for d in ('ground_truth', 'ground-truth') if os.path.isdir(os.path.join(base, sub, d))][0]
                m = loadmat(os.path.join(base, sub, gt_dir, 'GT_%s.mat' % stem))
                pts = np.asarray(m['image_info'][0, 0][0, 0][0], np.float32).reshape(-1, 2)
                yield '%s_%s' % (split, stem), f, pts, split, {}
    elif name == 'qnrf':
        for split, sub in (('train', 'Train'), ('test', 'Test')):
            hits = glob.glob(os.path.join(src, '**', sub, '*.jpg'), recursive=True)
            for f in sorted(hits):
                pts = np.asarray(loadmat(f[:-4] + '_ann.mat')['annPoints'], np.float32).reshape(-1, 2)
                yield '%s_%s' % (split, os.path.splitext(os.path.basename(f))[0]), f, pts, split, {}
    elif name == 'cc50':
        for f in sorted(glob.glob(os.path.join(src, '**', '*.jpg'), recursive=True), key=lambda p: int(os.path.splitext(os.path.basename(p))[0])):
            pts = np.asarray(loadmat(f[:-4] + '_ann.mat')['annPoints'], np.float32).reshape(-1, 2)
            yield 'img_%s' % os.path.splitext(os.path.basename(f))[0], f, pts, 'test', {}
    elif name == 'mall':
        gt = loadmat(glob.glob(os.path.join(src, '**', 'mall_gt.mat'), recursive=True)[0])
        frames = sorted(glob.glob(os.path.join(src, '**', 'seq_*.jpg'), recursive=True))
        assert len(frames) == gt['frame'].shape[1], (len(frames), gt['frame'].shape)
        for i, f in enumerate(frames):
            pts = np.asarray(gt['frame'][0, i]['loc'][0, 0], np.float32).reshape(-1, 2)
            assert len(pts) == int(gt['count'][i, 0])
            yield os.path.splitext(os.path.basename(f))[0], f, pts, 'test', {}
    elif name == 'jhu':
        for split in ('train', 'val', 'test'):
            d = [p for p in glob.glob(os.path.join(src, '**', split), recursive=True) if os.path.isdir(os.path.join(p, 'images'))][0]
            labels = {}
            for ln in open(os.path.join(d, 'image_labels.txt'), encoding='utf-8'):
                a = ln.strip().split(',')
                if len(a) >= 5:
                    labels[a[0]] = {'scene': a[2], 'weather': int(a[3]), 'distractor': int(a[4]), 'listed_count': int(a[1])}
            for f in sorted(glob.glob(os.path.join(d, 'images', '*.jpg'))):
                stem = os.path.splitext(os.path.basename(f))[0]
                rows = [ln.split() for ln in open(os.path.join(d, 'gt', stem + '.txt'), encoding='utf-8') if ln.strip()]
                pts = np.asarray([[float(r[0]), float(r[1])] for r in rows], np.float32).reshape(-1, 2)
                yield '%s_%s' % (split, stem), f, pts, {'train': 'train', 'val': 'official_val', 'test': 'test'}[split], labels.get(stem, {})
    elif name == 'hajj':
        # HAJJv2 videos with the frame-level totals of HAJJv2-CrowdCount: one frame per second, counts only (no head points)
        import csv

        import cv2
        ann = os.path.join(C.RAW, 'hajj_counts')
        frames = os.path.join(src, '_frames')
        os.makedirs(frames, exist_ok=True)
        # the release stores Training/Videos/2.mp4; the count files call that video Training_2
        videos = {('%s_%s' % (os.path.basename(os.path.dirname(os.path.dirname(p))), os.path.splitext(os.path.basename(p))[0])).lower(): p
                  for p in glob.glob(os.path.join(src, '**', '*.mp4'), recursive=True)}
        assert len(videos) == 18, sorted(videos)
        for part in ('train', 'test'):
            rows = list(csv.DictReader(open(os.path.join(ann, part + '_counts.csv'), encoding='utf-8-sig')))
            by_video = {}
            for r in rows:
                by_video.setdefault(r['video'].strip(), []).append((int(float(r['time_s'])), int(float(r['GT_count']))))
            for vid, lst in by_video.items():
                cap = cv2.VideoCapture(videos[vid.lower()])
                fps = cap.get(cv2.CAP_PROP_FPS)
                n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                for t, n in sorted(lst):
                    f = os.path.join(frames, '%s_%03d.jpg' % (vid, t))
                    if not os.path.exists(f):
                        cap.set(cv2.CAP_PROP_POS_FRAMES, min(int(round(t * fps)), n_frames - 1))
                        ok, img = cap.read()
                        assert ok, (vid, t)
                        cv2.imwrite(f, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    yield '%s_%03d' % (vid, t), f, None, 'test', {'count': n, 'partition': part, 'video': vid, 'time_s': t, 'fps': fps}
                cap.release()
    else:
        raise SystemExit('unknown dataset ' + name)


def main():
    name, src = sys.argv[1], sys.argv[2]
    out = os.path.join(C.DATA, name)
    os.makedirs(os.path.join(out, 'images'), exist_ok=True)
    os.makedirs(os.path.join(out, 'points'), exist_ok=True)
    recs = []
    for rid, f, pts, split, extra in readers(name, src):
        count_only = pts is None          # the dataset gives a total per image and no head positions
        if count_only:
            pts = np.zeros((0, 2), np.float32)
        with Image.open(f) as im:
            w, h = im.size
            mode = im.mode
            dst = os.path.join(out, 'images', rid + '.jpg')
            scale = 1.0
            if max(w, h) > MAX_SIDE:
                scale = MAX_SIDE / max(w, h)
                nw, nh = int(round(w * scale)), int(round(h * scale))
                im.convert('RGB').resize((nw, nh), Image.LANCZOS).save(dst, 'JPEG', quality=95)
                pts = pts * np.array([nw / w, nh / h], np.float32)
                w, h = nw, nh
            else:
                shutil.copyfile(f, dst)
        sha1 = hashlib.sha1(open(f, 'rb').read()).hexdigest()
        inside = int(((pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)).sum()) if len(pts) else 0
        np.save(os.path.join(out, 'points', rid + '.npy'), np.concatenate([pts, nearest_dis(pts)[:, None]], axis=1).astype(np.float32))
        recs.append(dict({'id': rid, 'file': 'images/%s.jpg' % rid, 'split': split, 'n': int(extra['count']) if count_only else int(len(pts)),
                          'w': w, 'h': h, 'scale': scale, 'mode': mode, 'sha1': sha1, 'points_inside': inside, 'count_only': count_only}, **extra))
        if len(recs) % 200 == 0:
            print(len(recs), 'images', flush=True)
    # validation split of the official training images, fixed once
    train = sorted(r['id'] for r in recs if r['split'] == 'train')
    rng = np.random.default_rng(C.SPLIT_SEED)
    val = set(np.array(train)[rng.permutation(len(train))[:int(round(C.VAL_FRACTION * len(train)))]].tolist())
    for r in recs:
        if r['id'] in val:
            r['split'] = 'val'
    counts = {s: sum(r['split'] == s for r in recs) for s in sorted({r['split'] for r in recs})}
    heads = {s: int(sum(r['n'] for r in recs if r['split'] == s)) for s in counts}
    man = {'name': name, 'source': os.path.abspath(src), 'max_side': MAX_SIDE, 'val_fraction': C.VAL_FRACTION, 'split_seed': C.SPLIT_SEED,
           'images': counts, 'heads': heads, 'resized': int(sum(r['scale'] != 1.0 for r in recs)),
           'duplicate_files': len(recs) - len({r['sha1'] for r in recs}), 'items': recs}
    json.dump(man, open(os.path.join(out, 'manifest.json'), 'w', encoding='utf-8'), indent=0)
    ns = np.array([r['n'] for r in recs])
    print('DONE', name, counts, 'heads', heads, 'count range %d..%d' % (ns.min(), ns.max()), 'resized', man['resized'],
          'duplicates', man['duplicate_files'], 'min side', min(min(r['w'], r['h']) for r in recs), flush=True)


if __name__ == '__main__':
    main()
