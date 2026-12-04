"""CPU probe: which timm backbones give stride 8/16/32 feature maps at arbitrary input sizes (no weights downloaded)."""
import sys
import time

import timm
import torch

CANDIDATES = [
    'mobilenetv2_100', 'mobilenetv3_large_100', 'efficientnet_b0', 'mobilenetv4_conv_small', 'mobilenetv4_conv_medium',
    'mobilenetv4_hybrid_medium', 'mobilevit_xs', 'mobilevit_s', 'mobilevitv2_100', 'efficientformer_l1', 'efficientformerv2_s1',
    'efficientvit_b0', 'efficientvit_b1', 'repvit_m1_0', 'fastvit_t8', 'fastvit_t12', 'edgenext_small', 'ghostnetv2_100',
    'vgg19', 'vgg16_bn', 'vgg19_bn', 'resnet50',
]
names = sys.argv[1:] or CANDIDATES
torch.set_num_threads(4)
for n in names:
    try:
        m = timm.create_model(n, pretrained=False, features_only=True)
        m.eval()
        info = m.feature_info
        red, ch = info.reduction(), info.channels()
        p = sum(q.numel() for q in m.parameters()) / 1e6
        line = '%-28s params %6.2fM  reductions %s channels %s' % (n, p, red, ch)
        for hw in ((384, 512), (768, 1024), (416, 608)):
            try:
                t0 = time.time()
                with torch.no_grad():
                    f = m(torch.zeros(1, 3, *hw))
                line += ' | %dx%d ok %s %.2fs' % (hw[0], hw[1], [tuple(x.shape[2:]) for x in f[-3:]], time.time() - t0)
            except Exception as e:  # noqa: BLE001
                line += ' | %dx%d FAIL %s' % (hw[0], hw[1], str(e).splitlines()[0][:80])
        print(line, flush=True)
    except Exception as e:  # noqa: BLE001
        print('%-28s BUILD FAIL %s' % (n, str(e).splitlines()[0][:120]), flush=True)
tags = {}
for n in names:
    try:
        tags[n] = timm.list_pretrained(n + '*')[:6]
    except Exception:  # noqa: BLE001
        tags[n] = []
for n, t in tags.items():
    print('TAGS %-26s %s' % (n, t))
