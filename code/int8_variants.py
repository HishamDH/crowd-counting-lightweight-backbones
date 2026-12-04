"""Two further 8-bit recipes for the exported first-seed models of Part B (added 2026-12-04 after the internal review).

The default recipe of efficiency.py (static QDQ quantization, per-channel weights, MinMax calibration of the activations on 64
training frames, every layer quantized) keeps the MAE within 5% for one model of eight. Two recipes that the quantization
literature uses against such losses are tried on the same exported files, calibration frames and test frames:
  percentile    the activation ranges are calibrated with the 99.999th percentile instead of the minimum and maximum;
  percentile_fp_ends  the same, with the first and the last convolution kept in floating point.
Reported: MAE on the test frames of Part B and the latency with four threads. Writes results/int8_variants.json.
Usage: python int8_variants.py [--models mnv2,mnv3,...]
"""
import argparse
import json
import os

import numpy as np
import onnx

import common as C
from efficiency import frame, ort_session, timed

H, W = json.load(open(os.path.join(C.RESULTS, 'efficiency.json')))['frame']      # the frame size of efficiency.py


def conv_nodes(path):
    g = onnx.load(path).graph
    return [n.name for n in g.node if n.op_type == 'Conv']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default=','.join(C.CORE))
    ap.add_argument('--calib', type=int, default=8)      # 8, not the 64 of efficiency.py: the percentile histograms of 64 frames of
    # 768 x 1024 needed more than 100 GB of memory for the MobileViT models (2026-12-04); the first 8 of the same 64 frames are used
    args = ap.parse_args()
    from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process
    data = 'shb'
    onnx_dir = os.path.join(C.RESULTS, 'onnx_' + data)
    out_path = os.path.join(C.RESULTS, 'int8_variants.json')
    res = json.load(open(out_path)) if os.path.exists(out_path) else {'models': {}}
    test = [r for r in C.items(data, 'test') if (r['h'], r['w']) == (H, W)]
    train = [r for r in C.items(data, 'train') if (r['h'], r['w']) == (H, W)]
    rng = np.random.default_rng(0)                      # the same calibration frames as efficiency.py
    calib = [train[i] for i in rng.permutation(len(train))[:args.calib]]
    gt = np.array([r['n'] for r in test], float)
    res['n_test_frames'], res['n_calibration_frames'] = len(test), len(calib)
    x = np.random.rand(1, 3, H, W).astype(np.float32)

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(calib)

        def get_next(self):
            q = next(self.it, None)
            return None if q is None else {'image': frame(data, q)}

    for key in [k for k in args.models.split(',') if k]:
        f32 = os.path.join(onnx_dir, key + '_fp32.onnx')
        pre = os.path.join(onnx_dir, key + '_pre_v.onnx')
        try:
            quant_pre_process(f32, pre)
        except Exception:  # noqa: BLE001
            pre = f32
        convs = conv_nodes(pre)
        r = res['models'].get(key, {})
        for name, excl in (('percentile', []), ('percentile_fp_ends', [convs[0], convs[-1]])):
            if 'mae' in r.get(name, {}):
                continue
            q8 = os.path.join(onnx_dir, '%s_int8_%s.onnx' % (key, name))
            try:
                quantize_static(pre, q8, Reader(), quant_format=QuantFormat.QDQ, per_channel=True, activation_type=QuantType.QUInt8,
                                weight_type=QuantType.QInt8, calibrate_method=CalibrationMethod.Percentile, nodes_to_exclude=excl,
                                extra_options={'CalibPercentile': 99.999})
                s = ort_session(q8, 4)
                pred = [float(s.run(None, {'image': frame(data, q)})[0].sum()) for q in test]
                r[name] = {'mae': float(np.abs(np.array(pred) - gt).mean()), 'cpu_4t': timed(lambda: s.run(None, {'image': x}), 5, 30),
                           'excluded_nodes': excl}
            except Exception as e:  # noqa: BLE001
                r[name] = {'error': repr(e)[:400]}
            res['models'][key] = r
            json.dump(res, open(out_path, 'w'), indent=1)
            print(key, name, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r[name].items() if k != 'cpu_4t'},
                  'ms %.1f' % r[name]['cpu_4t']['median_ms'] if 'cpu_4t' in r[name] else '', flush=True)
        if pre != f32 and os.path.exists(pre):
            os.remove(pre)
    print('INT8 VARIANTS DONE', flush=True)


if __name__ == '__main__':
    main()
