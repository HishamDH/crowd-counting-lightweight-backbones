"""Cost of every model and the effect of deployment steps: parameters, operations, file size, latency, and accuracy after ONNX export and INT8 quantisation.

Usage: python efficiency.py [--data shb] [--height 768 --width 1024] [--models mnv2,mnv3] [--seed 0] [--quick]

For each model, with the weights of results/<data>/<model>/s<seed>/best.pt:
  parameters; multiply-accumulate operations for one frame; latency of PyTorch on the GPU and of ONNX Runtime on the CPU
  (1 thread and 4 threads, 32-bit floats and 8-bit integers); file sizes; test MAE of the PyTorch model, of the exported
  ONNX model and of the quantised ONNX model on the test frames that have the given size.
Quantisation is static post-training quantisation (QDQ format, per-channel weights), calibrated on training frames only.
A step that fails for a model is recorded with its error message instead of being hidden.
Writes results/efficiency.json (results/efficiency_<data>.json for another dataset).
"""
import argparse
import json
import os
import platform
import time

import numpy as np
import torch

import common as C
import evaluate as E


class Deploy(torch.nn.Module):
    """What is exported: RGB image in [0, 1] -> normalisation -> density map."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer('mean', torch.tensor(model.mean).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(model.std).view(1, 3, 1, 1))

    def forward(self, x):
        return self.model((x - self.mean) / self.std)


def timed(fn, warm, runs):
    for _ in range(warm):
        fn()
    t = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        t.append(time.perf_counter() - t0)
    t = np.array(t) * 1000
    return {'median_ms': float(np.median(t)), 'p10_ms': float(np.percentile(t, 10)), 'p90_ms': float(np.percentile(t, 90)), 'runs': runs}


def ort_session(path, threads):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(path, so, providers=['CPUExecutionProvider'])


def frame(name, rec):
    return (C.load_image(name, rec).astype(np.float32) / 255).transpose(2, 0, 1)[None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='shb')
    ap.add_argument('--height', type=int, default=768)
    ap.add_argument('--width', type=int, default=1024)
    ap.add_argument('--models', default=','.join(C.MODELS))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--calib', type=int, default=64)
    ap.add_argument('--quick', action='store_true', help='few timing runs and few test frames (dry run)')
    ap.add_argument('--untrained', action='store_true', help='dry run of export and quantisation with the pretrained backbone and a random decoder')
    args = ap.parse_args()
    if args.untrained:
        args.quick = True
    H, W = args.height, args.width
    out_path = os.path.join(C.RESULTS, 'efficiency.json' if args.data == 'shb' else 'efficiency_%s.json' % args.data)
    onnx_dir = os.path.join(C.RESULTS, 'onnx_' + args.data)
    os.makedirs(onnx_dir, exist_ok=True)
    res = json.load(open(out_path)) if os.path.exists(out_path) else {'models': {}}
    import onnxruntime as ort
    import psutil
    use_gpu = C.gpu_ok()
    res['machine'] = {'cpu': platform.processor(), 'physical_cores': psutil.cpu_count(logical=False), 'logical_cores': psutil.cpu_count(),
                      'gpu': torch.cuda.get_device_name(0) if use_gpu else None, 'torch': torch.__version__,
                      'onnxruntime': ort.__version__, 'os': platform.platform()}
    res['frame'] = [H, W]
    res['data'] = args.data
    test = [r for r in C.items(args.data, 'test') if (r['h'], r['w']) == (H, W)]
    train = [r for r in C.items(args.data, 'train') if (r['h'], r['w']) == (H, W)]
    if args.quick:
        test = test[:6]
    rng = np.random.default_rng(0)
    calib = [train[i] for i in rng.permutation(len(train))[:args.calib]]
    res['n_test_frames'], res['n_calibration_frames'] = len(test), len(calib)
    gt = np.array([r['n'] for r in test], float)
    warm, runs = (2, 5) if args.quick else (5, 30)
    x_cpu = torch.rand(1, 3, H, W)
    for key in [k for k in args.models.split(',') if k]:
        if key in res['models'] and not args.quick:
            continue
        run = os.path.join(C.RESULTS, args.data, key, 's%d' % args.seed)
        if args.untrained:
            model = C.Counter(key, pretrained=True).eval()
        elif not os.path.exists(os.path.join(run, 'best.pt')):
            print('no weights for', key)
            continue
        else:
            model, _ = E.load_run(run, 'cpu')
        n_train = C.count_parameters(model)
        # networks trained with parallel branches (FastViT) are merged into their single-branch inference form, as their authors intend
        from timm.utils.model import reparameterize_model
        model.backbone = reparameterize_model(model.backbone)
        dep = Deploy(model).eval()
        r = {'name': C.MODELS[key]['name'], 'family': C.MODELS[key]['family'], 'parameters': C.count_parameters(model),
             'parameters_training': n_train, 'backbone_parameters': C.count_parameters(model.backbone), 'errors': {}}
        from torch.utils.flop_counter import FlopCounterMode
        # the unit of the counter differs between PyTorch versions (this one reports two operations per multiply-accumulate),
        # so it is calibrated on a convolution whose multiply-accumulate count is known by hand
        probe = torch.nn.Conv2d(3, 8, 3, bias=False)
        with torch.no_grad(), FlopCounterMode(display=False) as fc0:
            probe(torch.zeros(1, 3, 10, 10))
        per_mac = fc0.get_total_flops() / (8 * 8 * 8 * 27)
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            dep(x_cpu)
        r['gmacs'] = fc.get_total_flops() / per_mac / 1e9
        r['counter_units_per_mac'] = per_mac
        # PyTorch on the GPU
        if use_gpu:
            g = dep.cuda()
            xg = x_cpu.cuda()

            def f_gpu():
                with torch.no_grad():
                    g(xg)
                torch.cuda.synchronize()

            r['gpu_torch'] = timed(f_gpu, 10, 50 if not args.quick else 5)
            torch.cuda.reset_peak_memory_stats()
            f_gpu()
            r['gpu_peak_mb'] = torch.cuda.max_memory_allocated() / 2 ** 20
            with torch.no_grad():
                r['mae_torch'] = C.mae_rmse(gt, [float(g(torch.from_numpy(frame(args.data, q)).cuda()).sum()) for q in test])[0]
            dep.cpu()
            torch.cuda.empty_cache()
        # ONNX export (fixed frame size)
        f32 = os.path.join(onnx_dir, key + '_fp32.onnx')
        i8 = os.path.join(onnx_dir, key + '_int8.onnx')
        try:
            torch.onnx.export(dep, x_cpu, f32, input_names=['image'], output_names=['density'], opset_version=17, dynamo=False)
            r['onnx_fp32_mb'] = os.path.getsize(f32) / 2 ** 20
            for th in (1, 4):
                s = ort_session(f32, th)
                xn = x_cpu.numpy()
                r['cpu_fp32_%dt' % th] = timed(lambda: s.run(None, {'image': xn}), warm, runs)
            s = ort_session(f32, 4)
            r['mae_onnx_fp32'] = C.mae_rmse(gt, [float(s.run(None, {'image': frame(args.data, q)})[0].sum()) for q in test])[0]
        except Exception as e:  # noqa: BLE001
            r['errors']['onnx_fp32'] = repr(e)[:400]
        if 'onnx_fp32' not in r['errors']:
            try:
                from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
                from onnxruntime.quantization.shape_inference import quant_pre_process

                class Reader(CalibrationDataReader):
                    def __init__(self):
                        self.it = iter(calib)

                    def get_next(self):
                        q = next(self.it, None)
                        return None if q is None else {'image': frame(args.data, q)}

                pre = os.path.join(onnx_dir, key + '_pre.onnx')
                try:
                    quant_pre_process(f32, pre)
                except Exception:  # noqa: BLE001
                    pre = f32
                quantize_static(pre, i8, Reader(), quant_format=QuantFormat.QDQ, per_channel=True, activation_type=QuantType.QUInt8,
                                weight_type=QuantType.QInt8)
                r['onnx_int8_mb'] = os.path.getsize(i8) / 2 ** 20
                for th in (1, 4):
                    s = ort_session(i8, th)
                    xn = x_cpu.numpy()
                    r['cpu_int8_%dt' % th] = timed(lambda: s.run(None, {'image': xn}), warm, runs)
                s = ort_session(i8, 4)
                pred = [float(s.run(None, {'image': frame(args.data, q)})[0].sum()) for q in test]
                r['mae_onnx_int8'] = C.mae_rmse(gt, pred)[0]
                if not args.quick:
                    np.savez_compressed(os.path.join(run, 'pred_%s_int8.npz' % args.data), ids=np.array([q['id'] for q in test]), gt=gt, pred=np.array(pred))
                if pre != f32 and os.path.exists(pre):
                    os.remove(pre)
            except Exception as e:  # noqa: BLE001
                r['errors']['onnx_int8'] = repr(e)[:400]
        res['models'][key] = r
        if not args.quick:
            json.dump(res, open(out_path, 'w'), indent=1)
        print(key, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if not isinstance(v, dict) or k == 'errors'}), flush=True)
        for k in ('gpu_torch', 'cpu_fp32_1t', 'cpu_fp32_4t', 'cpu_int8_1t', 'cpu_int8_4t'):
            if k in r:
                print('   %-12s %8.1f ms' % (k, r[k]['median_ms']), flush=True)
    if args.quick:
        json.dump(res, open(out_path.replace('.json', '_quick.json'), 'w'), indent=1)
    elif args.data == 'shb':
        open(os.path.join(C.RESULTS, 'efficiency_done.txt'), 'w').write('models: %s\n' % ' '.join(res['models']))
    print('EFFICIENCY DONE', flush=True)


if __name__ == '__main__':
    main()
