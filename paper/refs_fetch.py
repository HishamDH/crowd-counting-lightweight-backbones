"""Fetch the bibliographic record of every candidate reference from Crossref (by DOI, else by title) and from arXiv.

No personal data is sent. Output: refs_records.json (one record per key) and a printed summary.
Usage: python refs_fetch.py [key ...]      without keys, every candidate that has no stored record yet is fetched.
"""
import difflib
import io
import json
import os
import re
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'refs_records.json')
UA = {'User-Agent': 'reference-checker/1.0'}
sys.stdout.reconfigure(encoding='utf-8')

# key: (title to look for, DOI or None, arXiv id or None)
CAND = {
    # crowd counting: foundations, datasets, surveys
    'mcnn': ('Single-image crowd counting via multi-column convolutional neural network', '10.1109/CVPR.2016.70', None),
    'csrnet': ('CSRNet: Dilated convolutional neural networks for understanding the highly congested scenes', '10.1109/CVPR.2018.00120', None),
    'qnrf': ('Composition loss for counting, density map estimation and localization in dense crowds', '10.1007/978-3-030-01216-8_33', None),
    'bl': ('Bayesian loss for crowd count estimation with point supervision', '10.1109/ICCV.2019.00624', None),
    'dmcount': ('Distribution matching for crowd counting', None, '2009.13077'),
    'survey2018': ('A survey of recent advances in CNN-based single image crowd counting and density estimation', '10.1016/j.patrec.2017.07.007', None),
    'khan2023': ('Revisiting crowd counting: State-of-the-art, trends, and future perspectives', '10.1016/j.imavis.2022.104597', None),
    'jhu': ('JHU-CROWD++: Large-scale crowd counting dataset and a benchmark method', '10.1109/TPAMI.2020.3035969', None),
    'nwpu': ('NWPU-Crowd: A large-scale benchmark for crowd counting and localization', '10.1109/TPAMI.2020.3013269', None),
    'mall': ('Feature mining for localised crowd counting', '10.5244/C.26.21', None),
    'cc50': ('Multi-source multi-scale counting in extremely dense crowd images', '10.1109/CVPR.2013.329', None),
    'p2pnet': ('Rethinking counting and localization in crowds: A purely point-based framework', '10.1109/ICCV48922.2021.00335', None),
    'clipebc': ('CLIP-EBC: CLIP can count accurately through enhanced blockwise classification', '10.1109/ICME59968.2025.11209839', None),
    # lightweight counters
    'mobilecount': ('MobileCount: An efficient encoder-decoder framework for real-time crowd counting', '10.1016/j.neucom.2020.05.056', None),
    'skt': ('Efficient crowd counting via structured knowledge transfer', '10.1145/3394171.3413938', None),
    'sanet': ('Scale aggregation network for accurate and efficient crowd counting', '10.1007/978-3-030-01228-1_45', None),
    'lwcount': ('Lw-Count: An effective lightweight encoding-decoding crowd counting network', '10.1109/TCSVT.2022.3171235', None),
    'pddnet': ('PDDNet: lightweight congested crowd counting via pyramid depth-wise dilated convolution', '10.1007/s10489-022-03967-6', None),
    'lcdnet': ('LCDnet: a lightweight crowd density estimation model for real-time video surveillance', '10.1007/s11554-023-01286-8', None),
    'tinycount': ('TinyCount: an efficient crowd counting network for intelligent surveillance', '10.1007/s11554-024-01531-8', None),
    'ffnet': ('The effectiveness of a simplified model structure for crowd counting', '10.1109/TIM.2025.3554288', None),
    'zip': ('ZIP: Scalable crowd counting via zero-inflated Poisson modeling', None, '2506.19955'),
    'asfnet': ('A lightweight feature fusion architecture for resource-constrained crowd counting', None, '2401.05968'),
    'zhao2025': ('Real-time crowd counting for embedded systems with lightweight architecture', None, '2510.13250'),
    'khan2025': ('Crowd counting at the edge using weighted knowledge distillation', '10.1038/s41598-025-90750-5', None),
    'wang2021': ('Edge computing-enabled crowd density estimation based on lightweight convolutional neural network', '10.1109/ISC253183.2021.9562877', None),
    'constantinou2025': ('A lightweight and efficient convolutional neural network for crowd counting', '10.1109/IPAS63548.2025.10924561', None),
    'shen2025': ('A lightweight object counting network based on density map knowledge distillation', '10.1109/TCSVT.2024.3469933', None),
    # benchmarks, protocol, generalisation, robustness
    'crowdcc': ('CrowdCC: Jointly benchmarking corruption robustness and deployment quantization in crowd counting', None, '2610.36340'),
    'c3': ('C^3 Framework: An open-source PyTorch code for crowd counting', None, '1907.02724'),
    'bob': ('Battle of the backbones: A large-scale comparison of pretrained models across computer vision tasks', '10.52202/075280-1277', None),
    'dccus': ('Domain-general crowd counting in unseen scenarios', '10.1609/aaai.v37i1.25131', None),
    'mpcount': ('Single domain generalization for crowd counting', None, '2403.09124'),
    'awcc': ('Counting crowds in bad weather', '10.1109/ICCV51070.2023.02130', None),
    'hendrycks2019': ('Benchmarking neural network robustness to common corruptions and perturbations', None, '1903.12261'),
    'shivapuja2022': ('Counting in the 2020s: Binned representations and inclusive performance measures for deep crowd counting approaches', None, '2204.04653'),
    'bouthillier2021': ('Accounting for variance in machine learning benchmarks', None, '2103.03098'),
    'picard2021': ('Torch.manual_seed(3407) is all you need: On the influence of random seeds in deep learning architectures for computer vision', None, '2109.08203'),
    # backbones and building blocks
    'mnv2': ('MobileNetV2: Inverted residuals and linear bottlenecks', '10.1109/CVPR.2018.00474', None),
    'mnv3': ('Searching for MobileNetV3', '10.1109/ICCV.2019.00140', None),
    'effnet': ('EfficientNet: Rethinking model scaling for convolutional neural networks', None, '1905.11946'),
    'mnv4': ('MobileNetV4: Universal models for the mobile ecosystem', '10.1007/978-3-031-73661-2_5', None),
    'mobilevit': ('MobileViT: Light-weight, general-purpose, and mobile-friendly vision transformer', None, '2110.02178'),
    'efficientvit': ('EfficientViT: Lightweight multi-scale attention for high-resolution dense prediction', '10.1109/ICCV51070.2023.01587', None),
    'fastvit': ('FastViT: A fast hybrid vision transformer using structural reparameterization', '10.1109/ICCV51070.2023.00532', None),
    'efficientformer': ('EfficientFormer: Vision transformers at MobileNet speed', None, '2206.01191'),
    'efficientformerv2': ('Rethinking vision transformers for MobileNet size and speed', '10.1109/ICCV51070.2023.01549', None),
    'vgg': ('Very deep convolutional networks for large-scale image recognition', None, '1409.1556'),
    'imagenet': ('ImageNet: A large-scale hierarchical image database', '10.1109/CVPR.2009.5206848', None),
    'fpn': ('Feature pyramid networks for object detection', '10.1109/CVPR.2017.106', None),
    'adamw': ('Decoupled weight decay regularization', None, '1711.05101'),
    'pytorch': ('PyTorch: An imperative style, high-performance deep learning library', None, '1912.01703'),
    'jacob2018': ('Quantization and training of neural networks for efficient integer-arithmetic-only inference', '10.1109/CVPR.2018.00286', None),
    'shi2016': ('Edge computing: Vision and challenges', '10.1109/JIOT.2016.2579198', None),
    'game': ('Extremely overlapping vehicle counting', '10.1007/978-3-319-19390-8_48', None),
    'ioffe2015': ('Batch normalization: Accelerating deep network training by reducing internal covariate shift', None, '1502.03167'),
    'wu2018gn': ('Group normalization', '10.1007/978-3-030-01261-8_1', '1803.08494'),
    'wu2021batch': ('Rethinking "batch" in BatchNorm', None, '2105.07576'),
    'schneider2020': ('Improving robustness against common corruptions by covariate shift adaptation', None, '2006.16971'),
    'musgrave2020': ('A metric learning reality check', '10.1007/978-3-030-58595-2_41', '2003.08505'),
    'nagel2019': ('Data-free quantization through weight equalization and bias correction', '10.1109/ICCV.2019.00141', '1906.04721'),
    'krishnamoorthi2018': ('Quantizing deep convolutional networks for efficient inference: A whitepaper', None, '1806.08342'),
    # statistics
    'wilcoxon1945': ('Individual comparisons by ranking methods', '10.2307/3001968', None),
    'efron1979': ('Bootstrap methods: Another look at the jackknife', '10.1214/aos/1176344552', None),
    'holm1979': ('A simple sequentially rejective multiple test procedure', None, None),
    # Hajj
    'bhuiyan2022': ('Crowd density estimation using deep learning for Hajj pilgrimage video analytics', '10.12688/f1000research.73156.2', None),
    'hajjv2': ('Hybrid classifiers for spatio-temporal abnormal behavior detection, tracking, and recognition in massive Hajj crowds', '10.3390/electronics12051165', None),
    'hajjcount': ('HAJJv2-CrowdCount: Zero-shot benchmark for dense crowd counting', None, '2607.07322'),
    'shah2024': ('Enhancing Hajj and Umrah rituals and crowd management through AI technologies: A comprehensive survey of applications and future directions', '10.1109/ACCESS.2024.3487923', None),
    # doctor's round, 2026-12-20 (candidates in new_refs_candidates.json)
    'gcc2019': ('Learning from synthetic data for crowd counting in the wild', '10.1109/CVPR.2019.00839', '1903.03303'),
    'hendrycks2021': ('The many faces of robustness: A critical analysis of out-of-distribution generalization', '10.1109/ICCV48922.2021.00823', '2006.16241'),
    'helbing2007': ('Dynamics of crowd disasters: An empirical study', '10.1103/physreve.75.046109', None),
    'johansson2008': ('FROM CROWD DYNAMICS TO CROWD SAFETY: A VIDEO-BASED ANALYSIS', '10.1142/s0219525908001854', None),
    'feliciani2023': ('Trends in crowd accidents based on an analysis of press reports', '10.1016/j.ssci.2023.106174', None),
    'memish2019': ('Mass gatherings medicine: public health issues arising from mass gathering religious and sporting events', '10.1016/s0140-6736(19)30501-x', None),
    'chan2008': ('Privacy preserving crowd monitoring: Counting people without people models or tracking', '10.1109/cvpr.2008.4587569', None),
    'dollar2012': ('Pedestrian Detection: An Evaluation of the State of the Art', '10.1109/tpami.2011.155', None),
    'ryan2015': ('An evaluation of crowd counting methods, features and regression models', '10.1016/j.cviu.2014.07.008', None),
    'zhang2015': ('Cross-scene crowd counting via deep convolutional neural networks', '10.1109/cvpr.2015.7298684', None),
    'wan2021': ('A Generalized Loss Function for Crowd Counting and Localization', '10.1109/cvpr46437.2021.00201', None),
    'lin2022': ('Boosting Crowd Counting via Multifaceted Attention', '10.1109/cvpr52688.2022.01901', None),
    'han2023': ('STEERER: Resolving Scale Variations for Counting and Localization via Selective Inheritance Learning', '10.1109/iccv51070.2023.01997', None),
    'liang2022cltr': ('An End-to-End Transformer Model for Crowd Localization', '10.1007/978-3-031-19769-7_3', '2202.13065'),
    'deng2023': ('Deep learning in crowd counting: A survey', '10.1049/cit2.12241', None),
    'gao2025': ('A survey of deep learning methods for density estimation and crowd counting', '10.1007/s44336-024-00011-8', None),
    'wang2024dkd': ('Efficient Crowd Counting via Dual Knowledge Distillation', '10.1109/tip.2023.3343609', None),
    'jiang2021': ('ShuffleCount: Task-Specific Knowledge Distillation for Crowd Counting', '10.1109/icip42928.2021.9506698', None),
    'li2025': ('Lightweight Dynamic Convolutional Network for Crowd Counting Based on Curriculum Reinforcement Learning', '10.1109/tai.2025.3566923', None),
    'hu2025': ('Lightweight Multiscale Perception and Global Context Guidance Network for Crowd Counting in Congested Scene', '10.1109/tim.2025.3588967', None),
    'felemban2020': ('Digital Revolution for Hajj Crowd Management: A Technology Survey', '10.1109/access.2020.3037396', None),
    'bhuiyan2022peerj': ('A deep crowd density classification model for Hajj pilgrimage using fully convolutional neural network', '10.7717/peerj-cs.895', None),
    'alsabei2025': ('Enhancing Crowd Safety at Hajj: Real-Time Detection of Abnormal Behavior Using YOLOv9', '10.1109/access.2025.3545256', None),
    'hussain2011': ('CDES: A pixel-based crowd density estimation system for Masjid al-Haram', '10.1016/j.ssci.2011.01.005', None),
    'zhou2019': ('Edge Intelligence: Paving the Last Mile of Artificial Intelligence With Edge Computing', '10.1109/jproc.2019.2918951', None),
    'chen2019': ('Deep Learning With Edge Computing: A Review', '10.1109/jproc.2019.2921977', None),
    'han2016': ('Deep Compression: Compressing Deep Neural Networks with Pruning, Trained Quantization and Huffman Coding', None, '1510.00149'),
    'howard2017': ('MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications', None, '1704.04861'),
    'lipton2019': ('Troubling Trends in Machine Learning Scholarship', '10.1145/3317287.3328534', None),
    'henderson2018': ('Deep Reinforcement Learning That Matters', '10.1609/aaai.v32i1.11694', None),
    'dodge2019': ('Show Your Work: Improved Reporting of Experimental Results', '10.18653/v1/d19-1224', None),
    'gundersen2018': ('State of the Art: Reproducibility in Artificial Intelligence', '10.1609/aaai.v32i1.11503', None),
    'melis2018': ('On the State of the Art of Evaluation in Neural Language Models', None, '1707.05589'),
    'lucic2018': ('Are GANs Created Equal? A Large-Scale Study', None, '1711.10337'),
    'kapoor2023': ('Leakage and the reproducibility crisis in machine-learning-based science', '10.1016/j.patter.2023.100804', None),
}


def get(url):
    err = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            err = e
            time.sleep(3 + 4 * attempt)
    raise err


def norm(s):
    s = unicodedata.normalize('NFKD', s or '').encode('ascii', 'ignore').decode()
    return re.sub(r'[^a-z0-9]+', ' ', s.lower()).strip()


def crossref_record(it, title):
    yrs = {}
    for f in ('published-print', 'published-online', 'published', 'issued'):
        dp = (it.get(f) or {}).get('date-parts') or [[None]]
        if dp[0][0]:
            yrs[f] = dp[0][0]
    ev = it.get('event') or {}
    return {'score': round(difflib.SequenceMatcher(None, norm(title), norm((it.get('title') or [''])[0])).ratio(), 2),
            'title': (it.get('title') or [''])[0], 'years': yrs,
            'authors': [(a.get('given', '') + ' ' + a.get('family', '')).strip() for a in it.get('author', [])],
            'container': (it.get('container-title') or [''])[0], 'volume': it.get('volume'), 'issue': it.get('issue'),
            'page': it.get('page'), 'article_number': it.get('article-number'), 'doi': it.get('DOI'), 'type': it.get('type'),
            'publisher': it.get('publisher'), 'event': ev.get('name'), 'event_location': ev.get('location')}


def fetch(key):
    title, doi, arx = CAND[key]
    res = {'wanted_title': title, 'fetched': time.strftime('%Y-%m-%d')}
    try:
        if doi:
            try:
                res['crossref'] = crossref_record(json.loads(get('https://api.crossref.org/works/' + urllib.parse.quote(doi)))['message'], title)
            except Exception as e:  # noqa: BLE001
                res['doi_error'] = repr(e)[:120]
        if 'crossref' not in res:
            items = json.loads(get('https://api.crossref.org/works?rows=5&query.bibliographic=' + urllib.parse.quote(title)))['message']['items']
            res['crossref_search'] = sorted((crossref_record(it, title) for it in items), key=lambda r: -r['score'])[:2]
        if arx:
            a = '{http://www.w3.org/2005/Atom}'
            e = ET.fromstring(get('http://export.arxiv.org/api/query?id_list=' + arx)).find(a + 'entry')
            jr = e.find('{http://arxiv.org/schemas/atom}journal_ref')
            cm = e.find('{http://arxiv.org/schemas/atom}comment')
            t = ' '.join(e.find(a + 'title').text.split())
            res['arxiv'] = {'id': arx, 'title': t, 'year': e.find(a + 'published').text[:4], 'updated': e.find(a + 'updated').text[:10],
                            'authors': [x.find(a + 'name').text for x in e.findall(a + 'author')], 'journal_ref': jr.text if jr is not None else '',
                            'comment': cm.text if cm is not None else '',
                            'score': round(difflib.SequenceMatcher(None, norm(title), norm(t)).ratio(), 2)}
            time.sleep(3.2)
        time.sleep(0.5)
    except Exception as e:  # noqa: BLE001
        res['error'] = repr(e)[:200]
    return res


if __name__ == '__main__':
    out = json.load(io.open(OUT, encoding='utf-8')) if os.path.exists(OUT) else {}
    keys = sys.argv[1:] or [k for k in CAND if k not in out or 'error' in out[k]]
    for key in keys:
        out[key] = fetch(key)
        print(key, '->', json.dumps({k: v for k, v in out[key].items() if k != 'wanted_title'}, ensure_ascii=False)[:700], flush=True)
        json.dump(out, io.open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('FETCH DONE', len(out), 'records', flush=True)
