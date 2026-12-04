"""Download the public datasets into _data/ (archives are kept as downloaded). Sources and terms: paper/survey_datasets.md.

Usage: python get_data.py [name ...]      names: sht mall cc50 hajj_counts qnrf jhu hajjv2 (default: all, in this order)
No account or key is used. Each dataset is for academic, non-commercial use and is not redistributed with this project.
"""
import os
import sys

import common as C
from fetch import fetch

SOURCES = {
    'sht': [('https://www.dropbox.com/scl/fi/dkj5kulc9zj0rzesslck8/ShanghaiTech_Crowd_Counting_Dataset.zip?rlkey=ymbcj50ac04uvqn8p49j9af5f&dl=1',
             'sht/ShanghaiTech_Crowd_Counting_Dataset.zip')],
    'mall': [('https://personal.ie.cuhk.edu.hk/~ccloy/files/datasets/mall_dataset.zip', 'mall/mall_dataset.zip')],
    'cc50': [('https://www.crcv.ucf.edu/data/ucf-cc-50/UCFCrowdCountingDataset_CVPR13.rar', 'cc50/UCFCrowdCountingDataset_CVPR13.rar')],
    'hajj_counts': [('https://raw.githubusercontent.com/reem-8899/HAJJv2-CrowdCount/main/README.md', 'hajj_counts/README.md'),
                    ('https://raw.githubusercontent.com/reem-8899/HAJJv2-CrowdCount/main/annotations/test_counts.csv', 'hajj_counts/test_counts.csv'),
                    ('https://raw.githubusercontent.com/reem-8899/HAJJv2-CrowdCount/main/annotations/train_counts.csv', 'hajj_counts/train_counts.csv')],
    'qnrf': [('https://www.crcv.ucf.edu/data/ucf-qnrf/UCF-QNRF_ECCV18.zip', 'qnrf/UCF-QNRF_ECCV18.zip')],
    'jhu': [('https://www.kaggle.com/api/v1/datasets/download/hibafathi/jhu-crowd-v2-0', 'jhu/jhu-crowd-v2-0.zip')],
    'hajjv2': [('https://github.com/KAU-Smart-Crowd/HAJJv2_dataset/releases/download/v1.0.0/HAJJv2.Dataset.rar', 'hajjv2/HAJJv2.Dataset.rar')],
}

if __name__ == '__main__':
    ok = True
    for name in (sys.argv[1:] or list(SOURCES)):
        for url, rel in SOURCES[name]:
            ok &= fetch(url, os.path.join(C.RAW, rel))
    print('ALL DONE' if ok else 'SOME FAILED', flush=True)
