# Public crowd-counting datasets: verified download survey

Checked on 2026-11-15 from a Windows laptop. Every URL marked "tested" was requested with HTTP HEAD (or GET with `Range: bytes=0-0` when HEAD was refused) from system Python (urllib). "Size" is the `Content-Length` (or `Content-Range` total) the server returned. No dataset archive was downloaded; only small text files (README, licence pages, file listings, one 1.4 MB annotation zip) were saved under `_data/_probe`. No login, no account, no terms accepted.

Legend for the verdict:
- **OK**: public, no approval step, terms allow academic research and publication (with citation). Non-commercial clauses do not block a university paper.
- **Unclear**: data is reachable but the licence is missing, "TBC", or the copy has doubtful provenance.
- **Avoid**: not public, approval needed, dead link, or the copy lacks point annotations.

Facts marked *(verify after download)* come from community loaders or papers, not from a file I opened.

---

## 0. Tools on this machine

| Check | Result |
|---|---|
| `where kaggle` | not found |
| `%USERPROFILE%\.kaggle\kaggle.json` | does not exist |
| system `python` (3.14.3): `import kagglehub` / `import gdown` | both `ModuleNotFoundError` |
| MSCS824 venv python: `import kagglehub` / `import gdown` | both `ModuleNotFoundError` |
| `huggingface_hub` | present in both (1.13.0) |
| `requests` under `python -I` | not importable (urllib works) |

What this means in practice (all tested in this survey):
- **Kaggle public datasets download without a token** through `https://www.kaggle.com/api/v1/datasets/download/<owner>/<slug>`: the endpoint answers with a redirect to a signed Google Cloud Storage URL (HTTP 206 on a range request). Single-file downloads (`.../download/<owner>/<slug>/<path>`) return 404 without a token, so only the whole bundle is available.
- **Google Drive single files** download without gdown via `https://drive.usercontent.google.com/download?id=<ID>&export=download&confirm=t` (tested: returns the file with its real size). Drive **folders** still need gdown (`gdown --folder`), which is not installed.
- **Hugging Face public datasets** need no token (`huggingface_hub.snapshot_download` or plain `resolve/main/<file>` URLs; tested).

Sibling project `MSCS824_AI_Project/3_WORKING_FILES_DO_NOT_SUBMIT/code/get_external.py`: it uses only urllib and `huggingface_hub.snapshot_download`, with no account or key: Hugging Face (`gfbati/soda`), Mendeley Data public API, a UCI zip, the Zenodo records API, and Kaggle via the public endpoint `https://www.kaggle.com/api/v1/datasets/download/<ref>` without a token. The same routes work for the crowd datasets below.

---

## 1. ShanghaiTech Part A / Part B (Zhang et al., CVPR 2016)

- **Official route**: GitHub `desenzhou/ShanghaiTechDataset` (author of MCNN code) lists Dropbox and Baidu.
  - Tested: `https://www.dropbox.com/scl/fi/dkj5kulc9zj0rzesslck8/ShanghaiTech_Crowd_Counting_Dataset.zip?rlkey=ymbcj50ac04uvqn8p49j9af5f&dl=1` -> **200, 174,398,901 bytes**, no login.
  - Baidu: `https://pan.baidu.com/s/1xJnhmJbwPdnNKBM1K6F1Cg?pwd=iga3` (not tested; Baidu needs an account for large files).
  - The old MCNN-era Dropbox `https://www.dropbox.com/s/fipgjqxl7uj8hd5/ShanghaiTech.zip?dl=1` -> 200 but returns an HTML page, not a zip (**dead**).
- **Kaggle mirror**: `tthien/shanghaitech` (16k downloads). Tested `https://www.kaggle.com/api/v1/datasets/download/tthien/shanghaitech` -> **206, bundle 348,994,252 bytes**, no token. File listing (Kaggle API): `ShanghaiTech/part_A/{train_data,test_data}/{images,ground-truth}` with 300/182 images and matching `.mat`; `part_B` 400/316; plus a duplicate folder `shanghaitech_h5_empty/` (why the bundle is twice the official size). Kaggle licence field: "Unknown".
- **Images**: Part A 482 (300 train / 182 test), Part B 716 (400 / 316); 330,165 heads.
- **Annotation format**: one `GT_IMG_<n>.mat` per image in `ground-truth/`; points in `image_info{1,1}{1,1}.location` (N x 2, x,y) and `number` *(verify after download)*.
- **Licence**: the official GitHub repo carries `BSD 2-Clause License` / "Copyright (c) 2017, Desen Zhou" (https://raw.githubusercontent.com/desenzhou/ShanghaiTechDataset/master/LICENSE). The images themselves come from the Internet (Part A) and Shanghai streets (Part B); no separate image licence is published.
- **Hugging Face copies** (none needed):
  - `KTAEHWA/shanghaitech-crowd-counting`: parquet with image + `count` + a path string only; **no point coordinates** -> avoid for density maps.
  - `123zdm/ShanghaiTech`: split `shanghaitech.tar.gz.aa..ag` (7.07 GB with a `.pth` checkpoint), no README -> **doubtful provenance**.
  - `Bach8/crowd-counting-mixed-dataset`: re-processed mix (SHT, FDST, Mall, Beijing-BRT) with `.h5`/`.npy` density maps, no README -> doubtful.
  - `rootstrap-org/crowd-counting`: 12 ground-truth files only (sample).
- **Verdict: OK.** Use the official Dropbox zip (smallest, author-hosted). Cite Zhang et al. CVPR 2016.

## 2. UCF-QNRF (Idrees et al., ECCV 2018)

- **Official**: page `https://www.crcv.ucf.edu/data/ucf-qnrf/`; zip tested `https://www.crcv.ucf.edu/data/ucf-qnrf/UCF-QNRF_ECCV18.zip` -> **200, 4,552,702,871 bytes (4.24 GiB), application/zip**, no login, no form.
- **Images**: 1,535 (1,201 train / 334 test), 1,251,642 head points.
- **Format**: `Train/img_XXXX.jpg` + `img_XXXX_ann.mat` (variable `annPoints`, N x 2) *(verify after download)*. Kaggle listing of the mirror confirms `UCF-QNRF_ECCV18/{Train,Test}` with `.jpg` + `.mat` pairs (2,402 + 668 files).
- **Terms**: the CRCV page shows **no licence or terms text** (checked 2026-11-15). Standard practice is research use with citation.
- **Kaggle mirror**: `faihajalamtopu/ucf-qnrf` -> 206, 4,556,279,895 bytes; the uploader writes "I am not the owner of the dataset"; its "Apache 2.0" tag is not the authors' licence. `kokunsyu/ucf-qnrf-eccv18` has a CDLA tag (also not authoritative). Prefer the official zip.
- **Hugging Face**: no mirror found (search "qnrf" returned 0).
- **Hajj content (exact quote)**: "The images for the dataset were collected from three sources: Flickr, Web Search and the Hajj footage." (Idrees et al., ECCV 2018, Sec. 4, p. 7, https://arxiv.org/pdf/1808.01050). The same section gives the split by source [Flickr, Web, Hajj]: train [1078, 84, 39], test [306, 21, 7], so **46 Hajj images in total**. The release names files `img_XXXX` only; no per-image source flag is visible in the listing, so the Hajj subset cannot be isolated from the release itself.
- **Verdict: OK** (research use, cite; no explicit licence, so say "used under the authors' research distribution").

## 3. JHU-CROWD++ (Sindagi, Yasarla, Patel; ICCV 2019 / TPAMI 2020)

- **Official page**: `http://www.crowd-counting.com/` -> 200 (HTTPS has a wrong certificate; use HTTP). The "Download" modal links three hosts:
  - Dropbox `https://www.dropbox.com/sh/zitninf76gqgvk0/AABT3UAdd6H4mycBxQK_8r2ha?dl=0` -> redirects to folder `.../scl/fo/m0vnx2n9yaaal5st74g81/...` titled "jhucrowd_v2.0" (folder alive). Scripted `dl=1` returns a **118-byte empty zip**, so it needs a browser (no login is asked for Dropbox shared folders).
  - Google Drive `https://drive.google.com/open?id=1FkdvHyAom1B2aVj6_jZpZPW01sQNiI7n` -> **404 (dead)**.
  - OneDrive `https://1drv.ms/u/s!Aj7B0pEiAPjPanNBeTNizp-S6A4?e=VByfmv` -> 200 (OneDrive web page; file not verifiable by script).
  - No form, no e-mail request.
- **Kaggle mirror (complete)**: `hibafathi/jhu-crowd-v2-0` -> 206, **bundle 3,083,729,884 bytes**, no token. Listing: 8,750 files under `jhu_crowd_v2.0/jhu_crowd_v2.0/{train,val,test}/{images,gt}` plus one `.txt` per split (`image_labels.txt`); train gt 2,272, val ~500, test 1,600. No licence stated by the uploader.
- **Hugging Face**: `Joyceeeeee0127/Crowd_JHU` (10.2 GB): `train_data` 2,272 and `test_data` 1,600 images with `gt/*.txt`, `image_labels.txt`, plus extra `masks/*.npy` and `new-anno/*.npy`; **no val split, no README** -> partial, doubtful. `xmu-xiaoma666-dataset/counting_JHU_crowd` is gated (manual approval) and is a dialogue/parquet derivative -> avoid.
- **Images**: 4,372 (train 2,272 / val 500 / test 1,600), 1.51 M heads. Test has 191 adverse-weather images (paper).
- **Format** *(verify against the README inside the zip)*: `gt/<id>.txt`, one head per line: `x y w h o b` (centre x, centre y, approx. box w, h, occlusion 1 visible / 2 partial / 3 full, blur 0/1). `image_labels.txt`, one line per image: `id,total_count,scene_type,weather,distractor` with weather 0 none, 1 fog/haze, 2 rain, 3 snow, and distractor 0/1 (source: TensorBay JHU_CROWD loader, https://tensorbay-python-sdk.graviti.com/en/stable/_modules/tensorbay/opendataset/JHU_CROWD/loader.html).
- **Terms** (http://www.crowd-counting.com/terms-of-use.html): "This dataset is for academic and non-commercial uses (such as academic research, teaching, scientific publications, or personal experimentation)." Also: no redistribution or commercial exploitation; cite ICCV 2019 + JHU-CROWD++ report.
- **Verdict: OK** for publication (cite both papers; do not re-host). Best practical route: Kaggle bundle (complete, no token); official Dropbox in a browser as the author-hosted alternative.

## 4. NWPU-Crowd (Wang, Gao et al., TPAMI 2020)

- **Official route**: GitHub `gjy3035/NWPU-Crowd-Sample-Code` (author Junyu Gao) now points only to Hugging Face **`Junyu3/NWPU-Crowd`** (author-hosted, not gated, no token). Earlier OneDrive/Baidu links are no longer listed there.
  - Files (HF tree API): `images_part1.zip` ... `images_part5a.zip`, `images_part5b.zip`, `jsons.zip`, `mats.zip`, `train.txt`, `val.txt`, `test.txt`, `readme.md`; **total 18.08 GB**.
  - Tested: `images_part1.zip` -> 200, 3,722,384,133 bytes; `jsons.zip` -> 200, 28,122,769 bytes; `mats.zip` -> 200, 25,511,759 bytes.
- **Images**: 5,109 (train 3,109 / val 500 / test 1,500), 2,133,238 heads.
- **Val labels public: yes.** `val.txt` lists ids 3110-3609 (500 lines, downloaded) and the label set covers 0001-3609. Test labels (3610-5109) are withheld; scoring is via the online server.
- **Format** (readme.md): `.json` and `.mat` per image; points `x, y`; `.mat` "consistent with the UCF-QNRF"; boxes `xmin, ymin, xmax, ymax`; `train.txt`/`val.txt` lines = `id luminance_label scene_level`.
- **Licence** (readme.md in the HF repo): "This dataset is for academic and non-commercial uses (such as academic research, teaching, scientific publications, or personal experimentation)". Clause 3: "You do not distribute this dataset or modified versions."
- **Verdict: OK** (cite, no redistribution). Heavy for a laptop: 18 GB download, very high resolutions; use val as a test target or a train subset.

## 5. Mall (Chen, Loy, Gong, Xiang; BMVC 2012)

- **Official**: page `https://personal.ie.cuhk.edu.hk/~ccloy/downloads_mall_dataset.html`; zip tested `https://personal.ie.cuhk.edu.hk/~ccloy/files/datasets/mall_dataset.zip` -> **200, 91,833,998 bytes**, no login.
- **Content**: 2,000 frames 640x480 from one mall webcam, >60,000 head points; ground truth in `mall_gt.mat` (per-frame head locations) plus perspective map and features *(verify after download)*. Usual protocol: frames 1-800 train, 801-2000 test.
- **Terms**: "The dataset is intended for research purposes only and as such cannot be used commercially." (same URL).
- **Kaggle copy**: `chaozhuang/mall-dataset` -> 206, 91,357,822 bytes (states it copies the CUHK page). Not needed.
- **Verdict: OK.**

## 6. UCSD pedestrian counting (Chan, Liang, Vasconcelos; CVPR 2008)

- **Official page**: `http://www.svcl.ucsd.edu/projects/peoplecnt/` (HTTP only; HTTPS refused).
  - `http://www.svcl.ucsd.edu/projects/peoplecnt/db/ucsdpeds.zip` -> **200, 791,870,738 bytes** (video frames, vidf scene).
  - `http://www.svcl.ucsd.edu/projects/peoplecnt/db/vidf-cvpr.zip` -> **200, 2,406,400 bytes** ("CVPR annotations and counting data": per-clip person positions and counts, ROI and perspective masks *(verify after download)*).
  - `http://www.svcl.ucsd.edu/projects/peoplecnt/db/readme.pdf` -> 200, 94,692 bytes (downloaded).
- **Content**: grayscale 238x158, 10 fps, clips of 200 frames; the counting benchmark uses 2,000 frames (frames 601-1400 train, rest test, by convention).
- **Terms**: no licence; the readme only asks: "If you use this database, please reference [1]." (readme.pdf, URL above).
- Mirror: academictorrents `fed43599b7e8e0a0fbe1e22062cdb54d36cf951d` (ucsdpeds.zip, 791.87 MB); Kaggle `aryashah2k/ucsd-pedestrian-database`. Not needed.
- **Verdict: OK** (citation requested; no restrictive terms published).

## 7. Other datasets in the brief

### UCF_CC_50 (Idrees et al., CVPR 2013)
- Official `https://www.crcv.ucf.edu/data/ucf-cc-50/UCFCrowdCountingDataset_CVPR13.rar` -> **200, 8,382,527 bytes**, no login. 50 grayscale images, 63,974 heads, `.mat` with `annPoints` *(verify)*; 5-fold cross-validation protocol.
- Terms (page): "They are shared only for the research purposes." The page also asks users to consult Flickr's terms for the images.
- Kaggle `tthien/ucfcc50` (16 MB). **Verdict: OK** (research; .rar needs 7-Zip).

### WorldExpo'10 (Zhang et al., CVPR 2015)
- The CUHK project page survives only in the CUHK web archive, which now shows a bot-verification wall; no download or request instructions could be read. The dataset is generally distributed on request to the authors. **Verdict: Avoid** (approval step, not verifiable today).

### ShanghaiTechRGBD (Lian et al., CVPR 2019)
- Official: svip-lab GitHub `RGBD-Counting` says "download ... from OneDrive" (not probed). IEEE DataPort entry (DOI 10.21227/c7hk-2020): "Files have not been uploaded for this dataset" and it requires a DataPort subscription; licence field CC BY 4.0. 2,193-2,293 RGB-D pairs (sources disagree). **Verdict: Unclear / not needed** for an RGB density-map paper.

### DroneCrowd / VisDrone-CC (Wen et al., CVPR 2021)
- GitHub `VisDrone/DroneCrowd`. Challenge version (1.03 GB): Google Drive file `1HY3V4QObrVjzXUxL_J86oxn2bi7FMUgd`; tested `https://drive.usercontent.google.com/download?id=1HY3V4QObrVjzXUxL_J86oxn2bi7FMUgd&export=download&confirm=t` -> **200, 1,108,851,195 bytes**, no login. Full version: Drive folder `1EUKLJ1WmrhWTNGt4wFLyHRfspJAt56WN` (needs gdown) and BaiduYun.
- 112 clips, 33,600 HD frames, 4.8 M head points (drone view). No licence file (`LICENSE` -> 404) and no terms text. **Verdict: Unclear licence**; acceptable as an optional cross-domain (aerial) target with citation.

### FDST (Fang et al., ICME 2019)
- GitHub `sweetyy83/Lstn_fdst_dataset`: Google Drive folder `19c2X529VTNjl3YL1EYweBg60G70G2D-w` (page answers 200; folder needs gdown) or Baidu `1NNaJ1vtsxCPJUjDNhZ1sHA` (pwd `sgt1`). 100 videos, 15,000 frames (9,000 / 6,000), 394,081 heads, per-frame `.json` boxes (seen in a re-upload) *(verify)*. No licence. HF `ducnguyen1/fdst` is an empty card (33-byte README). **Verdict: Unclear licence**; video, surveillance-like; optional.

### CrowdFlow (Schröder et al., AVSS 2018)
- GitHub `tsenst/CrowdFlow`: HiDrive link `https://hidrive.ionos.com/lnk/LUiCHfYG` -> 200 (password page; the password is published in the README). Synthetic, optical-flow and trajectory ground truth, not density counting. Terms: "The TUB CrowdFlow dataset is made available for academic use only." **Verdict: not relevant** to density-map regression.

### CARPK: skipped (cars).

---

## 8. Hajj / Umrah / Makkah / Madinah datasets

| Dataset | Public? | Size / images | Annotation | Licence | Verdict |
|---|---|---|---|---|---|
| HAJJ-Crowd (Bhuiyan et al., F1000Research 2021/22; Sensors 2022) | **No** | 1,500 images (1,050 / 450) from YouTube broadcasts of Tawaf | points + boxes | Data statement: "Due to the ethical and copyright limitations around social media data" the data "cannot be disclosed." (https://f1000research.com/articles/10-1190/v2) | Avoid |
| Hajj-Crowd-2021 (MMU, 30,000 images in 5 density classes + 200 anomaly videos) | **No** (MMU repository: restricted to staff) | | density classes, no points | | Avoid |
| "Hajj and Umrah crowd management" 10,000 images with head points (cited in a review) | No download found | | head points (reported inconsistent) | | Avoid |
| **HAJJv2** (Alafif et al., Electronics 2023, KAU) | **Yes** | GitHub release `https://github.com/KAU-Smart-Crowd/HAJJv2_dataset/releases/download/v1.0.0/HAJJv2.Dataset.rar` -> **200, 872,669,258 bytes**, no login; 18 videos (9 train / 9 test) | abnormal-behaviour labels per individual, **no head points** | GitHub: no licence file. Kaggle copy by the first author `tarikalafif/hajjv2-dataset` (16 CSVs, 12 MB; Kaggle listing shows "CC BY-NC 4.0") | Unclear (videos usable for research with citation) |
| **HAJJv2-CrowdCount** (AlYabis et al., arXiv 2607.07322, July 2026) | **Yes** (annotations only) | 383 frames at 1 FPS (216 train / 167 test) from the 18 HAJJv2 videos; counts 56-1,800, mean 319.6 | **per-frame total counts** (`video_id,time_s,gt_count`), no points | README licence section: "TBC"; `LICENSE` file -> 404 | Unclear; the only public Hajj count benchmark |
| Kaggle `fahadalmohammadi/hajj-2025-crowd-dataset` | Yes (Kaggle bundle 206, **26,769,251,651 bytes**, no token) | "Two complementary subsets for crowd density classification and abnormal behavior" | per-frame 38-byte `.txt` (one box/class line), no head points | Kaggle listing: CC BY 4.0; no description or provenance | Avoid for regression (no points, provenance unclear) |
| Kaggle `mkhizerali/pccnethajj` ("Hajj3", ~300 images) | Yes (1.37 GB) | inside a PCC-Net code dump | precomputed density-map CSVs only | none, unknown origin | Avoid (doubtful provenance) |
| Kaggle `ahmedtahashiha/hajj-all-frames` | Yes (5.4 GB) | ~6,000 frames | AVA-style action boxes (`.pbtxt`, `.csv`) | "Other" | Not counting |
| Kaggle `sohagalalaldinahmed/hajj-crowd-activity-prediction-dataset`, `ziya07/hajj-and-umrah-crowd-management-dataset` | Yes | sensor / simulated tabular | none visual | | Not relevant |
| UCF-QNRF Hajj portion | Yes (inside QNRF) | 46 images (39 train, 7 test) | head points | as QNRF | Not separable from the release |

Searches on Hugging Face ("hajj"), Zenodo ("hajj crowd", "tawaf", "makkah crowd", "umrah crowd") found no Hajj crowd-counting set. **No public Hajj/Makkah dataset with head-point annotations could be verified.** The only usable Hajj test is HAJJv2 frames + HAJJv2-CrowdCount counts: count-level MAE/RMSE only (no density-map ground truth), licence "TBC". If used, report it as a zero-shot count test, cite both papers, and ask the HAJJv2-CrowdCount authors for licence confirmation before submission.

---

## 9. Public adverse-condition crowd benchmarks

| Benchmark | Status | Notes |
|---|---|---|
| **JHU-CROWD++ weather subset** | Public (part of JHU) | real fog/haze, rain, snow; labelled per image in `image_labels.txt` (weather 1/2/3); distractor images also labelled. Best real adverse test. |
| **DISCO / Audiovisual crowd counting** (Hu et al., "Ambient Sound Helps", ECCV 2020) | Public, **CC BY 4.0** (Zenodo record 3828468) | 1,935 images, images.zip **2,186,215,586 bytes** (tested 200), density_maps.zip 122,132,558, audio.zip 1,431,120,033. Original dot annotations: Google Drive `1QA_Dn6WNsXDzVexnEC0fx_QgaUzAT9V8` (tested 200, 1,390,109 bytes; downloaded to `_probe`): nested zips per capture date, 1,846 `.txt` files with `x y` per line (fewer files than images, so matching must be checked). Real low-light scenes; the code adds synthetic darkening + noise. |
| **RGBT-CC** (Liu et al., CVPR 2021) | Public | Dropbox folder `https://www.dropbox.com/sh/o4ww2f5tv3nay9n/AAA4CfVMTZcdwsFxFlhwDsSba?dl=1` -> 200, 932,663,431 bytes (folder zip); 2,030 RGB-thermal pairs (1,030/200/800), point labels, many dark/night scenes. No licence text on the project page -> Unclear. |
| NWPU-Weather (synthetic rain/haze on NWPU, arXiv 2408.05956) | Anonymous 4open.science link only | not a stable release -> Avoid |
| Hazy-JHU, DH-SHT, Rainy-SHTRGBD, "ShanghaiTech-C" | Not found as public releases | papers build haze/rain test sets but do not host them; no "ShanghaiTech-C" exists |

Practical consequence: for a corruption study, generate corruptions yourselves (e.g., ImageNet-C style blur/noise/fog/brightness at 5 severities, fixed seeds) on the SHT-A/B and QNRF test sets, publish the generation script, and use the JHU weather subset (+ DISCO low-light) as the real-world adverse check.

---

## 10. Recommended set

- **(i) Training**: ShanghaiTech Part A (+ Part B) from the official Dropbox zip (174 MB), and UCF-QNRF from the official CRCV zip (4.55 GB). JHU-CROWD++ train (Kaggle bundle 3.08 GB) if a third, weather-diverse source is wanted. NWPU-Crowd is optional (18 GB).
- **(ii) Cross-dataset test targets**: SHT-B <-> SHT-A, UCF-QNRF test, JHU-CROWD++ test (overall + weather subset), NWPU-Crowd val (public labels), UCF_CC_50 (8 MB), Mall (92 MB, surveillance domain), optional DISCO (CC BY 4.0, low light).
- **(iii) Hajj-relevant test**: no public head-point Hajj set exists. The only option is HAJJv2 videos (GitHub release, 873 MB) + HAJJv2-CrowdCount per-frame counts (383 frames): count-only, licence "TBC". Present it as an exploratory zero-shot count test, not as a density-map benchmark, and do not claim it covers Makkah/Madinah generally.

## 11. Probe files kept (`_data/_probe`)

`probe_urls.py`, `probe_tree.py`, `probe_search.py`, `kaggle_search.py`, `kaggle_files.py`, `kaggle_names.py`, `repo_search.py`, `grep_html.py`, `grep2.py` (scripts); `urls1.txt`-`urls7.txt`, `tree1.txt`, `tree2.txt`, `kaggle1.txt`-`kaggle3.txt`, `kaggle_jhu_val.txt` (raw outputs); saved pages: NWPU `readme.md` and `val.txt`, crowd-counting.com index and terms pages, UCSD page and `readme.pdf`, HAJJv2 and HAJJv2-CrowdCount READMEs and `test_counts.csv`, FDST / DroneCrowd / CrowdFlow / AudioVisual READMEs, HF READMEs, and the DISCO dot-annotation zip (1.4 MB).
