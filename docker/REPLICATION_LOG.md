---
venue: ICRA
year: 2026
repo: ZilingLiu__GeoSCD
url: https://github.com/ZilingLiu/GeoSCD
commit: dd31369
paper: "Leveraging Geometric Priors for Unaligned Scene Change Detection"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/ (fetch_data.sh, run_table.py, evaluate.py, demo.py)
base_image: python:3.10-slim-bookworm
gpu_required: yes (about 18 GB of GPU memory)
data: "downloaded: the authors' processed PASLCD (1.6 GB), PSCD (0.2 GB) and ChangeSim (1.6 GB); weights of VGGT-1B (5.0 GB) and SAM ViT-H (2.6 GB)"
demo: runs the released method on 60 random PASLCD pairs and compares the F1 with Table II; run_table.py and evaluate.py do the complete table
run_command: "docker build -t geoscd . && bash docker/fetch_data.sh <data> <weights> && docker run --rm --gpus all --user $(id -u):$(id -g) -v <data>:/data:ro -v <weights>:/weights:ro -v <results>:/results geoscd"
result: success
result_detail: "Table II F1 (ours vs paper): PASLCD complete 0.331 vs 0.318, PSCD complete 0.447 vs 0.446, ChangeSim 250 random pairs per column 0.548 vs 0.531; all 10 columns within the tolerances fixed before the runs (largest difference 0.015 on complete splits, 0.039 on the ChangeSim subset)"
fixes: "PyPI added as index for the PyTorch install (the README's command fails with the old pip 23.0.1 of the base image, not with a recent pip); SAM weights linked under the file name the code expects; evaluation function of ChangeSim called directly (its command line crashes); arguments of pscd_single_gpu.sh passed from our script (SAVE_DIR is unset for stride 1); unpinned packages pinned; cache of SAM masks and features, resume, figures optional"
image_size: 6.5 GB
build_minutes: 18
work_minutes: 150
date: "2026-12-26"
---

## Summary

GeoSCD finds what changed between two photographs of a scene taken from different viewpoints, without any training: VGGT-1B gives depth and cameras, from which
come pixel correspondences and occlusion masks, and SAM ViT-H gives features and object masks. The repository has the inference and evaluation code; the weights
are public and the authors share their processed datasets on Google Drive. We ran the released functions with the released settings on the complete PASLCD (1500 pairs)
and PSCD (3157 pairs, aligned ones included) and on 250 random pairs per column of ChangeSim (1000 pairs)
and compared the F1 with the row "Ours" of Table II. All ten columns and the three averages agree within the tolerances written
before the first run: PASLCD 0.331 (paper 0.318), PSCD 0.447 (0.446), ChangeSim subset 0.548 (0.531).

## Repository

- HEAD dd31369 (2026-03-14), MIT, Python; one branch, no closed issue, one open issue (a request to put the code on Hugging Face).
- `src/run_changesim.py`, `src/run_paslcd.py`, `src/unaligned_cd_dir_batch.py` and `src/scripts/*.sh` run the method; `src/evaluations/` computes F1 and IoU.
- `src/flow_*.py` (the optical-flow row of Table IV) needs `sea_raft/`, which is not in the repository.
- No Docker files upstream.

## Steps

1. Paper: arXiv 2509.11292v2. Table II was read from the text and from the page image.
2. Downloads, no login: PASLCD.zip 1.61 GB, PSCD.zip 0.21 GB, changesim.zip 1.63 GB, SAM ViT-H 2.56 GB, VGGT-1B 5.03 GB. The numbers of pairs match Table I:
   PASLCD 3 x 500 = 1500, PSCD 1078 + 1001 = 2079, ChangeSim 1637 + 1629 + 1621 = 4887; every pair has its ground truth (`data_*.log`).
3. The criterion was written before any run (`CRITERION.txt`): every column within 0.03 F1 of Table II and every average within 0.02 for complete splits (0.05 and
   0.03 for a ChangeSim subset of 250 pairs per column), and no pair without a mask. PASLCD and PSCD complete; ChangeSim complete only if at most 5 h of GPU.
4. Image: Python 3.10, PyTorch 2.6.0 cu118 as in the README. The README's PyTorch command failed in the base image on 2026-12-25: its pip 23.0.1 rejects the
   `typing_extensions` wheel of the PyTorch index ("inconsistent Name"), takes the source package and stops with `No matching distribution found for flit_core<4,>=3.11`.
   PyPI as main index and the PyTorch one as extra index solves it. (Corrected on 2026-12-26: this is a matter of the pip version. With pip 26.3.1 the README's
   command resolves without error, and a new conda environment gets pip 26.2.1.) The packages without a version in `requirements.txt`, LightGlue and segment-anything were pinned.
5. Checks on the CPU (`cpu_checks2.log`):
   - `python src/evaluations/eval_changesim.py ...`, the command of the README, stops with `UnboundLocalError: local variable 'args' referenced before assignment`:
     lines 229-230 use `args` before `parse_args()`. Our evaluator calls its function `evaluate_all_subsets` directly.
   - `scripts/pscd_single_gpu.sh` stops in its first step with `argument --save-dir: expected one argument`: `SAVE_DIR` is not set for stride 1 (the multi-GPU script sets it).
   - With the ground truth given as prediction, the released evaluation and our NumPy one both give F1 1.000 (0.975 where one of 40 images has no change left).
6. Speed: the released code needs about 20 s per pair here, because it segments every image again for each pair and direction (four times SAM's mask generator per pair).
   All columns would take about 62 h. `docker/run_table.py` calls the released functions with the released arguments, but keeps SAM's masks and encoder features of the images
   already seen, does not draw the side-by-side figures, and can resume. Check on 16 pairs (`check_cache2.log`): two runs of the unchanged code differ from each other in
   1 or 2 pixels in 5 of 16 masks; the run with the cache differs from them in the same way (1 of 16 masks from the second run, 4 of 16 from the first).
7. With the cache: 2.3 s per pair and 3.2 s per new image. ChangeSim complete would take 7.1 h, more than the 5 h of the criterion, so a random subset of 250 pairs per
   column (seed 0) was run, as written before.
8. Runs in turns of 25 minutes on a shared RTX 3090, 8.8 h of GPU in total (`run_*.log`). Six starts stopped for lack of GPU memory because another job started at the
   same time (the method needs 17.4 GiB); they were resumed, and in the end every pair had its mask. Highest temperature 69 C.

Every container ran with `--cpus=2 --memory=24g`, only one at a time; no parallel compilation was needed.

## Result

F1 of the row "Ours" of Table II, computed by the released evaluation functions. Our independent NumPy version gives the same numbers to four decimals.

| Dataset | Column | Pairs | Paper F1 | Ours F1 | Difference | Tolerance |
| --- | --- | --- | --- | --- | --- | --- |
| PASLCD | stride 5 | 500 (all) | 0.351 | 0.3640 | +0.013 | 0.03 |
| PASLCD | stride 10 | 500 (all) | 0.312 | 0.3273 | +0.015 | 0.03 |
| PASLCD | stride 15 | 500 (all) | 0.291 | 0.3005 | +0.010 | 0.03 |
| PASLCD | average | | 0.318 | 0.3306 | +0.013 | 0.02 |
| PSCD | aligned | 1078 (all) | 0.533 | 0.5350 | +0.002 | 0.03 |
| PSCD | stride 1 | 1078 (all) | 0.454 | 0.4611 | +0.007 | 0.03 |
| PSCD | stride 2 | 1001 (all) | 0.350 | 0.3459 | -0.004 | 0.03 |
| PSCD | average | | 0.446 | 0.4473 | +0.001 | 0.02 |
| ChangeSim | aligned | 250 of 1637 | 0.569 | 0.6075 | +0.039 | 0.05 |
| ChangeSim | stride 5 | 250 of 1637 | 0.557 | 0.5610 | +0.004 | 0.05 |
| ChangeSim | stride 10 | 250 of 1629 | 0.517 | 0.5307 | +0.014 | 0.05 |
| ChangeSim | stride 15 | 250 of 1621 | 0.481 | 0.4931 | +0.012 | 0.05 |
| ChangeSim | average | | 0.531 | 0.5481 | +0.017 | 0.03 |

Table IV, row "GM + FC + Occ" (the complete method; not part of the criterion):

| Dataset | Paper F1 / mIoU | Ours F1 / mIoU |
| --- | --- | --- |
| PSCD, mean of stride 1 and 2 | 0.402 / 0.282 | 0.404 / 0.285 |
| PASLCD, mean of the three strides | 0.321 / 0.218 | 0.331 / 0.224 |

As in the paper, F1 falls as the distance between the views grows, and on PASLCD it is far above the best trained method of Table II (0.130, not run here).

```
[eval] paslcd    average  F1 0.3306 paper 0.318 diff +0.0126 ok | mIoU 0.2241
[eval] pscd      average  F1 0.4473 paper 0.446 diff +0.0013 ok | mIoU 0.3239
[eval] RESULT: PASS
[eval] changesim average  F1 0.5481 paper 0.531 diff +0.0171 ok | mIoU 0.3968
[eval] RESULT: PASS
```

(`eval_full.log`, `eval_changesim.log`)

Default demo, from the final image as a non-root user, 60 PASLCD pairs (`demo.log`; 11 minutes). The three columns are small samples:

```
[demo] PASLCD stride5  F1 0.4516 (independent 0.4516, SE 0.051, 20 pairs); paper, all pairs: 0.351
[demo] PASLCD stride10 F1 0.2922 (independent 0.2922, SE 0.039, 20 pairs); paper, all pairs: 0.312
[demo] PASLCD stride15 F1 0.3163 (independent 0.3163, SE 0.058, 20 pairs); paper, all pairs: 0.291
[demo] mean F1 0.3533, paper 0.318, tolerance 0.10, missing 0
[demo] RESULT: PASS
```

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/ZilingLiu__GeoSCD.git
cd ZilingLiu__GeoSCD
docker build -t geoscd .
bash docker/fetch_data.sh <data> <weights> PASLCD PSCD changesim   # 3.4 GB + 7.6 GB; needs curl and unzip
mkdir -p <results>
RUN="docker run --rm --gpus all --user $(id -u):$(id -g) -v <data>:/data:ro -v <weights>:/weights:ro -v <results>:/results geoscd"
$RUN                                                               # demo, PASLCD only
for d in paslcd pscd; do $RUN python docker/run_table.py --dataset $d --setting all; done
$RUN python docker/evaluate.py --datasets paslcd pscd
$RUN python docker/run_table.py --dataset changesim --setting all --subset 250
$RUN python docker/evaluate.py --datasets changesim --subset 250 --cell-tolerance 0.05 --average-tolerance 0.03
```

`--minutes 25` ends a call after 25 minutes; the next call goes on from there. A CUDA GPU with about 18 GB free is needed; there is no CPU path (`.to('cuda')` is fixed in the code).

## Limitations / notes

- ChangeSim is a random subset (250 of about 1630 pairs per column). Its aligned column is 0.039 above the paper, inside the tolerance written before, but about four
  standard errors (0.0096) of the subset. F1 varies much between the eight sequences (0.51 to 0.65, `perseq_changesim.log`). We did not find out whether the
  complete split would be closer to 0.569.
- PASLCD is 0.010 to 0.015 above the paper in all three columns, 0.9 to 1.5 standard errors. The cause was not looked for.
- The trained methods, ZSCD, GeSCF and the optical-flow row were not run: training is out of scope here and SEA-RAFT is not in the repository.
- Points of the released code that a user meets, none of which changes the numbers above:
  - `utils.py:96` loads `pretrained/sam_vit_h_4b8939.pth`; the README (lines 73 and 88) names the file `sam_vit_h.pth`.
  - `eval_changesim.py:229` uses `args` before line 232 sets it, so the README's command stops.
  - `scripts/pscd_single_gpu.sh:24` uses `SAVE_DIR` before line 40 sets it.
  - `scripts/changesim_*_gpu.sh:25` writes the aligned results to `aligned`, while `eval_changesim.py:163` looks for `align` and leaves the column out with "Skip align, not found".
  - `scripts/paslcd_multi_gpu.sh:10` runs strides 10 and 15 only, though its comment says 5, 10 and 15.
  - The PSCD scripts pass `--bright_thresh 20`, but the value is not given to `run_dense_match`, which uses its default of 25 (`pixel_match.py:669`).
- Differences between the text and the released settings: the comparison of meaning in Eq. 9 is only switched on (`--sem_filter 0.6`) for PSCD aligned and stride 1, not for
  PSCD stride 2, ChangeSim or PASLCD; and it compares SAM's features at the same pixel in both images, not at the matched pixel (`framework.py:562`). A comment of the
  authors in line 564 says that the projection was left out on purpose to see the effect. The scores of the paper are reached with these settings.
- `utils.calculate_iou` divides by the area of the object mask only. This is not an error: it measures how much of the object is covered, as its comment (the "TC score") implies.
- "mIoU" is the IoU of the change class averaged over images, not a mean over classes. An image pair without change in the overlap counts as F1 0 whatever is predicted (22 of 5657 pairs).
- VGGT-1B has a non-commercial licence (CC BY-NC 4.0); its download needs no login.
- Work time is active time; with the waits for the shared GPU the replication took about 17 hours.

## Reviewer note (2026-12-26)

All ten F1 values were computed again from the saved masks (5657 of them) with separate code: equal to the table to four decimals.
The criterion file is older than the first run. The cited source lines (evaluation of ChangeSim, `SAVE_DIR`, stride 5, file name of SAM,
`--bright_thresh`, comment on Eq. 9) were confirmed. `success` because the complete row "Ours" of the main table was run, two datasets
in full; ChangeSim is a sample, and its aligned column is clearly higher than in the paper. The image is not published, because the
repository contains code of VGGT, which has its own licence.

## Test of this branch

2026-12-26, image built from a fresh clone (the layers with the system packages and PyTorch came from the build cache), containers with `--cpus=3 --memory=24g`, shared RTX 3090:

- Default demo: PASS, with the same numbers as above (mean F1 0.3533), in 14 minutes while other jobs used the card. Of its 60 masks, 5 differ from the masks of the
  complete run, by at most 3 of 262144 pixels.
- `docker/evaluate.py` on the saved masks of the complete run: all values as in the table above. The 8.8 hours of GPU were not repeated.
- PyTorch command of the README, `pip install --dry-run`: fails with pip 23.0.1, resolves with pip 26.3.1.
- `--bright_thresh 20` for PSCD: with 20 instead of 25, another decision about Retinex is taken for 65 of 1078 pairs (stride 1), 45 of 1001 (stride 2) and
  49 of 1078 (aligned). The 65 pairs of stride 1 were run with 20: their mean F1 is 0.4122 instead of 0.4178, which changes the column by -0.0003. The other two columns
  were not run, because another job needed the GPU memory.
- Changes to the files after the replication: comments, `ln -sf` instead of `ln -s` in the Dockerfile, and `weights_only=True` (already the default of PyTorch 2.6) in `run_table.py`.
