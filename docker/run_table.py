"""Run GeoSCD on one column of Table II with the released code and settings.

This is the job of src/scripts/*.sh, with three additions. The masks stay the same
up to a few pixels, which is also the difference between two runs of the released
code on a GPU:
  * resume: pairs whose mask already exists are skipped, and --max-pairs or
    --minutes limit the work of one call, so that a table can be made in pieces;
  * a cache of SAM's class-agnostic masks and encoder features. The released code
    computes them again for every pair and direction in which an image appears
    (--no-cache does so too);
  * the side-by-side figures (*_vis.png) are only written with --figures.
The released functions (run_unaligned_cd_pairs for ChangeSim and PASLCD,
gpu_worker for PSCD) do all the rest.
"""
import argparse
import collections
import hashlib
import json
import os
import random
import sys
import time

import numpy as np

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")

SETTINGS = {
    "paslcd": {"stride5": 5, "stride10": 10, "stride15": 15},
    "pscd": {"stride1": 1, "stride2": 2, "align": 1},
    "changesim": {"stride5": 5, "stride10": 10, "stride15": 15, "align": 5},
}
FOLDERS = {"paslcd": "PASLCD", "pscd": "PSCD", "changesim": "changesim"}


def scene_dirs(root, dataset):
    """Return [(relative name, folder)] as the released run scripts do."""
    if dataset == "pscd":
        return [("", root)]
    subs = {"paslcd": ("Instance_1", "Instance_2"), "changesim": ("Seq_0", "Seq_1")}
    out = []
    for scene in sorted(os.listdir(root)):
        for sub in subs[dataset]:
            path = os.path.join(root, scene, sub)
            if os.path.isdir(path):
                out.append((os.path.join(scene, sub), path))
    return out


def load_pairs(folder, stride):
    with open(os.path.join(folder, f"pairs_{stride}.json"), encoding="utf-8") as f:
        return json.load(f)["pairs"]


def select(root, dataset, setting, subset, seed):
    """All pairs of a column, or a random subset with a fixed seed."""
    stride = SETTINGS[dataset][setting]
    pairs = [(rel, folder, p) for rel, folder in scene_dirs(root, dataset)
             for p in load_pairs(folder, stride)]
    if subset and subset < len(pairs):
        idx = sorted(random.Random(f"{seed}-{dataset}-{setting}").sample(range(len(pairs)), subset))
        pairs = [pairs[i] for i in idx]
    return pairs


def query_folder(folder, dataset):
    return os.path.join(folder, {"paslcd": "images", "pscd": "t0", "changesim": "query"}[dataset])


def mask_name(pair, folder, dataset):
    """File name under which the released code saves the mask of a pair."""
    name = str(pair["img0"])
    if "." not in name:
        first = os.listdir(query_folder(folder, dataset))[0]
        name += "." + first.split(".")[-1]
    return name


class MaskCache:
    """Memoise SamAutomaticMaskGenerator.generate on the image content."""

    def __init__(self, generate, folder):
        self.generate, self.folder = generate, folder
        self.hits = self.misses = 0
        os.makedirs(folder, exist_ok=True)

    def __call__(self, image):
        key = hashlib.sha256(image.tobytes()).hexdigest()
        path = os.path.join(self.folder, key + ".npz")
        if os.path.exists(path):
            self.hits += 1
            with np.load(path) as f:
                n = int(f["n"])
                bits = np.unpackbits(f["bits"], axis=None)[: n * image.shape[0] * image.shape[1]]
            masks = bits.reshape(n, *image.shape[:2]).astype(bool)
            return [{"segmentation": m} for m in masks]
        self.misses += 1
        anns = self.generate(image)
        masks = np.array([a["segmentation"] for a in anns], dtype=bool)
        tmp = path + ".tmp.npz"
        np.savez_compressed(tmp, n=len(anns), bits=np.packbits(masks))
        os.replace(tmp, path)
        return anns


def encoder_memo(encoder, size=16):
    """Wrap SAM's image encoder for PseudoGenerator; keep the last few images."""
    import torch

    class Memo(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = encoder
            self.store = collections.OrderedDict()

        def remember(self, kind, x, compute):
            key = (kind, hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest())
            if key not in self.store:
                self.store[key] = compute()
                while len(self.store) > size:
                    self.store.popitem(last=False)
            return self.store[key]

        def get_intermediate_layers(self, x, **kwargs):
            kind = ("qkv", tuple(sorted(kwargs.items())))
            return self.remember(kind, x, lambda: self.encoder.get_intermediate_layers(x, **kwargs))

        def forward(self, x):
            def last_block():
                _, blocks = self.encoder(x)
                return blocks[31]
            # PseudoGenerator only reads the output of block 32 (embedding_layer).
            return None, [None] * 31 + [self.remember("blocks", x, last_block)]

    return Memo()


class UntilDeadline(list):
    """List of pairs whose iteration ends when the time is over."""

    deadline = float("inf")
    done = 0

    def __getitem__(self, item):
        return self if isinstance(item, slice) else super().__getitem__(item)

    def __iter__(self):
        for pair in super().__iter__():
            if time.time() > UntilDeadline.deadline:
                return
            UntilDeadline.done += 1
            yield pair


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=sorted(SETTINGS))
    ap.add_argument("--setting", nargs="+", required=True, help="columns, or all")
    ap.add_argument("--data", default="/data")
    ap.add_argument("--results", default="/results")
    ap.add_argument("--subset", type=int, default=0, help="random pairs (0: all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-pairs", type=int, default=0, help="pairs in this call (0: all)")
    ap.add_argument("--minutes", type=float, default=0, help="start no new pair after this time (0: no limit)")
    ap.add_argument("--no-cache", action="store_true", help="segment every time, as released")
    ap.add_argument("--figures", action="store_true")
    return ap.parse_args()


def main():
    opt = parse()
    opt.data, opt.results = os.path.abspath(opt.data), os.path.abspath(opt.results)
    settings = list(SETTINGS[opt.dataset]) if opt.setting == ["all"] else opt.setting
    root = os.path.join(opt.data, FOLDERS[opt.dataset])
    start = time.time()
    if opt.minutes:
        UntilDeadline.deadline = start + 60 * opt.minutes
    work, left = [], opt.max_pairs or sys.maxsize
    for setting in settings:
        out = os.path.join(opt.results, opt.dataset, setting)
        chosen = select(root, opt.dataset, setting, opt.subset, opt.seed)
        todo = [(r, f, p) for r, f, p in chosen
                if not os.path.exists(os.path.join(out, r, mask_name(p, f, opt.dataset)))]
        print(f"[run] {opt.dataset}/{setting}: {len(chosen)} pairs, {len(todo)} to do", flush=True)
        if todo[:left]:
            work.append((setting, out, todo[:left]))
            left -= len(todo[:left])
    if not work:
        return

    # The released code uses paths relative to src.
    os.chdir(SRC)
    sys.path.insert(0, os.getcwd())
    import torch
    import unaligned_cd_dir
    import unaligned_cd_dir_batch
    from segment_anything_model.utils import amg

    caches = []

    def cached_model(cls):
        def build(args):
            model = cls(args)
            if not opt.no_cache:
                gen = model.automatic_mask_generator
                gen.generate = MaskCache(gen.generate, os.path.join(opt.results, "sam_cache"))
                caches.append(gen.generate)
                pseudo = model.pseudo_generator
                pseudo.backbone = encoder_memo(pseudo.backbone)
            return model
        return build

    if not opt.no_cache:
        # MaskData.cat copies lists that are discarded right after.
        amg.deepcopy = lambda x: x
    if not opt.figures:
        def no_figure(*_args, **_kwargs):
            return None
        unaligned_cd_dir.visualize_results_custom = no_figure
        unaligned_cd_dir_batch.visualize_results_custom = no_figure

    if opt.dataset == "pscd":
        unaligned_cd_dir_batch.GeSCF = cached_model(unaligned_cd_dir_batch.GeSCF)
        for setting, out, todo in work:
            if time.time() > UntilDeadline.deadline:
                break
            # Arguments of src/scripts/pscd_single_gpu.sh
            stride = SETTINGS["pscd"][setting]
            argv = ["--dataset", "pscd", "--mode", "occupy", "--stride", str(stride), "--light",
                    "--bright_thresh", "20", "--iou_thresh", "0.30", "--scene-dir", root, "--save-dir", out]
            if setting != "stride2":
                argv += ["--sem_filter", "0.6"]
            if setting == "align":
                argv += ["--align"]
            args = unaligned_cd_dir_batch.get_args_parser().parse_args(argv)
            query, ref, _ = unaligned_cd_dir_batch.load_dataset("pscd", root, stride)
            pairs = UntilDeadline(p for _, _, p in todo)
            unaligned_cd_dir_batch.gpu_worker(0, 1, args, pairs, query, ref)
    else:
        run_scenes(opt, work, cached_model, unaligned_cd_dir)
    took = time.time() - start
    done = UntilDeadline.done
    print(f"[run] {done} pairs in {took:.0f} s ({took / max(done, 1):.2f} s/pair, models included); "
          f"SAM cache hits {sum(c.hits for c in caches)}, misses {sum(c.misses for c in caches)}; "
          f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)


def run_scenes(opt, work, cached_model, released):
    """ChangeSim and PASLCD: one call of the released function per scene."""
    import torch

    seg = vggt = None
    released_load = released.load_dataset
    for setting, out, todo in work:
        # Arguments of run_changesim.py and run_paslcd.py (both iou_thresh 0.35)
        argv = ["--dataset", opt.dataset, "--mode", "occupy", "--iou_thresh", "0.35",
                "--stride", str(SETTINGS[opt.dataset][setting])]
        if setting == "align":
            argv += ["--align"]
        args = released.get_args_parser().parse_args(argv)
        if seg is None:
            seg = cached_model(released.GeSCF)(args)
            vggt = released.VGGT()
            vggt.load_state_dict(torch.load("pretrained/model.pt", map_location="cuda", weights_only=True), strict=True)
            vggt.eval().to("cuda")
        for rel, folder in dict.fromkeys((r, f) for r, f, _ in todo):
            if time.time() > UntilDeadline.deadline:
                return
            args.scene_dir, args.save_dir = folder, os.path.join(out, rel)
            mine = UntilDeadline(p for r, _, p in todo if r == rel)

            def only_todo(dataset, scene_dir, step, keep=mine):
                query, ref, _ = released_load(dataset, scene_dir, step)
                return query, ref, keep

            released.load_dataset = only_todo
            released.run_unaligned_cd_pairs(args, seg, vggt, "cuda", light=args.light)


if __name__ == "__main__":
    main()
