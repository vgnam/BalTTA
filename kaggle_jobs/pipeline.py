# Kaggle job: runs JOBS on the MLLM4Text-ReID checkpoint inside UATTA's
# IRRA_UATTA code. build.py fills in JOBS, SOURCES and PAB_DATASET.
#
# Every job is a dict with a target (rstp / cuhk / icfg / pab), a kind and, where
# they apply, names, seeds and drop:
#   baltta     python -m baltta.adapt      (names = configs)
#   baselines  python -m baltta.baselines  (names = methods)
#   uatta      UATTA's own tta.py, one run per seed
#   gallery    python -m baltta.analysis.gallery_size, on the zero-shot features
#              of an earlier baltta job of the same target
import glob
import json
import os
import subprocess

JOBS = None  # filled in by build.py
SOURCES = None  # filled in by build.py
PAB_DATASET = None  # filled in by build.py

OUT = "/kaggle/working"
TMP = "/kaggle/temp/uatta"
EPOCHS = 30
EVAL_EPOCHS = [0, 1, 2, 4, 9, 14, 19, 24, 29]  # UATTA counts epochs from 0
CHECKPOINT = "checkpoints/mllm4text/best0.pth"

UATTA_REPO = "https://github.com/nkuzjh/UATTA.git"
UATTA_COMMIT = "10b1131bceea937911dc4430139ccbf8224eb377"
CKPT_URL = "https://huggingface.co/datasets/TwT-6/MLLM4Text-ReID/resolve/main/best0.pth"
CLIP_BPE = "https://github.com/openai/CLIP/raw/main/clip/bpe_simple_vocab_16e6.txt.gz"
CUHK_URL = "https://huggingface.co/datasets/cjc/CHUK-PEDES/resolve/main/CUHK-PEDES.tar.gz"
ICFG_URL = "https://huggingface.co/datasets/cjc/ICFG-PEDES/resolve/main/ICFG-PDES.zip"
RSTP_GDRIVE = "1HTeDZUVrZr6nL56ZlkYBNqjSWh3IGV2X"  # github.com/NjtechCVLab/RSTPReid-Dataset

# PAB has no loader in IRRA_UATTA: it is converted to RSTPReid's format and uses
# RSTPReid's config (the closest test size)
CONFIG_DIRS = {"rstp": "ham_rstp_tta", "pab": "ham_rstp_tta", "cuhk": "ham_cuhk_tta", "icfg": "ham_icfg_tta"}


def sh(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True, executable="/bin/bash")


def setup():
    os.makedirs(TMP, exist_ok=True)
    os.chdir(TMP)
    sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
    sh("pip install -q gdown easydict prettytable ftfy regex ruamel.yaml peft tensorboard")
    sh(f"git clone -q {UATTA_REPO} uatta && git -C uatta checkout -q {UATTA_COMMIT}")
    os.chdir("uatta/IRRA_UATTA")
    sh(f"curl -sL --fail -o data/bpe_simple_vocab_16e6.txt.gz {CLIP_BPE}")
    sh(f"mkdir -p {os.path.dirname(CHECKPOINT)} && curl -sL --fail -o {CHECKPOINT} {CKPT_URL}")
    sh("mkdir -p input/images")
    for path, source in SOURCES.items():
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(source)


def setup_cuhk():
    sh(f"curl -sL --fail -o cuhk.tar.gz {CUHK_URL} && tar -xzf cuhk.tar.gz -C input/images && rm cuhk.tar.gz")


def setup_rstp():
    """Returns the folder to link as input/images/RSTPReid."""
    sh(f'gdown -q "{RSTP_GDRIVE}" -O rstp.zip && mkdir -p rstp_raw && unzip -q rstp.zip -d rstp_raw && rm rstp.zip')
    return os.path.dirname(sorted(glob.glob(os.path.abspath("rstp_raw") + "/**/data_captions.json", recursive=True))[0])


def setup_icfg():
    # this zip has all 54,521 images; the Kaggle mirror lacks most of the test split
    sh(f"mkdir -p icfg_raw && curl -sL --fail -o icfg.zip {ICFG_URL} && unzip -q icfg.zip -d icfg_raw && rm icfg.zip")
    root = os.path.abspath("icfg_raw/ICFG-PEDES")
    sh(f"mkdir -p input/images/ICFG-PEDES && ln -sfn {root}/imgs input/images/ICFG-PEDES/imgs")
    with open(f"{root}/ICFG-PEDES.json") as f:
        annos = json.load(f)
    missing = [a["file_path"] for a in annos
               if a["split"] == "test" and not os.path.exists(f"{root}/imgs/{a['file_path']}")]
    assert not missing, f"{len(missing)} ICFG-PEDES test images are missing, e.g. {missing[:3]}"
    with open("input/images/ICFG-PEDES/ICFG-PEDES.json", "w") as f:
        json.dump(annos, f)


def setup_pab():
    """PAB test split in RSTPReid's format; returns its folder.

    PAB is only on OneDrive / Baidu, so it comes from a Kaggle dataset holding
    test.zip (or its extracted test/ folder) and annotation/test/attr.json, a list
    of {"image": "test/0.jpg", "caption": [..], "image_id": ..}.
    """
    slug = PAB_DATASET.split("/")[1]
    source = f"/kaggle/input/{slug}"
    if not os.path.isdir(source):  # the mount point differs between Kaggle images
        source = sorted(d.rstrip("/") for d in glob.glob("/kaggle/input/**/", recursive=True)
                        if os.path.basename(d.rstrip("/")) == slug)[0]
    raw, root = os.path.abspath("pab_raw"), os.path.abspath("pab_rstp_format")
    os.makedirs(raw, exist_ok=True)
    os.makedirs(f"{root}/imgs", exist_ok=True)
    for z in glob.glob(f"{source}/**/*.zip", recursive=True):
        sh(f"unzip -q -o '{z}' -d {raw}")
    annotation = [p for d in (source, raw) for p in glob.glob(f"{d}/**/attr.json", recursive=True)
                  if "train" not in p]
    assert annotation, "annotation/test/attr.json not found"
    with open(annotation[0]) as f:
        text = f.read()
    try:
        entries = json.loads(text)
    except json.JSONDecodeError:  # JSON lines
        entries = [json.loads(line) for line in text.splitlines() if line.strip()]

    def find_image(rel):
        for folder in (raw, source, f"{source}/test", f"{raw}/test"):
            for name in (rel, os.path.basename(rel), rel.split("/", 1)[-1]):
                if os.path.exists(os.path.join(folder, name)):
                    return os.path.join(folder, name)
        hits = [p for d in (raw, source) for p in glob.glob(f"{d}/**/{os.path.basename(rel)}", recursive=True)]
        return hits[0] if len(hits) == 1 else None

    converted, pids = [], {}
    for i, entry in enumerate(entries):
        image = find_image(entry["image"])
        if image is None:
            continue
        link = f"{root}/imgs/{i}{os.path.splitext(image)[1]}"
        if not os.path.exists(link):
            os.symlink(image, link)
        captions = entry["caption"] if isinstance(entry["caption"], list) else [entry["caption"]]
        converted.append(dict(id=pids.setdefault(str(entry["image_id"]), len(pids)),
                              img_path=os.path.basename(link), captions=captions, split="test"))
    print("PAB test split:", len(converted), "of", len(entries), "images", flush=True)
    assert len(converted) >= 0.99 * len(entries), "too many PAB test images missing"
    converted.append(dict(converted[0], id=0, split="train"))  # keeps the unused ID classifier non-empty
    with open(f"{root}/data_captions.json", "w") as f:
        json.dump(converted, f)
    return root


# UATTA runs out of memory on ICFG-PEDES: its Evaluator keeps every gallery image
# tensor (11.7 GB), and rank() argsorts the 19,848 x 19,848 matrix at once. The
# patches stop collecting images once the TTA dataset holds its own copy, and
# redefine rank() in query chunks on the GPU. The metrics are unchanged.
CHUNKED_RANK = r'''

KEEP_IMGS = True


def rank(similarity, q_pids, g_pids, max_rank=10, get_mAP=True, chunk=1024):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    q_pids, g_pids = q_pids.to(dev), g_pids.to(dev)
    cmc, ap, inp, top = [], [], [], []
    for s in range(0, len(similarity), chunk):
        idx = similarity[s:s + chunk].to(dev).argsort(1, descending=True)
        match = g_pids[idx] == q_pids[s:s + chunk, None]
        hits = match.cumsum(1)
        cmc.append(hits[:, :max_rank] > 0)
        pos = torch.arange(1, match.shape[1] + 1, device=dev)
        ap.append(((hits / pos) * match).sum(1) / match.sum(1))
        last = match.shape[1] - 1 - match.flip(1).float().argmax(1)
        inp.append(hits.gather(1, last[:, None])[:, 0] / (last + 1.0))
        top.append(idx[:, :max_rank].cpu())
    all_cmc = torch.cat(cmc).float().mean(0).cpu() * 100
    if not get_mAP:
        return all_cmc, torch.cat(top)
    return all_cmc, torch.cat(ap).mean().cpu() * 100, torch.cat(inp).mean().cpu() * 100, torch.cat(top)
'''


def patch_uatta_memory():
    def replace_once(path, old, new, suffix=""):
        with open(path) as f:
            text = f.read()
        assert text.count(old) == 1, (path, old)
        with open(path, "w") as f:
            f.write(text.replace(old, new) + suffix)

    collect = "            imgs.append(img.cpu())"
    replace_once("utils/metrics.py", collect, "            if KEEP_IMGS:\n    " + collect, CHUNKED_RANK)
    anchor = '        print(f"     tta_dataset: {len(tta_dataset)}")\n'
    replace_once("tta.py", anchor, anchor + "        import utils.metrics as _metrics\n"
                 "        _metrics.KEEP_IMGS = False\n        images = captions = None\n")


def write_config(target, **overrides):
    import yaml
    folder = f"tta_configs/{CONFIG_DIRS[target]}"
    with open(f"{folder}/uatta_config.yaml") as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)
    cfg.update(ckpt_dir=CHECKPOINT, **overrides)
    path = f"{folder}/mllm4text_{target}_config.yaml"
    with open(path, "w") as f:
        yaml.dump(cfg, f)
    return path


def drop_cuhk_captions(drop):
    """Drop the captions that baltta.irra.Target drops (same RNG, same order)."""
    import numpy as np
    path = "input/images/CUHK-PEDES/reid_raw.json"
    if not os.path.exists(path + ".orig"):
        sh(f"cp {path} {path}.orig")
    with open(path + ".orig") as f:
        annos = json.load(f)
    test = [a for a in annos if a["split"] == "test"]
    keep = iter(np.random.RandomState(0).rand(sum(len(a["captions"]) for a in test)) >= drop)
    for a in test:
        a["captions"] = [c for c in a["captions"] if next(keep)]
    with open(path, "w") as f:
        json.dump(annos, f)


def commands(job):
    """Yields (output name, shell command) for a job."""
    target, kind, seeds, drop = job["target"], job["kind"], job.get("seeds", "42,43,44"), job.get("drop", 0)
    name = f"{kind}_{target}" + (f"_drop{drop}" if drop else "")
    out = f"{OUT}/{name}"
    if kind == "uatta":
        for seed in seeds.split(","):
            folder = f"{out}_seed{seed}"
            os.makedirs(folder, exist_ok=True)
            # tta.py seeds from the config, --seed only sets its args
            cfg = write_config(target, num_epoch=EPOCHS, eval_epochs=EVAL_EPOCHS, seed=int(seed), output_dir=folder)
            yield f"{name}_seed{seed}", f"python -u tta.py --config_file {cfg} --seed {seed} --device cuda"
    elif kind == "gallery":
        yield name, f"python -u -m baltta.analysis.gallery_size {OUT}/baltta_{target}_zeroshot.npz {out}.json"
    else:
        module, flag = {"baltta": ("adapt", "configs"), "baselines": ("baselines", "methods")}[kind]
        yield name, (f"python -u -m baltta.{module} {write_config(target)} {out}.json --{flag} {job['names']} "
                     f"--seeds {seeds} --epochs {EPOCHS} --drop {drop}")


def main():
    setup()
    targets = {job["target"] for job in JOBS}
    folders = {}
    if "cuhk" in targets:
        setup_cuhk()
    if "icfg" in targets:
        setup_icfg()
    if "rstp" in targets:
        folders["rstp"] = setup_rstp()
    if "pab" in targets:
        folders["pab"] = setup_pab()
    if any(job["kind"] == "uatta" and job["target"] == "icfg" for job in JOBS):
        patch_uatta_memory()

    failed = []
    for job in JOBS:
        if job["target"] in folders:  # both are read as dataset RSTPReid
            sh(f"ln -sfn {folders[job['target']]} input/images/RSTPReid")
        patched = job["kind"] == "uatta" and job.get("drop", 0) > 0
        if patched:
            assert job["target"] == "cuhk", "caption dropping for UATTA is implemented for CUHK-PEDES only"
            drop_cuhk_captions(job["drop"])
        for name, command in commands(job):
            try:
                sh(f"set -o pipefail; {command} 2>&1 | tee {OUT}/{name}.log")
            except subprocess.CalledProcessError as e:  # one failed job must not cost the rest
                print("JOB FAILED", name, e, flush=True)
                failed.append(name)
        if patched:
            sh("cp input/images/CUHK-PEDES/reid_raw.json.orig input/images/CUHK-PEDES/reid_raw.json")
    assert not failed, f"failed jobs: {failed}"
    print("done", flush=True)


main()
