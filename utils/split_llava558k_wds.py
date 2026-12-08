"""Split mvp-lab/LLaVA-558K-Webdataset (ElliotVL v1.2 stage-1 data) into one sample per image-caption pair.

Their shards are offline-packed: each sample holds ~23 pairs (`json` {prompts, captions}, `img{i}.jpg`), and their
task encoder packs one group into one 8K row (documents attending to each other). We re-pack online with isolated
documents, so each pair becomes its own sample: `<key>.json` = {"conversations": [human prompt, gpt caption]},
`<key>.jpg`, read by cooker_onevision_instruct (type_dataset onevision_instruct). Prompt/caption = chat turns, as
their OFFLINE_PACKING_BMR=1 path.

usage: python split_llava558k_wds.py SRC_TAR OUT_DIR SHARD_PREFIX [PAIRS_PER_SHARD]
"""
import io
import json
import sys
import tarfile


def groups(path):
    """Yield (key, {ext: bytes}) per sample of a webdataset tar (members of one sample are contiguous)."""
    cur, files = None, {}
    with tarfile.open(path, "r|") as tf:
        for m in tf:
            if not m.isfile():
                continue
            key, ext = m.name.split(".", 1)
            if key != cur and cur is not None:
                yield cur, files
                files = {}
            cur = key
            files[ext] = tf.extractfile(m).read()
    if cur is not None:
        yield cur, files


def add(tf, name, data):
    ti = tarfile.TarInfo(name)
    ti.size = len(data)
    tf.addfile(ti, io.BytesIO(data))


def main(src, out_dir, prefix, per_shard=10000):
    shard, n, n_groups, out = 0, 0, 0, None
    for key, files in groups(src):
        meta = json.loads(files["json"])
        prompts, captions = meta["prompts"], meta["captions"]
        assert len(prompts) == len(captions), key
        n_groups += 1
        for i, (p, c) in enumerate(zip(prompts, captions)):
            img = files[f"img{i}.jpg"]  # KeyError = malformed group, fail loudly
            if out is None or n % per_shard == 0 and n:
                if out is not None:
                    out.close()
                    shard += 1
                out = tarfile.open(f"{out_dir}/{prefix}-{shard:06d}.tar", "w")
            conv = {"conversations": [{"from": "human", "value": p}, {"from": "gpt", "value": c}]}
            add(out, f"{key}_{i:03d}.json", json.dumps(conv, ensure_ascii=False).encode())
            add(out, f"{key}_{i:03d}.jpg", img)
            n += 1
    out.close()
    print(f"{src}: {n_groups} groups -> {n} pairs in {shard + 1} shards")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], *map(int, sys.argv[4:5]))
