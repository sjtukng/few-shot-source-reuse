import hashlib
import itertools
import json
import sys
from pathlib import Path

import clip
import numpy as np
import torch
import torch.nn.functional as nnf
from PIL import Image

from prepare import ROOT, captions


def item_id(record):
    return record[0], tuple(record[1] or ())


def collect(model, preprocess, records):
    names = sorted({item_id(record) for record in records})
    batch, chunks = [], []
    for path, crops in itertools.groupby(names, key=lambda item: item[0]):
        with Image.open(ROOT / path) as source:
            image = source.convert('RGB')
            for _, bounds in crops:
                batch.append(preprocess(image.crop(bounds) if bounds else image))
                if len(batch) == 64:
                    chunks.append(model.encode_image(torch.stack(batch).cuda()).float())
                    batch.clear()
    if batch:
        chunks.append(model.encode_image(torch.stack(batch).cuda()).float())
    return nnf.normalize(torch.cat(chunks), dim=-1), {name: pos for pos, name in enumerate(names)}


def evaluate(model, preprocess, domain, panel, cfg):
    classes = panel['classes']
    groups, views = cfg['groups_per_class'], cfg['views_per_group']
    query_records = [record for rows in panel['query'] for record in rows]
    support_records = [[record for group_idx in range(groups) for class_rows in episode for record in class_rows[group_idx]]
                       for episode in panel['episodes']]
    assert all(len({row[2] for row in eps}) == groups * len(classes) for eps in support_records)
    assert not {row[2] for row in query_records} & {row[2] for eps in support_records for row in eps}
    features, mapping = collect(model, preprocess, query_records + sum(support_records, []))
    text = model.encode_text(clip.tokenize([phrase for name in classes for phrase in captions(domain, name)]).cuda()).float()
    text = nnf.normalize(nnf.normalize(text, dim=-1).reshape(len(classes), 2, -1).mean(1), dim=-1)
    query = features[[mapping[item_id(record)] for record in query_records]]
    support_cubes, support_text, query_cubes = [], [], []
    for episode in support_records:
        support = features[[mapping[item_id(record)] for record in episode]]
        support_cubes.append((support @ support.T).reshape(len(support), groups, len(classes), views).cpu().numpy())
        query_cubes.append((query @ support.T).reshape(len(query), groups, len(classes), views).cpu().numpy())
        support_text.append((support @ text.T).cpu().numpy())
    print(domain, 'encoded', len(features), 'distinct inputs; tasks', len(support_records), 'query groups', len(query), flush=True)
    return dict(support_cos=np.stack(support_cubes), query_cos=np.stack(query_cubes), support_text=np.stack(support_text),
                query_text=(query @ text.T).cpu().numpy(), target=np.repeat(np.arange(len(classes)), cfg['queries_per_class']),
                episode_seeds=np.asarray(panel['episode_seeds']), classes=np.array(classes))


def main():
    model_name, outdir, *stages = sys.argv[1:]
    cfg = json.loads(Path('protocol.json').read_text())
    assert model_name in cfg['models'] and set(stages) <= {'fit', 'dev', 'gate'}
    weights = Path.home() / '.cache/clip' / (model_name.replace('/', '-') + '.pt')
    digest = hashlib.sha256()
    with weights.open('rb') as stream:
        for blob in iter(lambda: stream.read(2**20), b''):
            digest.update(blob)
    print(model_name, torch.__version__, torch.cuda.get_device_name(), digest.hexdigest(), flush=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, preprocess = clip.load(str(weights), device='cuda')
    with torch.no_grad():
        for stage in stages:
            manifest = Path(stage + '.json').read_bytes()
            panels = json.loads(manifest)
            result = dict(model=model_name, weights_sha=digest.hexdigest(), stage=stage, config=json.dumps(cfg),
                          manifest_sha=hashlib.sha256(manifest).hexdigest())
            for domain, panel in panels.items():
                result.update({domain + '_' + name: value for name, value in evaluate(model, preprocess, domain, panel, cfg).items()})
            with (Path(outdir) / (stage + '.npz')).open('xb') as output:
                np.savez_compressed(output, **result)


if __name__ == '__main__':
    main()
