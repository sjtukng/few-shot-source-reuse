import hashlib
import json
import sys
from pathlib import Path

import clip
import numpy as np
import torch
import torch.nn.functional as nnf

from encode import collect, item_id


DERM_NAMES = dict(AKIEC='actinic keratosis or intraepithelial carcinoma', BCC='basal cell carcinoma',
                  BKL='benign keratosis', DF='dermatofibroma', MEL='melanoma', NV='melanocytic nevus',
                  VASC='vascular skin lesion')


def prompts(domain, name):
    if domain == 'chest':
        return ['a chest X-ray showing {}.'.format(name.lower()), 'a chest radiograph with {}.'.format(name.lower())]
    if domain == 'derm':
        return ['a dermoscopic image of {}.'.format(DERM_NAMES[name]), 'a dermoscopy photograph showing {}.'.format(DERM_NAMES[name])]
    return ['a photograph of {}.'.format(name), 'a photo showing {}.'.format(name)]


def score(model, preprocess, domain, panel, cfg):
    classes = panel['classes']
    groups, views = cfg['groups_per_class'], cfg['views_per_group']
    query = [record for items in panel['query'] for record in items]
    tasks = [[record for group in range(groups) for class_rows in episode for record in class_rows[group]]
             for episode in panel['episodes']]
    assert len({record[2] for record in query}) == len(query)
    assert all(len({record[2] for record in episode}) == groups*len(classes) for episode in tasks)
    assert {record[2] for record in query}.isdisjoint({record[2] for episode in tasks for record in episode})
    features, mapping = collect(model, preprocess, query + sum(tasks, []))
    tokens = clip.tokenize([phrase for name in classes for phrase in prompts(domain,name)]).cuda()
    text = nnf.normalize(model.encode_text(tokens).float(), dim=-1).reshape(len(classes),2,-1).mean(1)
    text = nnf.normalize(text,dim=-1)
    target = features[[mapping[item_id(record)] for record in query]]
    support_cos, query_cos, support_text = [], [], []
    for episode in tasks:
        support = features[[mapping[item_id(record)] for record in episode]]
        support_cos.append((support @ support.T).reshape(len(support),groups,len(classes),views).cpu().numpy())
        query_cos.append((target @ support.T).reshape(len(target),groups,len(classes),views).cpu().numpy())
        support_text.append((support @ text.T).cpu().numpy())
    count = panel['queries_per_class']
    print(domain,'distinct inputs',len(features),'tasks',len(tasks),'query groups',len(query),flush=True)
    return dict(support_cos=np.stack(support_cos), query_cos=np.stack(query_cos), support_text=np.stack(support_text),
                query_text=(target @ text.T).cpu().numpy(), target=np.repeat(np.arange(len(classes)),count),
                episode_seeds=np.asarray(panel['episode_seeds']),classes=np.asarray(classes),queries_per_class=count)


def main():
    model_name, destination, *stages = sys.argv[1:]
    cfg = json.loads(Path('design.json').read_text())
    assert model_name in cfg['models'] and set(stages) <= {'target_fit','test'}
    weights = Path.home()/'.cache/clip'/(model_name.replace('/','-')+'.pt')
    checksum = hashlib.sha256()
    with weights.open('rb') as source:
        for block in iter(lambda:source.read(2**20),b''):
            checksum.update(block)
    print(model_name,torch.__version__,torch.cuda.get_device_name(),checksum.hexdigest(),flush=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, preprocess = clip.load(str(weights),device='cuda')
    with torch.no_grad():
        for stage in stages:
            raw = Path(stage+'.json').read_bytes()
            manifest = json.loads(raw)
            final = dict(model=model_name,stage=stage,design=json.dumps(cfg),weights_sha=checksum.hexdigest(),
                         manifest_sha=hashlib.sha256(raw).hexdigest(),domains=np.asarray(list(manifest)))
            for domain, panel in manifest.items():
                final.update({domain+'_'+key:value for key,value in score(model,preprocess,domain,panel,cfg).items()})
            with (Path(destination)/(stage+'.npz')).open('xb') as handle:
                np.savez_compressed(handle,**final)


if __name__ == '__main__':
    main()
