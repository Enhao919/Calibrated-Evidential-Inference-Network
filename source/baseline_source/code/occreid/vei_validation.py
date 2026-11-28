"""Identity-disjoint validation drawn exclusively from the training split."""
import hashlib
import json
from pathlib import Path
import numpy as np
from .data import Sample


def internal_identity_split(data,fraction=.1,seed=42):
    if not 0<fraction<.5:raise ValueError('Internal validation fraction must be in (0,.5)')
    groups={}
    for sample in data['train']:groups.setdefault(sample.pid,[]).append(sample)
    eligible=sorted(pid for pid,rows in groups.items() if len({s.cam for s in rows})>=2)
    count=max(2,round(len(groups)*fraction))
    if len(eligible)<count or len(groups)-count<2:raise ValueError('Insufficient cross-camera identities for validation')
    held=sorted(np.random.default_rng(seed).choice(eligible,count,replace=False).tolist())
    held_set=set(held);kept=sorted(set(groups)-held_set)
    train_map={p:i for i,p in enumerate(kept)};val_map={p:len(kept)+i for i,p in enumerate(held)}
    train=[Sample(s.path,train_map[s.pid],s.cam,s.source) for s in data['train'] if s.pid in train_map]
    query=[];gallery=[]
    for pid in held:
        rows=sorted(groups[pid],key=lambda s:(s.cam,s.path));q=rows[0]
        query.append(Sample(q.path,val_map[pid],q.cam,q.source))
        gallery.extend(Sample(s.path,val_map[pid],s.cam,s.source) for s in rows[1:])
    manifest={'kind':'training_identity_holdout','seed':seed,'fraction':fraction,'held_original_labels':held,
              'train_original_labels':kept,'train_paths':[s.path for s in train],
              'query_paths':[s.path for s in query],'gallery_paths':[s.path for s in gallery]}
    signed={k:v for k,v in manifest.items() if not k.endswith('_paths')}
    signed['split_samples']={name:[(Path(s.path).parent.name+'/'+Path(s.path).name,s.pid,s.cam,s.source) for s in rows]
                            for name,rows in (('train',train),('query',query),('gallery',gallery))}
    manifest['signature']=hashlib.sha256(json.dumps(signed,sort_keys=True).encode()).hexdigest()
    result=dict(data,train=train,query=query,gallery=gallery,num_classes=len(kept),
                id_mapping={raw:train_map[mapped] for raw,mapped in data['id_mapping'].items() if mapped in train_map},
                split_name='internal_validation',_validation_manifest=manifest)
    return result,manifest
