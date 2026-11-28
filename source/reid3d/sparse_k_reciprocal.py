"""Sparse evaluation of the archived local-distance k-reciprocal graph."""

import numpy as np


def rank_neighbors(distances, peak, top, chunk=256):
    total=len(distances)
    near=np.empty((total,top),dtype=np.int32)
    for start in range(0,total,chunk):
        stop=min(total,start+chunk)
        values=(distances[:,start:stop]/peak[start:stop]).T
        near[start:stop]=np.argsort(values,axis=1)[:,:top]
    return near


def reciprocal(neighbors,length):
    nearest=neighbors[:,:length]
    rows=[]
    for i,front in enumerate(nearest):
        rows.append(front[(nearest[front]==i).any(1)])
    return rows


def encode_graph(distances, peak, neighbors, k1, k2):
    closest=reciprocal(neighbors,k1+1)
    short=reciprocal(neighbors,int(np.around(k1/2))+1)
    rows=[]
    for i,base in enumerate(closest):
        expanded=[base]
        for candidate in base:
            others=short[candidate]
            if len(np.intersect1d(others,base))>2/3*len(others):
                expanded.append(others)
        chosen=np.unique(np.concatenate(expanded))
        value=np.exp(-(distances[chosen,i]/peak[i]))
        weights=(value/value.sum()).astype(np.float16)
        used=weights!=0
        rows.append((chosen[used],weights[used]))
    if k2==1:
        return rows
    updated=[]
    for adjacent in neighbors[:,:k2]:
        chosen=np.unique(np.concatenate([rows[index][0] for index in adjacent]))
        values=np.zeros((k2,len(chosen)),dtype=np.float16)
        for relative,index in enumerate(adjacent):
            nodes,weights=rows[index]
            values[relative,np.searchsorted(chosen,nodes)]=weights
        average=values.mean(0)
        used=average!=0
        updated.append((chosen[used],average[used]))
    return updated


def rerank_sparse(distances, query_count, k1, k2, blend):
    """Retain reference tie ordering and float16 arithmetic for the reciprocal weights."""
    if (distances.ndim!=2 or distances.shape[0]!=distances.shape[1] or
            distances.dtype!=np.float32 or not 0<query_count<len(distances) or
            not 1<=k2<=k1<len(distances) or not 0<=blend<=1):
        raise ValueError("Expected finite float32 all-image distances and valid graph settings")
    total=len(distances)
    peak=np.max(distances,axis=0)
    if not np.isfinite(peak).all() or (peak<=0).any():
        raise ValueError("Each normalization column requires a positive finite maximum")
    near=rank_neighbors(distances,peak,max(k1+1,k2))
    row_graph=encode_graph(distances,peak,near,k1,k2)
    keys=np.concatenate([r[0] for r in row_graph])
    values=np.concatenate([r[1] for r in row_graph])
    owners=np.repeat(np.arange(total,dtype=np.int32),[len(r[0]) for r in row_graph])
    ordering=np.argsort(keys,kind="stable")
    counts=np.r_[0,np.bincount(keys,minlength=total).cumsum()]
    rows=owners[ordering]
    weights=values[ordering]
    result=np.empty((query_count,total-query_count),dtype=np.float32)
    for index,(keys,val) in enumerate(row_graph[:query_count]):
        smaller=np.zeros(total,dtype=np.float16)
        for key,value in zip(keys,val,strict=True):
            column=slice(counts[key],counts[key+1])
            related=rows[column]
            smaller[related]=smaller[related]+np.minimum(value,weights[column])
        selected=smaller[query_count:]
        jaccard=1-selected/(2-selected)
        normalized=(distances[query_count:,index]/peak[index])*blend
        result[index]=jaccard*(1-blend)+normalized
    return result
