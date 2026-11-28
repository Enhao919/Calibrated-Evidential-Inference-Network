"""Contrastive calibration with a fixed RGB and camera-time distance offset."""
import numpy as np
from scipy.special import expit
import torch


TEMPERATURE = .065
RIDGE = .06


def _design(features, sample_weight, distances, center):
    mean = np.average(features,weights=sample_weight,axis=0)
    scale = np.sqrt(np.average((features-mean)**2,weights=sample_weight,axis=0)).clip(.003)
    mean = mean if center else np.zeros_like(mean)
    samples = ((features-mean)/scale).reshape(-1,4,features.shape[1])
    design = (samples[:,:1]-samples[:,1:]).reshape(-1,features.shape[1])
    distance=distances.reshape(-1,4)
    offset = ((distance[:,1:]-distance[:,:1])/TEMPERATURE).ravel().clip(-22,22)
    weight = np.repeat(sample_weight[::4],3)
    return mean,scale,design,offset,weight/weight.sum()


def fit(features, labels, sample_weight, distances, iterations=16, *, center=False, previous=None):
    label_groups = labels.reshape(-1,4)
    if not (np.all(label_groups[:,0]==1) and np.all(label_groups[:,1:]==0)):
        raise ValueError("Rank-offset fit expects one positive and three impostors per group")
    mean,scale,design,offset,w = _design(features,sample_weight,distances,center)
    theta = np.zeros(design.shape[1])
    trace=[]
    if previous is not None:
        if not (np.array_equal(previous["mean"].numpy(),mean) and np.array_equal(previous["scale"].numpy(),scale)):
            raise ValueError("Stored scaling differs for the same fitting pairs")
        theta=previous["theta"].numpy().copy()
        trace=list(previous["objective"])

    def loss(parameters):
        residual=offset+design@parameters
        return float(w@np.logaddexp(0,-residual)+.5*RIDGE*np.dot(parameters,parameters))

    for _ in range(iterations):
        probability = expit(offset+design@theta)
        grad = design.T@(w*(probability-1))+RIDGE*theta
        hessian = (design.T*(w*probability*(1-probability)))@design+RIDGE*np.eye(len(theta))
        update=np.linalg.solve(hessian,grad)
        before=loss(theta)
        step=1.
        while step > 1/1024 and loss(theta-step*update)>before:
            step *= .5
        theta -= step*update
        trace.append(loss(theta))
        if np.max(np.abs(step*update)) < 1e-8:
            break
    return dict(mean=torch.from_numpy(mean),scale=torch.from_numpy(scale),theta=torch.from_numpy(theta),
                objective=trace)


def correction(features, head):
    mean,scale,theta=(head[k].numpy() for k in ("mean","scale","theta"))
    score=((features-mean)/scale)@theta
    return -np.tanh(score).astype(np.float32)
