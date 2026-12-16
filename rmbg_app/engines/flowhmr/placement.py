# Vendored from github.com/toyxyz/toyxyz_RGBMocap @ 5aae274 mocap/flow_placement.py
"""Rigid, metric FlowHMR WV placement; original predictions stay immutable.

One scene WV basis, fixed actor XZ offsets and an equal-actor camera-height
estimate. This is not metric moving-camera translation or interaction fitting.
"""
import numpy as np

VERSION=2


def wv_rotation(rotation):
    r=np.asarray(rotation,dtype=float)
    if r.shape!=(3,3) or not np.isfinite(r).all() or not np.allclose(r.T@r,np.eye(3),atol=2e-4) or not np.isclose(np.linalg.det(r),1,atol=2e-4):
        raise ValueError('Invalid FlowHMR camera rotation')
    z=r.T@np.array([0.,0.,1.]);x=np.cross([0.,1.,0.],z)
    if np.linalg.norm(x)<1e-5:
        raise ValueError('FlowHMR ground heading is undefined for a vertical camera; use a different take.')
    x/=np.linalg.norm(x);z=np.cross(x,[0.,1.,0.]);z/=np.linalg.norm(z)
    return np.stack((x,[0.,1.,0.],z))


def placement_fit(pelvis,anchors,cameras,scene_first,placement_frames=30):
    """Match official WV yaw, retain gravity, and fit only a constant offset."""
    pelvis=np.asarray(pelvis,float);cameras=np.asarray(cameras,float);a=np.asarray(anchors,float)
    if pelvis.ndim!=2 or pelvis.shape[1]!=3 or cameras.shape!=(len(pelvis),4,4) or not np.isfinite(pelvis).all():
        raise ValueError('Invalid FlowHMR placement frames')
    if a.ndim!=2 or a.shape[1]!=4 or not 1<=len(a)<=placement_frames or not np.isfinite(a).all():
        raise ValueError('No valid SAM placement anchors. Reconstruct body features before preparing preview.')
    ids=a[:,0].astype(np.int64)
    if not np.array_equal(ids,a[:,0]) or len(np.unique(ids))!=len(ids) or np.any(ids<0) or np.any(ids>=min(len(pelvis),placement_frames)) or np.any(a[:,3]<=.05):
        raise ValueError('Invalid SAM placement anchor indices or depth')
    shared=wv_rotation(scene_first);local=wv_rotation(cameras[0,:3,:3])
    q=shared@local.T
    # A later take has its OWN WV heading; transport it into the scene WV.
    rotated=pelvis@q.T
    cam=cameras[:,:3,:3]@shared.T
    for rotation in cameras[ids,:3,:3]:wv_rotation(rotation)
    difference=np.einsum('tji,tj->ti',cam[ids],a[:,1:])-rotated[ids]
    offset=np.median(difference,axis=0);height=-float(offset[1]);offset[1]=0.
    world=rotated+offset
    camera_points=np.einsum('tij,tj->ti',cam[ids],world[ids]-[0.,height,0.])
    residual=camera_points-a[:,1:]
    return dict(rotation=q,offset=offset,camera_rotation=cam,scene_basis=shared,camera_height=height,
                anchor_residual_m=dict(mean=float(np.linalg.norm(residual,axis=1).mean()),maximum=float(np.linalg.norm(residual,axis=1).max())))
