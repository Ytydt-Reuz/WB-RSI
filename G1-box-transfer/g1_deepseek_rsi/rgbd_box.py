"""Oriented box extent from visible RGB-D planes and the declared size prior.

No simulator object pose is read. The held-box width direction comes from
robot hand FK; the visible far/top/lateral edges constrain its position.
"""
import cv2
import numpy as np


def fit_visible_top(points,size,*,width_axis=(0.,1.,0.)):
    points=np.asarray(points,dtype=float);size=np.asarray(size,dtype=float)
    if points.ndim!=2 or points.shape[1]!=3 or len(points)<128 or not np.isfinite(points).all():
        raise ValueError('Need enough current visible depth points for box extent')
    if size.shape!=(3,)or not np.isfinite(size).all()or np.any(size<=0.):
        raise ValueError('Need a positive declared box size')
    rng=np.random.default_rng(17)
    sample=points[np.linspace(0,len(points)-1,min(len(points),1800),dtype=int)]
    best=None
    for _ in range(500):
        a,b,c=sample[rng.choice(len(sample),3,replace=False)]
        normal=np.cross(b-a,c-a);length=np.linalg.norm(normal)
        if length<1e-7:continue
        normal/=length
        if normal[2]<0:normal=-normal
        if normal[2]<.75:continue
        inliers=np.abs((sample-a)@normal)<.003
        score=int(inliers.sum())
        if best is None or score>best[0]:best=(score,normal,a)
    if best is None or best[0]<.12*len(sample):raise ValueError('No reliable visible box top plane')
    mask=np.abs((points-best[2])@best[1])<.004
    top=points[mask];origin=top.mean(axis=0)
    normal=np.linalg.svd(top-origin,full_matrices=False)[2][-1]
    if normal[2]<0:normal=-normal
    width=np.asarray(width_axis,dtype=float).copy();width-=normal*(width@normal)
    if np.linalg.norm(width)<.5:raise ValueError('Hand width axis does not constrain the box top')
    width/=np.linalg.norm(width)
    if width[1]<0:width=-width
    depth=np.cross(width,normal);rotation=np.column_stack([depth,width,normal])
    local=top@rotation;lo,hi=np.quantile(local,[.005,.995],axis=0)
    if hi[0]-lo[0]<.025 or hi[1]-lo[1]<.75*size[1]:
        raise ValueError('Visible top lacks the far and lateral edges needed for clearance')
    local_center=np.array([hi[0]-size[0]/2,(hi[1]+lo[1])/2,np.median(local[:,2])-size[2]/2])
    center=rotation@local_center;extent=np.abs(rotation)@(size/2)
    residual=float(np.sqrt(np.mean(((top-origin)@normal)**2)))
    return {'source':'current_rgb_depth_top_plane_and_size_prior','center_xyz_m':center.tolist(),
        'rotation_world_from_box':rotation.tolist(),'bottom_m':float(center[2]-extent[2]),
        'top_m':float(center[2]+extent[2]),'half_extent_world_m':extent.tolist(),
        'top_plane_normal_world':normal.tolist(),'top_plane_rms_m':residual,
        'top_plane_inlier_fraction':float(mask.mean()),'conservative_extent_margin_m':.008}


def measure_visible_box(observation,size):
    if not observation['target_measurement'].get('visible'):raise ValueError('Box is not currently visible')
    rgb=np.asarray(observation['rgb']);depth=np.asarray(observation['depth'])
    mask=cv2.inRange(cv2.cvtColor(np.ascontiguousarray(rgb),cv2.COLOR_RGB2HSV),
                     np.array([5,130,35]),np.array([27,255,255]))
    count,labels,stats,_=cv2.connectedComponentsWithStats(mask,connectivity=8)
    if count<=1:raise ValueError('No visible orange box surface')
    largest=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
    ys,xs=np.where((labels==largest)&np.isfinite(depth)&(depth>0)&(depth<5.))
    camera=observation['camera'];k=np.asarray(camera['intrinsic']);d=depth[ys,xs]
    local=np.c_[(xs-k[0,2])*d/k[0,0],-(ys-k[1,2])*d/k[1,1],-d]
    points=local@np.asarray(camera['rotation']).T+np.asarray(camera['position'])
    palms=observation['robot_fk']['palms_xyz']
    width=np.asarray(palms['left'])-np.asarray(palms['right'])
    return fit_visible_top(points,size,width_axis=width/np.linalg.norm(width))
