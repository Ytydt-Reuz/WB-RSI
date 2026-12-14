"""Named, explicitly joint-limit-valid Dex3 desired servo positions."""
import numpy as np


def hand_profile(joint_names,limits,*,thumb_fold=.7,finger_curl=0.):
    names=tuple(joint_names);bounds=np.asarray(limits,dtype=float)
    expected={f'{side}_hand_{part}_{i}_joint' for side in ('left','right')
              for part,count in (('thumb',3),('index',2),('middle',2)) for i in range(count)}
    if (len(names)!=14 or len(set(names))!=14 or set(names)!=expected
            or bounds.shape!=(14,2) or not np.isfinite(bounds).all()
            or np.any(bounds[:,1]<=bounds[:,0])
            or not np.isfinite([thumb_fold,finger_curl]).all() or min(thumb_fold,finger_curl)<0.):
        raise ValueError('Expected named Dex3 joints, original limits and finite positive profile values')
    target=np.zeros(14)
    for i,name in enumerate(names):
        sign=-1. if name.startswith('left') else 1.
        if 'thumb_1' in name:target[i]=sign*thumb_fold
        elif 'index_' in name or 'middle_' in name:target[i]=sign*finger_curl
    if np.any(target<bounds[:,0]) or np.any(target>bounds[:,1]):
        raise ValueError('Dex3 profile exceeds an original joint limit')
    return target
