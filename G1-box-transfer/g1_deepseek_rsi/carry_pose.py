"""Persistent carried-hand goals prevent gravity tracking errors accumulating."""
from dataclasses import dataclass
import numpy as np


@dataclass
class CarryPoseGoal:
    offsets:dict
    rotations:dict
    waist_pitch:float

    @classmethod
    def capture(cls,palms,rotations,com_xy,waist_pitch):
        origin=np.r_[com_xy,0.]
        return cls({s:np.asarray(p).copy()-origin for s,p in palms.items()},
                   {s:np.asarray(r).copy()for s,r in rotations.items()},float(waist_pitch))

    def targets(self,com_xy):
        return {s:np.r_[com_xy,0.]+p for s,p in self.offsets.items()}

    def to_dict(self):
        return {'offsets':{s:p.tolist()for s,p in self.offsets.items()},
                'rotations':{s:r.tolist()for s,r in self.rotations.items()},'waist_pitch':self.waist_pitch}

    @classmethod
    def from_dict(cls,data):
        return cls({s:np.array(p)for s,p in data['offsets'].items()},
                   {s:np.array(r)for s,r in data['rotations'].items()},data['waist_pitch'])
