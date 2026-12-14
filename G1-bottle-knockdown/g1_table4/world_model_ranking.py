"""Native G1 forecast ranking from the archived evaluation."""

import numpy as np


def _blue_components(frame):
    import cv2
    image=np.asarray(frame)
    if image.shape!=(224,224,3) or image.dtype!=np.uint8:
        return []
    hsv=cv2.cvtColor(image,cv2.COLOR_RGB2HSV)
    mask=cv2.inRange(hsv,np.array([98,120,35],np.uint8),np.array([128,255,255],np.uint8))
    count,labels,stats,centroids=cv2.connectedComponentsWithStats(mask,connectivity=8)
    return [(centroids[i].astype(float),int(stats[i,cv2.CC_STAT_AREA])) for i in range(1,count)
            if 8<=int(stats[i,cv2.CC_STAT_AREA])<=10000]


def rank_displacements(anchor_frame,predictions,*,minimum_track_frames=6,minimum_spread_px=6.,minimum_down_px=8.):
    anchor=_blue_components(anchor_frame)
    if not anchor:
        return {'selected_action':None,'supported':False,'reason':'blue target absent from observed anchor','candidates':{}}
    origin=max(anchor,key=lambda row:row[1])[0]
    scores={}
    for name,frames in predictions.items():
        previous=origin.copy();track=[]
        for index,frame in enumerate(frames):
            components=_blue_components(frame)
            if not components:
                continue
            point,area=min(components,key=lambda row:np.linalg.norm(row[0]-previous))
            if np.linalg.norm(point-previous)>60.:
                continue
            previous=point;track.append((index,float(point[1])))
        enough=len(track)>=minimum_track_frames and track[-1][0]>=minimum_track_frames-1
        displacement=float(np.median([row[1] for row in track[-6:]])-origin[1]) if enough else None
        scores[name]={'tracked_frames':len(track),'coverage':len(track)/40.,
            'downward_displacement_px':displacement,'supported':enough}
    if len(scores)!=3 or not all(row['supported'] for row in scores.values()):
        return {'selected_action':None,'supported':False,'reason':'incomplete blue-target tracking coverage','candidates':scores}
    values={name:row['downward_displacement_px'] for name,row in scores.items()}
    spread=max(values.values())-min(values.values());best=max(values,key=values.get)
    supported=spread>=minimum_spread_px and values[best]>=minimum_down_px
    return {'selected_action':best if supported else None,'supported':supported,
        'reason':'image-space heuristic support' if supported else 'insufficient displacement or candidate spread',
        'candidates':scores,'displacement_spread_px':spread,'minimum_spread_px':minimum_spread_px,
        'minimum_down_px':minimum_down_px,'minimum_track_frames':minimum_track_frames}
