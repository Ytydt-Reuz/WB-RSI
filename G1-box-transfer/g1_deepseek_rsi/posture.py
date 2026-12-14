"""Robot FK and known-floor contact audit, without object-state inputs."""
import mujoco
import numpy as np


class RobotSupport:
    def __init__(self, model):
        self.model = model
        self.floor = model.geom('floor').id
        pelvis = model.body('pelvis').id
        self.robot_bodies = set()
        for bid in range(model.nbody):
            node = bid
            while node and node != pelvis:
                node = int(model.body_parentid[node])
            if node == pelvis:
                self.robot_bodies.add(bid)
        self.feet = {s: model.body(f'{s}_ankle_roll_link').id for s in ('left', 'right')}
        self.soles = {s: model.site(f'{s}_sole').id for s in self.feet}
        self.sole_geoms = {s: [g for g in range(model.ngeom)
                              if model.geom_bodyid[g] == bid and
                              model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE and
                              model.geom_contype[g] != 0]
                           for s, bid in self.feet.items()}
        self.hips = [model.body(f'{s}_hip_pitch_link').id for s in self.feet]
        self.knees = [model.body(f'{s}_knee_link').id for s in self.feet]

    def read(self, data):
        m = self.model
        forces = {s: 0. for s in self.feet}
        other = {}
        for i, contact in enumerate(data.contact[:data.ncon]):
            if self.floor not in (contact.geom1, contact.geom2):
                continue
            geom = int(contact.geom2 if contact.geom1 == self.floor else contact.geom1)
            bid = int(m.geom_bodyid[geom])
            if bid not in self.robot_bodies:
                continue
            force = np.zeros(6)
            mujoco.mj_contactForce(m, data, i, force)
            normal = max(0., float(force[0]))
            side = next((s for s, foot in self.feet.items() if bid == foot), None)
            if side:
                forces[side] += normal
            elif normal > 0.:
                name = m.body(bid).name
                other[name] = other.get(name, 0.) + normal
        details = {}
        for side, bid in self.feet.items():
            geoms = self.sole_geoms[side]
            clearance = {g: float(data.geom_xpos[g, 2] - m.geom_size[g, 0]) for g in geoms}
            heel = max(clearance[g] for g in geoms if m.geom_pos[g, 0] < 0.)
            toe = max(clearance[g] for g in geoms if m.geom_pos[g, 0] > 0.)
            up_z = data.xmat[bid].reshape(3, 3)[2, 2]
            details[side] = {'normal_force_n': forces[side], 'heel_clearance_m': heel,
                             'toe_clearance_m': toe,
                             'sole_xyz_m': data.site_xpos[self.soles[side]].tolist(),
                             'sole_tilt_deg': float(np.degrees(np.arccos(np.clip(up_z, -1., 1.))))}
        feet_loaded = all(v > 5. for v in forces.values())
        flat = all(v['sole_tilt_deg'] <= 10. and v['heel_clearance_m'] <= .015 and
                   v['toe_clearance_m'] <= .015 for v in details.values())
        nonfoot_force = sum(other.values())
        hip_above_knee = float(np.mean(data.xpos[self.hips, 2]) - np.mean(data.xpos[self.knees, 2]))
        return {'source': 'robot_fk_and_known_floor_contacts', 'feet': details,
                'both_feet_loaded': feet_loaded, 'heels_and_toes_down': flat,
                'nonfoot_floor_normal_n': nonfoot_force, 'nonfoot_floor_force_by_body': other,
                'root_height_m': float(data.qpos[2]), 'root_xyz_m': data.qpos[:3].tolist(),
                'hip_above_knee_m': hip_above_knee,
                'deep_feet_squat_verified': bool(feet_loaded and flat and nonfoot_force <= 1. and
                                                data.qpos[2] <= .45 and hip_above_knee <= .08)}
