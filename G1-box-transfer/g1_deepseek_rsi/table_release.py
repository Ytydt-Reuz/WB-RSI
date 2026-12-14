"""Robot-only planning for the supported posture before tabletop release."""
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def _planning_data(robot):
    """A separate zero-velocity MuJoCo state at measured robot positions."""
    data = mujoco.MjData(robot.model)
    data.qpos[:] = robot.data.qpos
    mujoco.mj_forward(robot.model, data)
    return data


def gravity_waist_torque(robot):
    """Return signed unloaded waist gravity demands in newton-metres."""
    model = robot.model
    data = _planning_data(robot)
    names = ('waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint')
    return {name: float(data.qfrc_bias[model.joint(name).dofadr[0]]) for name in names}


def plan_supported_release_shape(robot):
    """Track the calibrated 11-node shape while preserving both palms and soles.

    Root height is fixed. The world-frame pelvis rotation and translation are
    introduced before the waist-roll correction. All poses are references for
    the existing motors. The caller retains the grip until measured release
    conditions are met.
    """
    model = robot.model
    data = _planning_data(robot)
    root0 = data.qpos[:7].copy()
    q0 = data.qpos[robot.qadr].copy()
    lo, hi = model.jnt_range[robot.jids].T
    roll = robot.joint_names.index('waist_roll_joint')
    yaw = robot.joint_names.index('waist_yaw_joint')
    waist = [yaw, roll, robot.joint_names.index('waist_pitch_joint')]
    waist_roll_delta, waist_yaw_delta = .110, .025
    if (not np.isfinite(np.r_[root0, q0]).all() or np.any(q0[waist] < lo[waist]) or np.any(q0[waist] > hi[waist])
            or q0[roll] + waist_roll_delta > hi[roll] or q0[yaw] + waist_yaw_delta > hi[yaw]):
        raise ValueError('Supported release shape requires finite references within original joint limits')

    tasks = []
    for side in ('left', 'right'):
        for part, position_weight, rotation_weight in (('sole', 14000., 1500.), ('palm_center', 7000., 1300.)):
            sid = model.site(f'{side}_{part}').id
            tasks.append((sid, data.site_xpos[sid].copy(), data.site_xmat[sid].reshape(3, 3).copy(),
                          position_weight, rotation_weight))
    legs = [i for i, name in enumerate(robot.joint_names) if any(part in name for part in ('hip', 'knee', 'ankle'))]
    arms = [i for i, name in enumerate(robot.joint_names) if any(part in name for part in ('shoulder', 'elbow', 'wrist'))]
    active = np.array(legs + arms)
    cols = robot.vadr[active]
    low, high = lo[active] + .0005, hi[active] - .0005
    source_rotation = Rotation.from_quat(root0[[4, 5, 6, 3]])
    root_rotation_delta = np.array([.120, .035, -.045])
    root_translation = np.array([.004, .025, 0.])
    fractions = np.r_[0., np.linspace(1/28, 1/7, 4), np.arange(2, 8)/7]

    prior = q0.copy()
    nodes = []
    for index, fraction in enumerate(fractions):
        base_u = min(1., 2. * fraction)
        waist_u = np.clip(2. * fraction - 1., 0., 1.)
        root = root0.copy()
        root[:3] += base_u * root_translation
        root[3:] = (Rotation.from_rotvec(base_u * root_rotation_delta) * source_rotation).as_quat()[[3, 0, 1, 2]]
        target = prior.copy()
        target[roll] = q0[roll] + waist_roll_delta * waist_u
        target[yaw] = q0[yaw] + waist_yaw_delta * base_u
        initial = prior[active]
        previous, cached = None, None

        def residual(x):
            nonlocal previous, cached
            if previous is not None and np.array_equal(x, previous):
                return cached
            data.qpos[:7] = root
            data.qpos[robot.qadr] = target
            data.qpos[robot.qadr[active]] = x
            mujoco.mj_forward(model, data)
            values, jacobian = [], []
            jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
            for sid, point, matrix, pw, rw in tasks:
                mujoco.mj_jacSite(model, data, jp, jr, sid)
                values.extend(pw * (data.site_xpos[sid] - point))
                jacobian.extend(pw * jp[:, cols])
                error = Rotation.from_matrix(data.site_xmat[sid].reshape(3, 3) @ matrix.T).as_rotvec()
                values.extend(rw * error)
                jacobian.extend(rw * jr[:, cols])
            values.extend(1.5 * (x - initial))
            jacobian.extend(1.5 * np.eye(len(active)))
            previous, cached = x.copy(), (np.array(values), np.array(jacobian))
            return cached

        if index:
            solution = least_squares(lambda x: residual(x)[0], np.clip(initial, low + 1e-7, high - 1e-7),
                                     jac=lambda x: residual(x)[1], bounds=(low, high), max_nfev=120)
            target[active] = solution.x
        # A measured joint can sit slightly beyond its MuJoCo soft limit.
        # Bound the issued entrance reference while retaining the measured
        # initial state as the next IK solve's seed.
        issued = target if index else np.clip(target, lo, hi)
        errors = residual(issued[active])[0][:6 * len(tasks)].reshape(len(tasks), 6)
        for error, (_, _, _, pw, rw) in zip(errors, tasks):
            if np.linalg.norm(error[:3]) > .001 * pw or np.linalg.norm(error[3:]) > np.deg2rad(.15) * rw:
                raise ValueError('Supported release shape cannot preserve the measured palm and sole anchors')
        prior = target
        nodes.append({'stage': 'reshape_under_grip', 'fraction': float(fraction),
                      'root_xyz_wxyz': root.tolist(), 'joint_q_29': issued.tolist()})
    return nodes


def _root_velocity_map(rotation, rotvec):
    """Map world rotation-vector increments to MuJoCo's body angular velocity."""
    x, y, z = rotvec
    cross = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    angle = np.linalg.norm(rotvec)
    if angle < 1e-6:
        a, b = .5, 1/6
    else:
        a = (1 - np.cos(angle)) / angle**2
        b = (angle - np.sin(angle)) / angle**3
    return rotation.as_matrix().T @ (np.eye(3) + a * cross + b * (cross @ cross))


def plan_supported_table_view(robot):
    """Plan a single held-box view change from measured robot FK.

    Operator-calibrated camera and waist offsets are soft targets. The four
    measured hand/foot frames are held throughout. The caller maintains
    pressure while executing the references and acquires a fresh RGB-D frame.
    """
    from g1_table4.scene import CAMERA_MOUNT

    model, data = robot.model, _planning_data(robot)
    root0 = data.qpos[:7].copy()
    q0 = data.qpos[robot.qadr].copy()
    if not np.all(np.isfinite(np.r_[root0, q0])) or abs(np.linalg.norm(root0[3:]) - 1.) > .001:
        raise ValueError('Supported table view requires a finite measured robot pose')
    rotation0 = Rotation.from_quat(root0[[4, 5, 6, 3]])
    torso = data.body('torso_link')
    torso0 = Rotation.from_matrix(torso.xmat.reshape(3, 3))
    camera0 = torso.xpos + torso0.apply(CAMERA_MOUNT)
    sites = [model.site(f'{side}_{part}').id for side in ('left', 'right') for part in ('sole', 'palm_center')]
    positions = data.site_xpos[sites].copy()
    frames = Rotation.from_matrix(data.site_xmat[sites].reshape(-1, 3, 3))
    waist = np.array([robot.joint_names.index(f'waist_{axis}_joint') for axis in ('yaw', 'roll', 'pitch')])
    cols = robot.cols
    identity = np.eye(len(cols))
    lo, hi = model.jnt_range[robot.jids].T
    lower = np.r_[[-.09, -.07, -.07], [-.35]*3, lo + .0002]
    upper = np.r_[[.09, .09, .09], [.35]*3, hi - .0002]
    contact_pairs = []
    for side in ('right', 'left'):
        for a, b in [(f'{side}_shoulder_roll_link', 'torso_link'), ('pelvis', f'{side}_hip_roll_link')]:
            geoms_a = np.flatnonzero((model.geom_bodyid == model.body(a).id) & (model.geom_contype != 0))
            geoms_b = np.flatnonzero((model.geom_bodyid == model.body(b).id) & (model.geom_contype != 0))
            contact_pairs.extend((i, j) for i in geoms_a for j in geoms_b)

    camera_delta = np.array([.003, 0., .038])
    camera_turn = np.array([.11, 0., .08])
    waist_delta = np.array([.09, .115, 0.])
    root_delta = np.array([.004, .022, .028, .10, .012, -.035])
    jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))

    def set_pose(x):
        orientation = Rotation.from_rotvec(x[3:6]) * rotation0
        data.qpos[:3] = root0[:3] + x[:3]
        data.qpos[3:7] = orientation.as_quat()[[3, 0, 1, 2]]
        data.qpos[robot.qadr] = x[6:]
        mujoco.mj_forward(model, data)
        return orientation

    def residual_and_jacobian(x, fraction, prior):
        orientation = set_pose(x)
        transform = identity.copy()
        transform[3:6, 3:6] = _root_velocity_map(orientation, x[3:6])
        values, rows = [], []

        def add(error, jac, weight):
            values.append(np.atleast_1d(error) * weight)
            rows.append(np.atleast_2d(jac) * np.asarray(weight).reshape(-1, 1))

        for i, sid in enumerate(sites):
            mujoco.mj_jacSite(model, data, jp, jr, sid)
            current = Rotation.from_matrix(data.site_xmat[sid].reshape(3, 3))
            add(data.site_xpos[sid] - positions[i], jp[:, cols] @ transform, 15000.)
            add((current * frames[i].inv()).as_rotvec(), jr[:, cols] @ transform, 3200.)
        torso_rot = Rotation.from_matrix(torso.xmat.reshape(3, 3))
        camera = torso.xpos + torso_rot.apply(CAMERA_MOUNT)
        mujoco.mj_jac(model, data, jp, jr, camera, torso.id)
        add(camera - camera0 - fraction * camera_delta, jp[:, cols] @ transform, [280., 220., 460.])
        target = Rotation.from_rotvec(fraction * camera_turn) * torso0
        add((torso_rot * target.inv()).as_rotvec(), jr[:, cols] @ transform, [24., 24., 38.])
        add(x[6 + waist] - q0[waist] - fraction * waist_delta, identity[6 + waist], [10., 78., 7.])
        root_weights = [70., 60., 55., 8., 8., 8.] if fraction else [1500., 1500., 1500., 80., 80., 80.]
        add(x[:6] - fraction * root_delta, identity[:6], root_weights)
        add(x[6:] - q0, identity[6:], 2.5)
        add(x - prior, identity, 1.)

        # Signed distance gradients prevent the shoulder/hip meshes from
        # penetrating the torso/pelvis as the trunk changes orientation.
        for geom_a, geom_b in contact_pairs:
            segment = np.empty(6)
            gap = mujoco.mj_geomDistance(model, data, geom_a, geom_b, .003, segment)
            delta = segment[3:] - segment[:3]
            grad = np.zeros(len(cols))
            if gap < .00015 and np.linalg.norm(delta) > 1e-11:
                normal = np.sign(gap) * delta / np.linalg.norm(delta)
                mujoco.mj_jac(model, data, jp, None, segment[:3], model.geom_bodyid[geom_a])
                grad_a = jp[:, cols] @ transform
                mujoco.mj_jac(model, data, jp, None, segment[3:], model.geom_bodyid[geom_b])
                grad = normal @ (jp[:, cols] @ transform - grad_a)
            add(min(gap - .00015, 0.), grad, 5500.)
        return np.concatenate(values), np.vstack(rows)

    prior = np.r_[np.zeros(6), q0]
    nodes = []
    for fraction in np.r_[0., np.linspace(1/28, 1/7, 4), np.arange(2, 8)/7]:
        previous, cached = None, None

        def evaluate(x):
            nonlocal previous, cached
            if previous is None or not np.array_equal(x, previous):
                cached = residual_and_jacobian(x, fraction, prior)
                previous = x.copy()
            return cached

        # Reproject the entrance if a measured soft joint stop lies outside
        # the motor reference range. Clipping each joint alone moves a sole.
        if fraction or np.any(q0 < lo) or np.any(q0 > hi):
            solution = least_squares(lambda x: evaluate(x)[0], np.clip(prior, lower + 1e-9, upper - 1e-9),
                                     jac=lambda x: evaluate(x)[1], bounds=(lower, upper), max_nfev=110)
            prior = solution.x
        set_pose(prior)
        angle_error = (Rotation.from_matrix(data.site_xmat[sites].reshape(-1, 3, 3)) * frames.inv()).magnitude()
        if max(np.linalg.norm(data.site_xpos[sites] - positions, axis=1)) > .001 or max(angle_error) > np.deg2rad(.15):
            raise ValueError('Supported table view cannot preserve the measured palm and sole anchors')
        nodes.append({'stage': 'view_change_under_grip', 'fraction': float(fraction), 'opening_m': 0.,
                      'root_xyz_wxyz': data.qpos[:7].tolist(), 'joint_q_29': prior[6:].tolist()})

    end_z = (torso.xpos + torso.xmat.reshape(3, 3) @ CAMERA_MOUNT)[2]
    if end_z - camera0[2] < .03 or np.max(np.abs(data.qfrc_bias[robot.vadr[waist]])) >= 23.5:
        raise ValueError('Supported table view could not reach the required camera height and waist effort margin')
    return nodes
