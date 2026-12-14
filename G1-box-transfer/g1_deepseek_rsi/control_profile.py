"""Explicit phase/controller and reference provenance for a frozen RSI build."""
import hashlib
from pathlib import Path


def current_profile(*, world_model_enabled=False):
    root=Path(__file__).resolve().parent
    names=['control','hugging','smooth_squat','palm_lift','grip','quasistatic_lift',
        'carry','carry_pose','supported_gait','foot_placement','wholebody_carry',
        'fixed_sole_preparation','calibrated_box_tools','calibrated_box_reference',
        'placement','table_placement_ik','table_release','rgbd_box','contracts','client','routing',
        'code_policy','code_policy_run','evolve','evolution_tools','evolution_memory',
        'experience','run','scenario','walking','posture','control_profile','world_model_planning']
    sources={n+'.py':hashlib.sha256((root/(n+'.py')).read_bytes()).hexdigest()for n in names}
    for relative in['g1_table4/reference.py','g1_table4/sonic.py','g1_table4/scene.py',
        'g1_controller_diagnostics/future.py','g1_controller_diagnostics/planner.py','g1_controller_diagnostics/planner_tracking.py']:
        sources[relative]=hashlib.sha256((root.parent/relative).read_bytes()).hexdigest()
    return {'revision':'calibrated_fixed_sole_to_point_contact_box_transfer_v7','source_sha256':sources,
        'unloaded_approach':'frozen SONIC encoder/decoder and native planner',
        'descent_and_palm_seating':'calibrated C2 robot references, original fixed-sole inverse dynamics preparation mode',
        'loaded_rise':'three-second motor torque blend to measured point-contact inverse dynamics, coordinated robot reference',
        'loaded_gait':'measured foot-floor point contacts, real alternating swings and flat touchdown',
        'table_placement':'current RGBD with force-maintained robot-only camera-view recovery when cropped, matched joint/root commands, self-supporting waist margin before unloading, arm-only6mmweak-palmseating without body replanning, one measured landing offset, arm-only70mmwithdrawal, original release verifier',
        'prepared_primitives_origin':'operator-calibrated robot control; not prior RSI task success',
        'inverse_dynamics_tracking_gains':{'base_acceleration_kp':60.,'base_acceleration_kd':12.,
            'upper_joint_acceleration_kp':400.,'upper_joint_acceleration_kd':40.,
            'leg_joint_acceleration_kp':200.,'leg_joint_acceleration_kd':30.},
        'inverse_dynamics_robot_joint_friction_compensated':True,
        'inverse_dynamics_uses_sensed_hand_wrenches':True,
        'loaded_support_polygon':'actual foot-floor contact points; no full-sole moment assumption on an edge',
        'preparation_sole_cop_bounds_xy_m':[.07,.025],
        'loaded_controller_friction_bound':.6,
        'original_motor_gain_arrays_and_effort_limits':True,
        'loaded_contact_noslip_iterations':3,'world_model_enabled':world_model_enabled,
        'object_attachment_or_achieved_state_override':False}
