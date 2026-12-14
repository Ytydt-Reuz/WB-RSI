"""Current operator-confirmed scene; earlier experiment layouts remain unchanged."""
from g1_table4.scene import development_layout

SCENARIO_ID = 'g1_wide_box_w32_h24_mu16_box072_table210_v2'
NOMINAL_BOX_SIZE_XYZ_M = (.16, .32, .24)
# Robot-only tracking compensation verified in a separate controller check.
# These are reference changes through SONIC, never achieved-state or motor edits.
DEEP_SQUAT_REFERENCE_OFFSETS = {'hip_pitch': -.40, 'knee': .65, 'ankle_pitch': -.10}


def box_layout(episode=1):
    layout = development_layout('box')
    layout.update(layout_id=f'{SCENARIO_ID}_{episode:03d}', scenario_id=SCENARIO_ID,
                  target_xy=[.72, 0.], goal_xy=[2.10, 0.],
                  object_depth=.16,object_width=.32,object_height=.24,
                  friction=1.6,
                  box_nominal_size_xyz_m=list(NOMINAL_BOX_SIZE_XYZ_M))
    return layout
