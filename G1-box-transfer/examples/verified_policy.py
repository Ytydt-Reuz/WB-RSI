def policy(tools):
    result = tools.execute_skill(skill_id='learned_7d59b33b856e849d')
    if not result.get('skill_completion_verified', False):
        return {'success': False, 'reason': 'skill_completion_not_verified', 'task_complete_verified': False}
    verification = result.get('verification', {})
    if not (verification.get('lift_8cm_observed', False) and verification.get('grasp_held_2s_verified', False) and verification.get('task_complete_verified', False)):
        return {'success': False, 'reason': 'required verification missing', 'task_complete_verified': verification.get('task_complete_verified', False)}
    return {'success': True, 'task_complete_verified': True, 'grasp_held_2s_verified': True, 'lift_8cm_observed': True}