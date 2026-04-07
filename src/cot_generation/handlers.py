"""
不同 task 的 chain 参数可能不同， prompt 中需要的参数也不同；所以在这里统一处理
"""

from abc import ABC, abstractmethod
from urllib.request import BaseHandler

class BaseTaskHandler(ABC):
    @abstractmethod
    def get_step_params(self, entry, step_idx, current_angle):
        """解析单步推理所需的参数"""
        pass

    @abstractmethod
    def get_final_params(self, entry):
        """解析最终验证所需的参数"""
        pass

class CameraViewPredictionHandler(BaseTaskHandler):
    """
    task1 handler
    """
    def get_step_params(self, entry, step_idx, current_angle):
        chain = entry['chain']
        step = chain[step_idx]
        return {
            "current_angle_so_far": round(current_angle, 2),
            "step_degrees": round(step['action'].get('degrees', 0), 2),
            "step_direction": step['action'].get('direction', ''),
            "camera_pose_description": step['action'].get('camera_pose_description', ''),
            "final_img_abs_path": chain[-1]['result_image_key']
        }

    def get_final_params(self, entry):
        meta = entry['task_info']
        final_key = entry['chain'][-1]['result_image_key']
        return {
            "correct_label": meta.get('correct_label', ""),
            "final_img_abs_path": entry['images'].get(final_key, ""),
        }

class CameraViewOrderingHandler(BaseTaskHandler):
    """
    task3 handler
    """
    def get_step_params(self, entry, step_idx, current_angle):
        chain = entry['chain']
        step = chain[step_idx]
        if step['is_key_frame'] is True:
            target_view = step['result_image_key']
        else:
            target_view = chain[step_idx + 1]['result_image_key']
        
        params = {
            "current_angle_so_far": round(current_angle, 2),
            "step_degrees": round(step['action'].get('degrees', 0), 2),
            "step_direction": step['action'].get('direction', ''),
            "camera_pose_description": step['action'].get('camera_pose_description', ''),
            "target_view": target_view,
        }

        # Task 3 特有的 Match Status 逻辑
        is_match = False
        matched_label = None
        if step_idx > 0 and chain[step_idx-1].get('is_key_frame'):
            is_match = True
            matched_label = chain[step_idx-1]['matched_display_label']
        
        if is_match:
            params["match_status_hint"] = f"The view you are looking at RIGHT NOW corresponds to **Candidate Image {matched_label}**. Explicitly identify this match."
        else:
            params["match_status_hint"] = "The view you are looking at RIGHT NOW is an intermediate transition. It does NOT match any candidate image."
        
        return params

    def get_final_params(self, entry):
        meta = entry['task_info']
        final_key = entry['chain'][-1]['result_image_key']
        
        # 最后一步对应的 label
        matched_label = entry['chain'][-1]['matched_display_label']
        
        return {
            "correct_sequence_str": meta.get('correct_sequence', ""),
            "final_img_abs_path": entry['images'].get(final_key, ""),
            "correct_label": entry.get("Final Answer", ""),
            "match_status_hint": f"The view you are looking at RIGHT NOW corresponds to **Candidate Image {matched_label}**. Explicitly identify this match.",
        }
        

class KeyPointsMatchingHandler(BaseHandler):
    """
    task4 handler
    """
    def get_step_params(self, entry, step_idx, current_angle):
        chain = entry['chain']
        step = chain[step_idx]
        target_view = chain[-1]['result_image_key']
        
        params = {
            "current_angle_so_far": round(current_angle, 2),
            "step_degrees": round(step['action'].get('degrees', 0), 2),
            "step_direction": step['action'].get('direction', ''),
            "camera_pose_description": step['action'].get('camera_pose_description', ''),
            "target_view": target_view,
        }

        return params

    def get_final_params(self, entry):
        final_source_image = entry['chain'][-1]['result_image_key']
        final_target_image = entry['image_target']
        task_info = entry['task_info']
        
        return {
            "final_source_abs_path": final_source_image,
            "final_target_abs_path": final_target_image,
            "query_point_source_label": task_info['query_point_source_label'],
            "correct_target_label": task_info['correct_target_label'],
            "correct_option": task_info['correct_option']
        }