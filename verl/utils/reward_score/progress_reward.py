import re
from typing import Any, Dict, List


def pg_format_reward(predict_str: str) -> float:
    pattern = re.compile(r"<think>.*?</think>\s*<answer>.*?</answer>", re.DOTALL)
    format_match = re.fullmatch(pattern, predict_str)

    progress = None
    if format_match:
        try:
            match = re.search(r"<answer>(.*?)</answer>", predict_str, flags=re.DOTALL)
            progress = int(match.group(1).strip().strip('.').strip())
            if 0 <= progress <= 100:
                return 1.0, progress
        except Exception:
            pass
        return 0.2, None
    else:
        return 0.0, None
    

def pg_bin_reward(predict_progress: int, ground_truth_passed: int, ground_truth_total: int) -> float:
    bin_width = 100 / ground_truth_total
    lower_bound = ground_truth_passed * bin_width
    upper_bound = (ground_truth_passed + 1) * bin_width

    eps = 1
    if lower_bound - eps <= predict_progress < upper_bound + eps:
        return 1.0
    else:
        return 0.0


def pg_finish_reward(predict_progress: int, ground_truth_progress: int) -> float:
    if predict_progress == 100 and ground_truth_progress == 100:
        return 1.0
    if predict_progress < 100 and ground_truth_progress < 100:
        return 1.0
    return 0.0


def pg_mse_reward(predict_progress: int, ground_truth_progress: int) -> float:
    return max(1 - (predict_progress - ground_truth_progress) ** 2 / 400, 0)


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    format_reward, predict_progress = pg_format_reward(solution_str)
    ground_truth_passed, ground_truth_total, ground_truth_progress = int(extra_info["bin"].split('/')[0]), int(extra_info["bin"].split('/')[1]), int(extra_info["progress"])
    if predict_progress is None:
        bin_reward, finish_reward, mse_reward = 0.0, 0.0, 0.0
    else:
        bin_reward = pg_bin_reward(predict_progress, ground_truth_passed, ground_truth_total)
        finish_reward = pg_finish_reward(predict_progress, ground_truth_progress)
        mse_reward = pg_mse_reward(predict_progress, ground_truth_progress)

    overall = 0.1 * format_reward + 0.4 * bin_reward + 0.5 * mse_reward

    return {
        "score": overall,
        "format_reward": format_reward,
        'bin_reward': bin_reward,
        'finish_reward': finish_reward,
        'mae_reward': mse_reward,
    }