from .base import enrich_sample
from .casl import parse_casl_sample
from .gsl_frames import parse_gsl_frame_sample
from .kslc import parse_kslc_sample
from .ksl_videos import parse_ksl_video_sample
from .ghsl_openpose import parse_ghsl_keypoint_sample, parse_ghsl_video_sample
from .ksl_hand_landmarks import parse_ksl_hand_landmark_sample
from .sasl_place_names import parse_sasl_place_sample
from .signtalk import parse_signtalk_sample
from .task_mate import parse_task_mate_sample  # optional; dataset excluded from unified manifest

PARSERS = {
    "casl_w60": parse_casl_sample,
    "ghsl_word_videos": parse_ghsl_video_sample,
    "ghsl_openpose_keypoints": parse_ghsl_keypoint_sample,
    "kslc_images": parse_kslc_sample,
    "task_mate_ksl_images": parse_task_mate_sample,
    "gsl_images": parse_gsl_frame_sample,
    "ksl_videos": parse_ksl_video_sample,
    "sasl_place_names": parse_sasl_place_sample,
    "signtalk_ghana": parse_signtalk_sample,
}

LANDMARK_PARSERS = {
    "ghsl_openpose_keypoints": parse_ghsl_keypoint_sample,
    "ksl_hand_landmarks": parse_ksl_hand_landmark_sample,
}

__all__ = ["enrich_sample", "PARSERS", "LANDMARK_PARSERS"]
