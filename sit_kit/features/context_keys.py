from dataclasses import dataclass

@dataclass
class ContextKeys:
    # Signal-first raw keys
    AU_RAW = "au_raw"
    GAZE_RAW = "gaze_raw"
    HEAD_RAW = "head_raw"

    # Signal-first feature keys
    AU_FEATURES = "au_features"
    GAZE_FEATURES = "gaze_features"
    HEAD_FEATURES = "head_features"
    MIMICRY_FEATURES = "mimicry_features"
    VISUAL_FEATURES = "visual_features"

    # Other modality / output keys
    OPENSMILE_FEATURES = "opensmile_features"
    COMBINED_FEATURES = "combined_features"