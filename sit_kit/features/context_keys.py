from dataclasses import dataclass

@dataclass
class ContextKeys:
    OPENFACE_RAW = "openface_raw"
    OPENFACE_FEATURES = "openface_features"
    OPENSMILE_FEATURES = "opensmile_features"
    COMBINED_FEATURES = "combined_features"