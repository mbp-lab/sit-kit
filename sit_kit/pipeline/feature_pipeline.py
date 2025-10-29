from typing import List, Tuple, Dict, Any

class FeaturePipeline:
    """
    A lightweight pipeline system similar to scikit-learn, but for multimodal feature processing.
    Each step is (name, transformer) where transformer implements .run(context).
    """

    def __init__(self, steps: List[Tuple[str, Any]]):
        self.steps = steps

    def run(self, dataset_cfg, logger=None) -> Dict[str, Any]:
        context = {"dataset": dataset_cfg, "logger": logger}
        for name, step in self.steps:
            if logger:
                logger.info(f"▶ Running step: {name}")
            context = step.run(context)
        return context
