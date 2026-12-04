import math
import numpy as np


def to_json_safe(value):

    if isinstance(value, np.ndarray):
        return to_json_safe(value.tolist())

    if isinstance(value, np.generic):
        return to_json_safe(value.item())

    if isinstance(value, float):

        if not math.isfinite(value):
            return None

        return value

    if isinstance(value, dict):

        return {
            str(key): to_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [
            to_json_safe(item)
            for item in value
        ]

    if value is None or isinstance(
        value, (str, int, bool)
    ):
        return value

    raise TypeError(
        f"Unsupported serialization type: {type(value)}"
    )