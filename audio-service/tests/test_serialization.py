import json
import numpy as np

from app.core.serialization import to_json_safe


data = {
    "frequency": np.float64(194.5),

    "frames": np.int64(100),

    "voiced": np.bool_(True),

    "pitch": np.array([
        194.0,
        np.nan,
        220.0,
        np.inf
    ]),

    "nested": {
        "value": np.float32(2.5)
    }
}

result = to_json_safe(data)

assert result["frequency"] == 194.5
assert result["frames"] == 100
assert result["voiced"] is True

assert result["pitch"] == [
    194.0,
    None,
    220.0,
    None
]

assert result["nested"]["value"] == 2.5

# Reject non-standard JSON numerical values.

serialized = json.dumps(
    result,
    allow_nan=False
)

print(serialized)

print("\nAll serialization tests PASSED")