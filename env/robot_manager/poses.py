"""Robot pose conversions."""

def quaternion_matrix(quaternion_wxyz):
    import numpy as np

    w, x, y, z = np.asarray(quaternion_wxyz, dtype=float).reshape(4) / np.linalg.norm(quaternion_wxyz)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])
