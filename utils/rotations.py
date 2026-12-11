from scipy.spatial.transform import Rotation
import torch


def euler_angles_to_quat(
    euler_angles: torch.Tensor,
    degrees: bool = False,
    extrinsic: bool = False,
    device=None,
) -> torch.Tensor:
    """Vectorized version of converting euler angles to quaternion (scalar first)

    Args:
        euler_angles (typing.Union[np.ndarray, torch.Tensor]): euler angles with shape (N, 3)
        degrees (bool, optional): True if degrees, False if radians. Defaults to False.
        extrinsic (bool, optional): True if the euler angles follows the extrinsic angles
                   convention (equivalent to ZYX ordering but returned in the reverse) and False if it follows
                   the intrinsic angles conventions (equivalent to XYZ ordering).
                   Defaults to False.

    Returns:
        typing.Union[np.ndarray, torch.Tensor]: quaternions representation of the angles (N, 4) - scalar first.
    """
    if not isinstance(euler_angles, torch.Tensor):
        euler_angles = torch.tensor(euler_angles, dtype=torch.float32)
    order = "xyz" if extrinsic else "XYZ"
    rot = Rotation.from_euler(order, euler_angles.cpu().numpy(), degrees=degrees)
    quat = rot.as_quat()[..., [3, 0, 1, 2]]
    return torch.as_tensor(quat, dtype=torch.float32, device=device)
