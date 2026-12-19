"""Map uphill-aligned plans to the physical M20, without rotating the world."""

from copy import copy

import numpy as np

# A half turn exchanges FL with HR and FR with HL. The transform is self-inverse.
FLIP = np.diag([-1.0, -1.0, 1.0])


def orient(ref, flipped):
    """Keep world vectors, transform body axes, reorder wheel tasks and reverse spins."""
    if not flipped:
        return ref
    out = copy(ref)
    out.base_rot = ref.base_rot @ FLIP
    for key in ("feet", "foot_vel", "foot_acc", "stance", "landing_targets", "target_ids"):
        if hasattr(ref, key):
            setattr(out, key, getattr(ref, key)[::-1].copy())
    out.preview_feet = ref.preview_feet[:, ::-1].copy()
    out.preview_stance = ref.preview_stance[:, ::-1].copy()
    if hasattr(ref, "preview_base_rot"):
        out.preview_base_rot = ref.preview_base_rot @ FLIP
    if hasattr(ref, "swing_pair"):
        out.swing_pair = tuple(3 - leg for leg in ref.swing_pair)
    if ref.leg >= 0:
        out.leg = 3 - ref.leg
    for key in ("wheel_speed", "wheel_angle"):
        if hasattr(ref, key):
            setattr(out, key, -np.asarray(getattr(ref, key))[::-1])
    return out
