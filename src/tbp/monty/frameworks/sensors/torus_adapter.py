# Copyright 2025 Thousand Brains Project
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""(Deprecated) Re-export TorusMotionAdapter from motors.motion_adapter.

This shim preserves backward compatibility for older import paths.
"""

from ..motors.motion_adapter import TorusMotionAdapter  # noqa: F401

__all__ = ["TorusMotionAdapter"]
