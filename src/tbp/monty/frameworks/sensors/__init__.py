# Copyright 2025 Thousand Brains Project
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""Sensor adapters for the SDR single-column stack."""

__all__ = []  # Motion adapter relocated to motors.motion_adapter
from .torus_adapter import TorusMotionAdapter  # deprecated path
from .feature_heads import (
	RGBMeanHead,
	DepthStatsHead,
	EdgeMagHead,
	build_feature_vector,
)

__all__ = [
	"TorusMotionAdapter",
	"RGBMeanHead",
	"DepthStatsHead",
	"EdgeMagHead",
	"build_feature_vector",
]
