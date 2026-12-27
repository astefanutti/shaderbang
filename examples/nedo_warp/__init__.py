# SPDX-License-Identifier: Apache-2.0
"""NeDO (Neural Deformable Optimizer) cloth solver in pure Warp.

A port of the method of "NeDO: Neural Deformable Optimizer" (https://zhoujingyu.com/nedo/)
from its reference implementation (https://github.com/zhojyu/nedo, Apache-2.0), without PyTorch or Triton.
See the file LICENSE-APACHE-2.0 in this directory.
"""

# Air drag [1/s]: the velocity of cloth moving through still air decays at this rate. It is the air drag of the
# NeDO web demo's cloth damping preset "low" (examples/cloth_nedo.py's default), and examples/cloth_xpbd_dat.py
# takes it too, so that both examples swing in the same air.
AIR_DRAG = 0.9
