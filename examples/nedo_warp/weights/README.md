# Network weights

`nedo_2026-12-05.nedw` holds the weights of the NeDO network (113,574 float32 values, 9 inputs, width 96,
three step scales).

- **Origin**: the checkpoint `checkpoints/2026-12-05.pt` of the official NeDO release,
  https://github.com/zhojyu/nedo. That repository is under the Apache License 2.0 (see `../LICENSE-APACHE-2.0`),
  but its maintainers ask that the pretrained weights be treated as non-commercial / research-only, because
  part of the training data derives from AMASS (https://github.com/zhojyu/nedo/issues/3).
- **Change**: converted to the flat `NEDW` version 1 layout with `python -m nedo_warp.weights` (see
  `../weights.py`). The values are unchanged: the tensors are copied bit for bit, in the order of the
  PyTorch state dict. The two header fields (contact scale 1.0, initial step scale 1e-4) are written for
  compatibility with the web demo's reader; this solver takes its initial step scale from
  `SolverConfig.initial_scale`.
- **Check**: converting the release checkpoint again must give a file with SHA-256
  `b8c72bf567d5dcda1cb25fb1a6778bada681889ed89a7e5a4b9cb7fe77a3569b`.

The NeDO web demo (https://zhoujingyu.com/nedo/) has weights of its own for the same network: the same 24
tensors, none of the 113,574 values equal to those of the release (they differ by about 40 % of a typical
weight), yet unit for unit close to them, so the two sets share an origin (which was trained from which is not
known). They carry no licence statement and are not included here; `load_nedw` reads that file format too.
