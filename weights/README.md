# Network weights

`nedo_2026-12-05.nedw` holds the weights of the NeDO network (113,574 float32 values, 9 inputs, width 96,
three step scales).

- **Origin**: the checkpoint `checkpoints/2026-12-05.pt` of the official NeDO release,
  https://github.com/zhojyu/nedo. That repository is under the Apache License 2.0 (see
  `../shaderbang/warp/nedo/LICENSE-APACHE-2.0`), but its maintainers ask that the pretrained weights be treated as
  non-commercial / research-only, because part of the training data derives from AMASS
  (https://github.com/zhojyu/nedo/issues/3).
- **Change**: converted to the flat `NEDW` version 1 layout that `../shaderbang/warp/nedo/weights.py` describes and
  reads. The values are unchanged: the tensors are copied bit for bit, in the order of the PyTorch state dict. The two
  scales of the header (contact scale 1.0, initial step scale 1e-4) are there for the format only: the solver does not
  read them.
- **Check**: the SHA-256 of the file is `b8c72bf567d5dcda1cb25fb1a6778bada681889ed89a7e5a4b9cb7fe77a3569b`.

The file is not in the Python package. `release_weights()` reads it from a clone of the repository, or downloads it
once into the user's cache.
