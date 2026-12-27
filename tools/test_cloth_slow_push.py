"""Test of the sphere pushed slowly into a drawn sheet in the cloth demo (examples/cloth_nedo.py, NEDO_HEM=1).

Run from anywhere (the repository's shaderbang package needs its library built, or an installed shaderbang)::

    PYTHONPATH=<repository root> WARP_CACHE_PATH=... python <repository root>/tools/test_cloth_slow_push.py

A sheet held by its corners, drawn to 1.4 times its size and at rest, and a sphere of 0.25 m that comes up into it at
1.7 mm a frame, over 0.45 m. The sheet has all the time to go up with it: the cloth round the sphere is stretched by
little, as in a push that waits. With step scales too small for float32 one axis stands still, the cloth keeps the
sphere's print, and the stretch there passes 1.2 in every run, and 2 in most.
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import warp as wp  # noqa: E402

import cloth_gesture as G  # noqa: E402

C = G.load(os.path.join(os.path.dirname(HERE), "examples", "cloth_nedo.py"))


def test_slow_push(runs=3):
    kept = C.nedoTear, C.nedoTearRoom, C.nedoHem
    C.nedoTear, C.nedoTearRoom, C.nedoHem = "1", "512", "1"
    try:
        cloth = C.cloth = C.Cloth(y_offset=2.2, num_x=200, num_y=200, spacing=0.03)
        cloth.init_headless()
        sides, _ = C.tear.shared_edges(cloth.hostTriIds, cloth.numParticles)
        across = C.tear.across_coefficients(cloth.restPos.numpy(), sides)
        drawn = cloth.restPos.numpy() * [1.4, 0.0, 1.4] + [0.0, 3.5, 0.0]
        for run in range(runs):
            C.sphere = C.Sphere(center=wp.vec3(9.0, 0.6, 0.0), radius=0.5)
            cloth.anchors[:] = []
            cloth.hostInvMass.numpy()[:] = 1.0
            cloth.reset()
            cloth.hostPos.numpy()[:] = drawn
            cloth.driver.reset(cloth.hostPos)
            cloth.lock_corners()
            most = cuts = 0.0
            for frame in range(420):
                if frame == 150:
                    middle = cloth.hostPos.numpy()[cloth.numParticles // 2]
                    C.sphere = C.Sphere(center=wp.vec3(0.0, float(middle[1]) - 0.28, 0.0), radius=0.25)
                if frame >= 150:
                    C.sphere.translate(wp.vec3(0.0, 0.1 / 60.0, 0.0))
                cloth.update_anchors()
                cloth.simulate()
                C.sphere.post_render()
                wp.synchronize()
                cuts = cloth.tearing.cuts
                if cuts:
                    break
                if frame >= 150 and frame % 10 == 0:
                    x = cloth.hostPos.numpy().astype(np.float64)
                    near = np.linalg.norm(x[sides[:, 0, 0]] - np.array(C.sphere.center), axis=1) < 1.0
                    most = max(most, C.tear.stretch_across_host(x, sides, across)[near].max())
            print(f"run {run}: largest stretch round the sphere {most:.2f}, {cuts:.0f} edges cut", flush=True)
            assert not cuts, "the cloth tore"
            assert most < 1.17, "the cloth kept the sphere's print"
    finally:
        C.nedoTear, C.nedoTearRoom, C.nedoHem = kept


if __name__ == "__main__":
    test_slow_push()
    print("test_slow_push: ok", flush=True)
