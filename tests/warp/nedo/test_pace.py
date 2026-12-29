# SPDX-License-Identifier: Apache-2.0
"""Tests of the scene's pace by the clock (shaderbang/warp/nedo/pace.py), against a display that is played here.

Run from the root of the repository: ``python tests/warp/nedo/test_pace.py``.
"""

import math
import os
import sys
from collections import Counter

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests", "warp"), os.path.dirname(os.path.abspath(__file__))]

from helpers import main  # noqa: E402
from shaderbang.warp.nedo.pace import Pace  # noqa: E402

STEP = 1.0 / 150.0


def play(pace, seconds, cost, rest=0.004, hz=60.0, jitter=0.0, seed=0):
    """Frames of ``pace`` on a display of ``hz`` for ``seconds``: ``cost(t)`` a time step, ``rest`` a frame beside
    them. Returns (when each picture is shown, its time steps)."""
    refresh, rng = 1.0 / hz, np.random.default_rng(seed)
    now, last, out = [0.0], 0.0, []
    pace.clock = lambda: now[0]
    while now[0] < seconds:
        now[0] += rng.uniform(0.0, jitter)
        pace.begin()
        n = pace.steps()
        took = n * cost(now[0])
        now[0] += took
        pace.ran(n, took)
        now[0] += rest
        pace.end()
        ready = max(now[0], last) if pace.loop == "ahead" else now[0]
        last = (math.floor(ready / refresh + 1e-9) + 1) * refresh
        now[0] = ready if pace.loop == "ahead" else last
        out.append((last, n))
    return out


def rate(out, start, end):
    """The scene's pace and the pictures a second between two times."""
    n = [k for t, k in out if start < t <= end]
    return sum(n) * STEP / (end - start), len(n) / (end - start)


def test_real_time_at_rest():
    """Cheap frames keep the pace asked for and a picture at every refresh, two and three time steps in turn at 60 Hz,
    also with a clock that is up to half a millisecond late, once the refresh is known."""
    for loop in ("wait", "ahead"):
        for hz, want in ((60.0, {2, 3}), (50.0, {3}), (30.0, {5})):
            out = play(Pace(1.0, STEP, 5, loop=loop), 6.0, lambda t: 0.0017, hz=hz, jitter=0.0005)
            pace, pictures = rate(out, 1.5, 6.0)
            assert abs(pace - 1.0) < 0.01 and abs(pictures - hz) < 0.5, (loop, hz, pace, pictures)
            assert {n for t, n in out if t > 1.5} == want, Counter(n for t, n in out if t > 1.5)
            if hz == 60.0:
                n = [k for t, k in out if t > 1.5]
                assert all(a != b for a, b in zip(n, n[1:])), "two and three do not run in turn"
    # Twice real time is all that five time steps a frame can do at 60 Hz.
    assert abs(rate(play(Pace(4.0, STEP, 5), 6.0, lambda t: 0.0017), 1.5, 6.0)[0] - 2.0) < 0.01


def test_starts_at_its_pace():
    """The scene has the pace asked for from its sixth frame on, on displays of any rate that one time step leaves half
    a refresh (with "ahead", any time over)."""
    for loop, rates in (("wait", (50.0, 60.0, 75.0)), ("ahead", (50.0, 60.0, 75.0, 120.0, 144.0))):
        for asked in (1.0, 2.0):
            for hz in rates:
                pace = Pace(asked, STEP, 5, loop=loop)
                out = play(pace, 1.0, lambda t: 0.0012, rest=0.002, hz=hz, jitter=0.0003)
                assert abs(pace.refresh * hz - 1.0) < 0.02, (loop, asked, hz, 1.0 / pace.refresh)
                got = rate(out, out[5][0], out[5][0] + 0.4)[0]
                assert abs(got - min(asked, 5 * STEP * hz)) < 0.12 * asked, (loop, asked, hz, got)


def test_slow_first_frames():
    """First frames that all take two refreshes do not make the display one of half its rate, though all the time steps
    of a frame take more than a refresh afterwards too."""
    for loop in ("wait", "ahead"):
        for hz in (50.0, 60.0, 75.0):
            for slow in (5, 20):
                pace, frames = Pace(2.0, STEP, 5, loop=loop), [0]

                def cost(t):
                    frames[0] += 1
                    return (1.3 if frames[0] <= slow else 0.23) / hz
                out = play(pace, 2.0, cost, rest=0.001, hz=hz)
                assert abs(pace.refresh * hz - 1.0) < 0.02, (loop, hz, slow, 1.0 / pace.refresh)
                assert rate(out, 1.0, 2.0)[1] > hz - 1.5, (loop, hz, slow, rate(out, 1.0, 2.0))


def test_what_gives_way():
    """Time steps of 4.7 ms: five do not fit a refresh, nor do three. The pictures keep their rate and the scene slows
    down; in a loop that draws ahead both keep."""
    def run(**k):
        return rate(play(Pace(1.0, STEP, 5, **k), 8.0, lambda t: 0.0047 if t > 1.0 else 0.0017), 2.0, 8.0)
    pace, pictures = run()
    assert abs(pace - 0.8) < 0.02 and pictures > 59.0, (pace, pictures)
    pace, pictures = run(loop="ahead")
    assert abs(pace - 1.0) < 0.02 and pictures > 59.0, (pace, pictures)


def test_no_race_after_a_slow_stretch():
    """What a slow stretch, a long frame or a pause left undone is dropped: afterwards the pace is the one asked for,
    and no frame runs more time steps than a refresh makes due."""
    for loop in ("wait", "ahead"):
        pace = Pace(1.0, STEP, 5, loop=loop)
        out = play(pace, 8.0, lambda t: 0.03 if 2.0 < t < 4.0 else 0.0017)
        assert abs(rate(out, 4.5, 8.0)[0] - 1.0) < 0.02, (loop, rate(out, 4.5, 8.0))
        assert max(n for t, n in out if t > 4.5) == 3
        assert min(n for t, n in out if 2.5 < t < 4.0) == 1
    now = [0.0]
    pace = Pace(1.0, STEP, 5, clock=lambda: now[0])
    for k in range(10):
        pace.begin()
        assert 1 <= pace.steps() <= 3
        now[0] += 1.0 / 60.0
    for k in range(600):  # paused for ten seconds
        pace.begin()
        pace.skip()
        now[0] += 1.0 / 60.0
    pace.begin()
    assert pace.steps() <= 3


def test_finds_the_refresh():
    """The refresh is found from the frames' own times, never shorter than it is, in both loops."""
    for loop in ("wait", "ahead"):
        for hz in (30.0, 50.0, 60.0):
            pace = Pace(1.0, STEP, 5, loop=loop)
            play(pace, 5.0, lambda t: 0.0017 if int(t) % 2 else 0.006, hz=hz, jitter=0.0005)
            assert 0.98 / hz < pace.refresh < 1.02 / hz, (loop, hz, pace.refresh)
    # Also when frames of all the time steps that are due would take two refreshes from the start.
    for loop in ("wait", "ahead"):
        pace = Pace(1.0, 0.5 * STEP, 10, loop=loop)
        out = play(pace, 4.0, lambda t: 0.0019)
        assert 0.98 / 60.0 < pace.refresh < 1.02 / 60.0, (loop, pace.refresh)
        assert {n for t, n in out if t > 1.0} == {5}, Counter(n for t, n in out if t > 1.0)
    # Also when the first frames wait for no refresh, or the frames before say it wrong: 32 refreshes counted for 30.
    for wrong in (None, 1.0 / 64.0, 1.0 / 57.0):
        now = [0.0]
        pace = Pace(2.0, STEP, 5, loop="ahead", clock=lambda: now[0])
        shown = 0.0
        for k in range(300):
            if wrong and k == 100:
                pace.refresh = wrong
            pace.begin()
            n = pace.steps()
            now[0] += n * 0.0020
            pace.ran(n, n * 0.0020)
            now[0] += 0.003
            pace.end()
            now[0] += 0.0006 if k else 0.004  # the loop between two frames
            if k >= 3:  # the first ones wait for nothing
                now[0] = max(now[0], shown)
            shown = (math.floor(now[0] * 60.0 + 1e-9) + 1) / 60.0
        assert abs(60.0 * pace.refresh - 1.0) < 0.005 and n == 5, (wrong, pace.refresh, n)
    pace = Pace(1.0, STEP, 5, loop="free")
    play(pace, 3.0, lambda t: 0.0017)
    assert pace.refresh == math.inf


def test_the_look_is_no_part_of_a_frames_rest():
    """What a look takes is kept apart: the frame after it has all its steps, and a frame that would end with a look
    has time for it, or runs the steps before it."""
    now = [0.0]
    pace = Pace(1.0, STEP, 5, loop="wait", clock=lambda: now[0])
    pace.refresh, pace.cost, pace.rest, pace._until = 1.0 / 60.0, 0.003, 0.001, 0.0

    def frame(look=0.0):  # at a refresh, with more steps due than fit; ``look``: what its look takes if it has one [s]
        pace._due = 9.0
        now[0] = max(now[0], pace._until)
        pace.begin()
        count, until = pace.steps(), pace.until_look
        now[0] += count * 0.003
        pace.ran(count, count * 0.003)
        now[0] += look if count >= until else 0.0
        pace.look(5 if count >= until else until - count, look if count >= until else None)
        now[0] += 0.001
        pace.end()
        return count, now[0] < pace._until

    pace.look(1)
    assert frame(0.008) == (4, False)  # the first look that takes long is not foreseen: this frame is late
    assert abs(pace.rest - 0.001) < 1e-9 and abs(pace.looked - 0.008) < 1e-9, (pace.rest, pace.looked)
    assert frame() == (4, True)  # no look in it: as many as fit
    assert frame(0.008) == (2, True)  # those that fit with the look
    pace.look(3)
    assert frame() == (2, True)  # three steps and a look do not fit: the two before it
    assert frame(0.0) == (2, True) and frame() == (4, True) and frame(0.0) == (4, True)  # the last look took nothing


if __name__ == "__main__":
    main(globals())
