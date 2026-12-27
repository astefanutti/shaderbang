# SPDX-License-Identifier: Apache-2.0
"""How many time steps a drawn frame runs, for a scene that keeps its pace by the clock.

A display shows a picture at a refresh, never between two. An application that advances its scene by a fixed time
every drawn frame therefore changes pace with its frames' cost: twice as fast when a frame fits one refresh as when it
takes two. :class:`Pace` counts the time steps that the clock has made due since the last frame instead, and lets a
frame run no more of them than it can finish in time for its refresh: the scene then slows down where the device
cannot follow, and the picture does not. What a frame had no time for is dropped, never made up later.

It is plain Python, reads one clock (``clock``, which a test can replace) and knows the display from the frames' own
times alone.
"""

import math
import time
from collections import deque

LOOPS = ("wait", "ahead", "free")


class Pace:
    """The time steps of each frame.

    Args:
        pace: scene time over clock time (1: real time).
        step: duration of a time step [s].
        most: most time steps of a frame. The fewest is one.
        loop: how the display's loop runs: ``"wait"``, a frame starts when the last picture is shown; ``"ahead"``, it
            starts as soon as the last frame is drawn, while that picture waits for its refresh (triple buffering);
            ``"free"``, pictures wait for no refresh, and the frames are held to no time.
        clock: a function that gives the time [s].

    Every frame calls `begin` first, then `steps` when the scene runs or `skip` when it does not, `ran` when the time
    steps are done, and `end` when the picture is drawn. A scene that does something more once in several time steps
    says so with `look` (a cloth that tears looks for edges to cut).
    """

    TIMES = 3
    """Times between two starts at refreshes that give the refresh, by their median: one start that was taken for one at
    a refresh and was not, as where the display starts, does not count."""
    FRAMES = 30
    """The frames whose starts are kept, and after which times that may be of several refreshes will do."""
    SPARE = 0.001
    """Time a frame is to be ready before its refresh [s]: what its cost changes by from the last frame's, and what the
    loop does before and after the calls to this class."""
    WAITED = 0.002
    """A frame that starts this much after the last one was drawn waited for a refresh [s]: more than the loop does
    between the two."""

    def __init__(self, pace: float, step: float, most: int, *, loop: str = "wait", clock=time.perf_counter):
        self.pace, self.step, self.most = float(pace), float(step), int(most)
        if loop not in LOOPS:
            raise ValueError(f"loop={loop!r}: choose one of {', '.join(LOOPS)}")
        self.loop, self.clock = loop, clock
        self.refresh = math.inf
        """Time between two refreshes of the display [s], once the frames have shown it."""
        self.cost = 0.0
        """What a time step of the last frame took [s]."""
        self.rest = 0.0
        """What the last frame took beside its time steps and its look [s]."""
        self.looked = 0.0
        """What the last look took [s]: the next one is expected to take as long."""
        self.until_look = math.inf
        """Time steps until the next look."""
        self.dropped = 0
        """Time steps that were due and that no frame had time for."""
        self._due = 0.0  # time steps the clock has made due, a part of one included
        self._starts = deque(maxlen=self.FRAMES + 1)
        self._start = self._end = None
        self._until = math.inf  # the refresh this frame's picture is for
        self._ran = None
        self._look = 0.0  # what this frame's look took

    def begin(self):
        """A frame starts."""
        now = self.clock()
        elapsed = 0.0 if self._start is None else max(now - self._start, 0.0)
        # Whether it starts at a refresh: it waited for one.
        waited = self._end is not None and (self.loop == "wait" or now - self._end > self.WAITED)
        # Whether the last frame's time is one refresh, not several. With "ahead" it is when both frames waited: a frame
        # that takes longer finds the last picture shown, and the next one waits for nothing. A frame that waits for its
        # own picture spends all its refreshes but the last at work: it had one if its work is less than half its time.
        one = self.loop == "ahead" or waited and 2.0 * (self._end - self._start + self.WAITED) < elapsed
        self._start, self._ran, self._look = now, None, 0.0
        self._starts.append((now, waited, one))
        known, before = self.refresh < math.inf, self._until
        self._find_refresh()
        if self.refresh == math.inf:
            self._due += elapsed * self.pace / self.step
            return
        # The refresh this frame's picture is for: the next one, or with "ahead" the one after the last picture's.
        if self.loop != "ahead":
            self._until = now + self.refresh
        elif waited or not known:
            self._until = now + 2.0 * self.refresh
        else:
            while self._until < self._end:  # the last picture came late
                self._until += self.refresh
            self._until += self.refresh
        # Due is the time between the refreshes of the two pictures, whatever the jitter of the frames' starts.
        if known:
            self._due += max(1, round((self._until - before) / self.refresh)) * self._each()
        else:
            self._due = self._each()

    def _find_refresh(self):
        """The refresh, from the starts of the last frames."""
        starts = list(self._starts)
        several = self.refresh < math.inf or len(starts) > self.FRAMES  # times of several refreshes count too
        between = sorted(b - a for (a, first, _), (b, second, one) in zip(starts, starts[1:])
                         if first and second and (one or several))
        if self.loop == "free" or len(between) < self.TIMES:
            return
        middle = between[len(between) // 2]
        if self.refresh < math.inf and self.loop != "ahead":
            middle /= max(1, round(middle / self.refresh))
        wrong = abs(middle - self.refresh) > 0.02 * middle  # or not known yet
        if wrong:
            self.refresh = middle
        # Finer: the mean from the first to the last of the starts at refreshes, at once where the refresh is new.
        waits = [start for start, waited, _ in starts if waited]
        mean = (waits[-1] - waits[0]) / max(1, round((waits[-1] - waits[0]) / middle))
        if abs(mean - middle) < 0.02 * middle:
            self.refresh += (mean - self.refresh) / (1 if wrong else self.FRAMES)

    def _each(self) -> float:
        """Time steps that a refresh makes due."""
        return self.refresh * self.pace / self.step

    def skip(self):
        """The scene does not run by the clock in this frame (paused, or stepped by hand)."""
        self._due = 0.0

    def _fit(self) -> int:
        """Time steps that this frame has time for before its refresh."""
        if self._until == math.inf and self.loop != "free":
            # One until the refresh is known: short frames show it soonest, the first four to six of a scene whose
            # frames fit in one.
            return 1
        if self._until == math.inf or self.cost <= 0.0:
            return self.most
        time = self._until - self.SPARE - self._start - self.rest
        count = int(time / self.cost)
        if count >= self.until_look:  # with the look, or else the steps before it
            count = max(int((time - self.looked) / self.cost), self.until_look - 1)
        return max(1, min(self.most, count))

    def steps(self) -> int:
        """The time steps this frame runs, one at least."""
        # A quarter of a step early or late is on time: where a refresh makes two steps and a half due, two and three
        # then run in turn, though the refresh is known only nearly.
        due = int(self._due + 0.25)
        count = max(1, min(due, self._fit(), self.most))
        self.dropped += max(due - count, 0)
        self._due = max(self._due - max(due, count), -0.25)
        return count

    def ran(self, count: int, seconds: float, usual: bool = True):
        """The frame's ``count`` time steps took ``seconds``. Not ``usual``: they took something that the next frame's
        will not (a graph was captured), and say nothing about it."""
        self._ran = (count, seconds, usual)

    def look(self, until: int, seconds: float | None = None):
        """The scene looks once in several time steps, next after ``until`` more. ``seconds``: what this frame's look
        took, None when it had none."""
        self.until_look = until
        if seconds is not None:
            self.looked = self._look = seconds

    def end(self, at: float | None = None):
        """The frame's picture is drawn: now, or at the time ``at`` [s], told before the next frame begins."""
        if self._start is None:
            return
        self._end = self.clock() if at is None else at
        if self._ran is not None:
            count, seconds, usual = self._ran
            if usual:
                self.cost = seconds / count
            self.rest = max(self._end - self._start - seconds - self._look, 0.0)
