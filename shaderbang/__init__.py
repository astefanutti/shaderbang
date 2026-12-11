# Copyright (C) 2025 Antonin Stefanutti <antonin.stefanutti@gmail.com>
# SPDX-License-Identifier: MIT

from ctypes import *
from threading import Event, Thread
import os
import signal


_lib_path = os.path.join(os.path.dirname(__file__), "_shaderbang.so")
lib = CDLL(_lib_path)


# Must match struct options in lib/common.h, field for field.
# New fields are added at the end.
class OPTIONS(Structure):
    _fields_ = [
        ("device",          c_char_p),
        ("connector",       c_int),
        ("mode",            c_ubyte * 32),
        ("refresh",         c_int),
        ("format",          c_uint32),
        ("modifier",        c_uint64),
        ("async_page_flip", c_bool),
        ("atomic_drm_mode", c_bool),
        ("surfaceless",     c_bool),
        ("frames",          c_uint),
        ("triple_buffer",   c_bool),
    ]


# A _shaderbang.so built from other sources ignores the options it does not
# know, or reads past the end of the structure: compare the sizes. One without
# restore_mode(), which run() below calls, is older than run(): its stop() may
# still cancel the render thread, which run() is not written for.
try:
    lib.options_size.restype = c_size_t
    lib.restore_mode.restype = None
    _options_size = lib.options_size()
except AttributeError:
    _options_size = None
if _options_size != sizeof(OPTIONS):
    raise ImportError(f"{_lib_path} was not built from the sources of this shaderbang package: "
                      "rebuild it with make")


def options(args):
    c_opts = OPTIONS()
    if args.device:
        c_opts.device = bytes(args.device.as_posix(), 'utf-8')
    if args.connector:
        c_opts.connector = c_int(args.connector)
    else:
        c_opts.connector = -1
    if args.mode:
        c_opts.mode = (c_ubyte * 32)(*bytes(args.mode, 'utf-8'))
    if args.refresh:
        c_opts.refresh = c_int(args.refresh)
    if args.async_page_flip:
        c_opts.async_page_flip = c_bool(True)
    if args.atomic_drm_mode:
        c_opts.atomic_drm_mode = c_bool(True)
    # optional, for the applications whose parser predates the option:
    if getattr(args, "triple_buffer", False):
        c_opts.triple_buffer = c_bool(True)
    if args.frames:
        c_opts.frames = c_uint(args.frames)
    return c_opts


def run(opts, timeout=5):
    """Initializes the library with the options, and runs the render loop until
    it ends on its own (the frames count, input on stdin, an error), or until
    SIGINT, SIGTERM or SIGHUP stops it. After a stop, it waits for the render
    thread to end at most timeout seconds, plus up to 0.1 s, or longer while
    other threads hold the GIL; further signals do not shorten that wait. If
    the thread has not ended by then, it is left running and the display mode
    is restored at once, and again when the program exits, unless a signal
    ends it first. Returns the error of init() or of starting the render
    thread, or 0.

    The signals do not kill the program, which can then exit normally, and so
    restore the display mode. Their handlers are replaced, and the signals are
    ignored once it returns, so that they cannot interrupt that exit either:
    call it last. If the render thread was left running, though, they get
    their default action instead: the display mode is restored already, and a
    signal can then end an exit that hangs on that thread. It also ends an
    exit that would not have hung, without the second restore. A signal
    ignored on entry, e.g., SIGHUP under nohup, stays ignored. Must be called
    from the main thread.
    """
    stop_signals = {s for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
                    if signal.getsignal(s) != signal.SIG_IGN}
    stopping = []
    after = signal.SIG_IGN

    def stop(signum, frame):
        stopping.append(signum)
        lib.stop()

    for s in stop_signals:
        signal.signal(s, stop)
    try:
        ret = lib.init(byref(opts))
        # No render loop if init() failed, or if a stop signal came meanwhile
        if ret != 0 or stopping:
            return ret
        ret = lib.run()
        if ret != 0:
            return ret
        ended = Event()
        Thread(target=lambda: (lib.join(), ended.set()), daemon=True).start()
        # Python runs the handler in the main thread only, and a signal that
        # the kernel delivers to another thread does not wake it: so wait in
        # short steps.
        while not ended.wait(0.1):
            if stopping:
                if not ended.wait(timeout):
                    # The render thread is left behind, with whatever it
                    # holds: if that is the lock of sys.stdout, for instance,
                    # Python aborts at exit, or hangs, before the library's
                    # exit handler restores the display mode. So restore it
                    # now, and let a signal end the program from here on.
                    lib.restore_mode()
                    after = signal.SIG_DFL
                break
        return 0
    finally:
        # Ignored from here on, unless the render thread was left behind: a
        # further signal, e.g., the second SIGHUP of a terminal hang-up (the
        # kernel and the shell send one each), would otherwise kill the
        # program before the library's exit handler restores the display
        # mode. Python itself puts back the default action of the signals it
        # handles when it finalizes, before that handler runs; ignored
        # signals stay ignored.
        for s in stop_signals:
            signal.signal(s, after)
