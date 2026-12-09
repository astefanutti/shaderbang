# Copyright (C) 2025 Antonin Stefanutti <antonin.stefanutti@gmail.com>
# SPDX-License-Identifier: MIT

from ctypes import *
import os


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
# know, or reads past the end of the structure: compare the sizes.
try:
    lib.options_size.restype = c_size_t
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
