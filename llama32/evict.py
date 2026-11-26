#!/usr/bin/env python3
"""Drops the named files (or all files under named directories) from the page cache
(posix_fadvise DONTNEED; own files, no root). On the GB10's unified memory the page cache counts as
GPU memory in use, which cp_commit and cp_prove test at their start (GPU_IN_USE_MIB)."""
import os, sys
for top in sys.argv[1:]:
    for root, _, files in (os.walk(top) if os.path.isdir(top) else [(os.path.dirname(top), None, [os.path.basename(top)])]):
        for f in files:
            p = os.path.join(root, f)
            try:
                fd = os.open(p, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
            except OSError:
                pass
