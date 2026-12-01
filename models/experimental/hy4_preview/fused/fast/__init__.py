# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""A device session server for kernel tests that answer in seconds (``fastd.py`` and ``client.py`` say how).

``fastd.py`` (the dispatcher, standard library only) and ``client.py`` are run by PATH, never imported through this
package: they must start without torch or ttnn. ``worker.py`` is the process that has the device open.
"""
