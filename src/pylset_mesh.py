# Copyright (C) 2026 Håkan Hallberg
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE file for full license text

from typing import Any

class setup_mesh:
    """
    Finite element discretization for pyLSET (planned).

    This class will hold the finite element discretization of the level set
    fields, including adaptive remeshing along interfaces (level set zero
    contours). It is a placeholder in the present version, which uses fixed
    Cartesian grids and finite differences only.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """
        Placeholder constructor.

        Raises
        ------
        NotImplementedError
            Always, since the finite element option is planned for a later version.
        """
        raise NotImplementedError("The finite element discretization is planned for a later version of pyLSET")
