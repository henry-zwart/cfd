import numpy as np
import numpy.typing as npt

class LinearConvection1d:
    nx: int
    width: float
    dx: float
    c: float
    state: npt.NDArray[np.float64]

    def __init__(
        self,
        nx: int,
        width: float,
        c: float,
        one_range: tuple[float, float],
    ) -> None:
        """Construct a linear convection system."""
        ...

    def simulate(self, nt: int) -> None:
        """Advance simulation by a given number of steps."""
        ...

    def update(self, dt: float) -> None:
        """Advance simulation by a single step."""

class NonLinearConvection1d:
    nx: int
    width: float
    dx: float
    state: npt.NDArray[np.float64]

    def __init__(
        self,
        nx: int,
        width: float,
        one_range: tuple[float, float],
    ) -> None:
        """Construct a nonlinear convection system."""
        ...

    def simulate(self, nt: int, dt: float) -> None:
        """Advance simulation by a given number of steps."""
        ...

    def update(self, dt: float) -> None:
        """Advance simulation by a single step."""

class Diffusion1d:
    nx: int
    width: float
    dx: float
    nu: float
    state: npt.NDArray[np.float64]

    def __init__(
        self,
        nx: int,
        width: float,
        nu: float,
        one_range: tuple[float, float],
    ) -> None:
        """Construct a linear convection system."""
        ...

    def simulate(self, nt: int) -> None:
        """Advance simulation by a given number of steps."""
        ...

    def update(self, dt: float) -> None:
        """Advance simulation by a single step."""

def compute_phi(): ...
