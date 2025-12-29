"""Script to check results while implementing."""

import matplotlib.pyplot as plt
import numpy as np

from cfd._core import (
    Diffusion1d,
    LinearConvection1d,
    NonLinearConvection1d,
    compute_phi,
)


def plot_1d_stuff():
    """Plots of 1D systems."""
    lc_system = LinearConvection1d(41, 2.0, 1.0, (0.5, 1.0))
    lc_system.simulate(20)

    nlc_system = NonLinearConvection1d(41, 2.0, (0.5, 1.0))
    nlc_system.simulate(20, 0.025)

    diff_system = Diffusion1d(41, 2.0, 0.3, (0.5, 1.0))
    diff_system.simulate(20)

    _, axes = plt.subplots(1, 3, layout="constrained", figsize=(10, 3))

    x = np.linspace(0, lc_system.width, lc_system.nx)
    axes[0].plot(x, lc_system.state)
    axes[0].set_title("Linear convection")

    x = np.linspace(0, nlc_system.width, nlc_system.nx)
    axes[1].plot(x, nlc_system.state)
    axes[1].set_title("Nonlinear convection")

    x = np.linspace(0, diff_system.width, diff_system.nx)
    axes[2].plot(x, diff_system.state)
    axes[2].set_title("Diffusion")

    plt.show()


def main():
    """Run simulations, generate plots."""
    compute_phi()


if __name__ == "__main__":
    main()
