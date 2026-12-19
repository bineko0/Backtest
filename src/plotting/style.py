"""Look shared by every chart"""
import matplotlib.pyplot as plt


def apply_style():
    plt.style.use("dark_background")
    plt.rcParams.update({"figure.figsize": (12, 6), "axes.grid": True, "grid.alpha": 0.2})
