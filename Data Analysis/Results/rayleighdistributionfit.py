from scipy import stats
from scipy.optimize import curve_fit
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def distance(x1, y1, x2, y2):
    return np.sqrt((x2-x1)**2 + (y2-y1)**2)

def rayleigh(r, t, D):
    return (r / (2 * D * t)) * (np.exp((-r**2)/(4 * D * t)))

def group_chi_square_bins(observed, expected, minimum_expected=5):
    grouped_observed = []
    grouped_expected = []
    observed_sum = 0
    expected_sum = 0

    for observed_count, expected_count in zip(observed, expected):
        observed_sum += observed_count
        expected_sum += expected_count
        if expected_sum >= minimum_expected:
            grouped_observed.append(observed_sum)
            grouped_expected.append(expected_sum)
            observed_sum = 0
            expected_sum = 0

    if expected_sum > 0:
        if not grouped_expected:
            raise ValueError("Not enough observations for a chi-square goodness-of-fit test.")
        grouped_observed[-1] += observed_sum
        grouped_expected[-1] += expected_sum

    return np.asarray(grouped_observed), np.asarray(grouped_expected)

if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent #pulls the local repository path automatically from computer assuming this file is 2 sub-folders deep

    px = 0.12048
    dpx = 0.003
    step_sizes = np.array([])
    for i in range(1, 24):
        df = pd.read_table(PROJECT_ROOT / f"Raw_Data/Position_Data/data{i}.txt", header=1)
        df.columns = df.columns.str.strip()
        x = df['X (pixels)'].to_numpy()
        y = df['Y (pixels)'].to_numpy()
        x1 = x[1:]
        y1 = y[1:]
        x1 = np.append(x1, 0)
        y1 = np.append(y1, 0)
        x = x*px
        y = y*px
        x1 = x1*px
        y1 = y1*px
        distances = distance(x, y, x1, y1)
        step_sizes = np.append(step_sizes, distances[:-1])

    # std_dev = np.std(step_sizes)
    # max_value = max(step_sizes)
    # mean = np.mean(step_sizes)
    # while np.abs(max_value - mean) > 3 * std_dev:
    #     max_index = np.argmax(step_sizes)
    #     step_sizes = np.delete(step_sizes, max_index)
    #     std_dev = np.std(step_sizes)
    #     max_value = max(step_sizes)
        # print(max_value, max_index)
    
    # print(max(step_sizes))
    # print(step_sizes)
    # print(len(step_sizes))

    n = 100

    freq, bin_edges = np.histogram(step_sizes, bins=n, density=True)
    bins = (bin_edges[:-1] + bin_edges[1:])/2

    dt = 0.5
    dt_err = 0.03
    D_guess = np.mean(step_sizes**2) / (4 * dt)
    y, cov = curve_fit(lambda r, D: rayleigh(r, dt, D), bins, freq, p0=[D_guess], bounds=(0, np.inf))

    D_fit = y[0]
    D_fit_err = np.sqrt(cov[0, 0])
    D_pixel_err = D_fit * 2 * dpx / px
    D_time_err = D_fit * dt_err / dt
    D_total_err = np.sqrt(D_fit_err**2 + D_pixel_err**2 + D_time_err**2)
    r_fit = np.linspace(0, max(step_sizes), n)
    rayleigh_fit = rayleigh(r_fit, dt, D_fit)

    observed, bin_edges = np.histogram(step_sizes, bins=np.linspace(0, max(step_sizes), n + 1))
    scale = np.sqrt(2 * dt * D_fit)
    expected = len(step_sizes) * np.diff(stats.rayleigh.cdf(bin_edges, scale=scale))
    expected = np.append(expected, len(step_sizes) * stats.rayleigh.sf(bin_edges[-1], scale=scale))
    observed = np.append(observed, 0)
    grouped_observed, grouped_expected = group_chi_square_bins(observed, expected)
    degrees_of_freedom = len(grouped_observed) - 2
    if degrees_of_freedom <= 0:
        raise ValueError("Not enough populated bins for a chi-square goodness-of-fit test.")
    chi_square = stats.chisquare(grouped_observed, grouped_expected, ddof=1)
    chi_square_err = np.sqrt(2 * degrees_of_freedom)
    reduced_chi_square = chi_square.statistic / degrees_of_freedom
    reduced_chi_square_err = np.sqrt(2 / degrees_of_freedom)

    print(f"D fit from curve: {D_fit:.6g} +/- {D_fit_err:.2g} um^2/s (fit error)")
    print(f"D total uncertainty: +/- {D_total_err:.2g} um^2/s")
    print(f"  pixel-scale contribution: +/- {D_pixel_err:.2g} um^2/s")
    print(f"  frame-time contribution: +/- {D_time_err:.2g} um^2/s")
    print(f"Chi-square goodness of fit: chi^2 = {chi_square.statistic:.2f} "
          f"+/- {chi_square_err:.2f}, dof = {degrees_of_freedom}, "
          f"reduced chi^2 = {reduced_chi_square:.2f} "
          f"+/- {reduced_chi_square_err:.2f}, p = {chi_square.pvalue:.4g}")

    plt.hist(step_sizes, bins=n, density=True)
    plt.plot(r_fit, rayleigh_fit, label="Rayleigh Curve Fit")
    equation = (
        rf"$f(r) = \frac{{r}}{{{2 * D_fit * dt:.4g}}}"
        rf"\exp\left(-\frac{{r^2}}{{{4 * D_fit * dt:.4g}}}\right)$"
        # "\n"
        # rf"$D = {D_fit:.4g}\ \mathrm{{\mu m^2/s}},\quad "
        # rf"\Delta t = {dt:g}\ \mathrm{{s}}$"
    )
    plt.gca().text(
        0.98, 0.97, equation, transform=plt.gca().transAxes,
        ha="right", va="top",
        bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
    )
    plt.legend()
    plt.title("Rayleigh Distribution")
    plt.xlabel("Step Sizes (um)")
    plt.ylabel("Frequency")
    plt.savefig("Rayleigh Distribution Fit")
    plt.show()