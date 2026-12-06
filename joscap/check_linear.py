"""Convergence and sanity checks of a linear GENE run, built on genetools.

Usage:
    python check_linear.py <GENE output dir> [--save <figure dir>] [--windows 3] [--snapshots 6]

The figure folder is relative to the working directory, so give each run its own
when checking several, e.g. from the folder holding one run folder per scan value:

```bash
for run in */; do
    python check_linear.py "$run" --save "${run}convergence_check"
done
grep -H -E "^ +gamma |f = omega" */convergence_check/mode_summary.txt
```
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")  # no display needed on the cluster; figures go to files
import matplotlib.pyplot as plt

from genetools import Run
from genetools.io.omega import read_omega


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("rundir", help="GENE output directory (diagdir)")
    parser.add_argument("--save", default="convergence_check",
                        help="folder for the figures")
    parser.add_argument("--windows", type=int, default=3,
                        help="consecutive time windows over the second half of the run")
    parser.add_argument("--snapshots", type=int, default=6,
                        help="late field snapshots overlaid in the mode-structure plots")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# 0. Background profiles the run actually used
# ---------------------------------------------------------------------------

def plot_background_profiles(run, fields, figdir):
    """T, n and their gradients from GENE's profiles_<species> output, against the mode envelope."""
    try:
        profiles = run.eq_profiles
    except (FileNotFoundError, ValueError) as error:
        print(f"\nBackground profiles not plotted: {error}")
        return

    x_over_a = np.asarray(run.coords[0]["x_o_a"])
    lower, upper = buffer_masks(run, len(x_over_a))
    phi_last = np.abs(fields[-1, 0])
    radial_envelope = np.sqrt(np.mean(phi_last**2, axis=1))
    radial_envelope /= radial_envelope.max()

    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    for species, profile in profiles.items():
        axes[0].plot(profile["x_o_a"], profile["T"], label=species)
        axes[1].plot(profile["x_o_a"], profile["n"], label=species)
        axes[2].plot(profile["x_o_a"], profile["omt"], label=species)
        axes[3].plot(profile["x_o_a"], profile["omn"], label=species)

    axes[0].set_ylabel("T [keV]")
    axes[1].set_ylabel(r"n [$10^{19}\,$m$^{-3}$]")
    axes[2].set_ylabel(r"$\omega_T = L_{\rm ref}/L_T$")
    axes[3].set_ylabel(r"$\omega_n = L_{\rm ref}/L_n$")

    for axis in axes:
        for mask in (lower, upper):
            if mask.any():
                axis.axvspan(x_over_a[mask][0], x_over_a[mask][-1], color="grey", alpha=0.25)
        axis.set_xlabel(r"$x/a$  (grey: Krook buffers)")
        axis.grid(True)
        axis.legend(fontsize=8, loc="upper left")

    # Mode envelope on the gradient panels: where the mode sits relative to its drive
    for axis in axes[2:]:
        envelope_axis = axis.twinx()
        envelope_axis.fill_between(x_over_a, radial_envelope, color="C3", alpha=0.15)
        envelope_axis.set_ylim(0, 1.05)
        envelope_axis.set_ylabel(r"$|\phi|$ envelope (last time)", color="C3")

    fig.tight_layout()
    fig.savefig(figdir / "0_background_profiles.png", dpi=150)
    plt.close(fig)

    # Where the drive and the mode peak, inside the physical (non-buffer) region
    physical = ~(lower | upper)
    print(f"\nPeak of |phi| envelope (outside buffers): x/a = {x_over_a[physical][np.argmax(radial_envelope[physical])]:.3f}")
    for species, profile in profiles.items():
        for name in ("omt", "omn"):
            gradient = np.asarray(profile[name])[physical]
            print(f"  max {name:3s} {species:10s}: {gradient.max():8.3f} at x/a = {x_over_a[physical][np.argmax(gradient)]:.3f}")


# ---------------------------------------------------------------------------
# 1. Volume-averaged time traces
# ---------------------------------------------------------------------------

def plot_nrg_traces(run, figdir):
    """Log-scale traces: a converged linear mode is a straight line, with constant flux ratios."""
    nrg = run.nrg.data
    times = nrg["time"].values
    species_names = list(nrg["species"].values)
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))

    for species in species_names:
        density_sq = nrg["n_sq"].sel(species=species).values
        heat_flux = np.abs(nrg["Q_es"].sel(species=species).values)
        axes[0].semilogy(times, density_sq, label=species)
        axes[1].semilogy(times, heat_flux, label=species)

        # |n|^2 grows as exp(2 gamma t), so the local growth rate is half its log slope
        local_gamma = 0.5 * np.gradient(np.log(density_sq), times)
        axes[2].plot(times, local_gamma, label=species)

    # Flux ratios to the first species: one mode drives all species, so they settle to constants
    reference_flux = nrg["Q_es"].sel(species=species_names[0]).values
    for species in species_names[1:]:
        flux_ratio = nrg["Q_es"].sel(species=species).values / reference_flux
        axes[3].plot(times, flux_ratio, label=f"Q_es {species} / {species_names[0]}")
    gamma_ratio = nrg["Gamma_es"].sel(species=species_names[0]).values / reference_flux
    axes[3].plot(times, gamma_ratio, "--", label=f"Gamma_es / Q_es {species_names[0]}")

    axes[0].set_ylabel(r"$|n|^2$")
    axes[1].set_ylabel(r"$|Q_{es}|$")
    axes[2].set_ylabel(r"$\gamma_{\rm local} = \frac{1}{2}\, d\ln|n|^2/dt$")
    axes[3].set_ylabel("flux ratios")
    # The ratios are meaningless during the initial transient: show the second half
    axes[3].set_xlim(times[len(times) // 2], times[-1])
    for axis in axes:
        axis.set_xlabel(r"$t\;[L_{\rm ref}/c_{\rm ref}]$")
        axis.legend(fontsize=8)
        axis.grid(True)
    fig.tight_layout()
    fig.savefig(figdir / "1_nrg_traces.png", dpi=150)
    plt.close(fig)
    return times


# ---------------------------------------------------------------------------
# 2. Growth rate and frequency on consecutive windows
# ---------------------------------------------------------------------------

def print_growth_rate_windows(run, times, n_windows):
    """Fit gamma and omega on consecutive windows: converged means they agree."""
    t_start, t_end = times[0], times[-1]
    edges = np.linspace(t_start + 0.5 * (t_end - t_start), t_end, n_windows + 1)

    print("\nGrowth rate and frequency per time window (field-based fit):")
    print(f"{'window':>22} {'gamma':>12} {'omega':>12}")
    for lower, upper in zip(edges[:-1], edges[1:]):
        fit = run.growthrate.dataset(t=(lower, upper))
        print(f"  [{lower:8.2f}, {upper:8.2f}] {fit.attrs['gamma']:12.5g} {fit.attrs['omega']:12.5g}")

    # GENE's own convergence monitor, written only when it converged
    for ext in run.extensions:
        monitor = read_omega(run.path, ext)
        if monitor is None:
            print(f"  omega{ext}: absent or empty (GENE's monitor did not converge)")
        else:
            print(f"  omega{ext}: gamma={monitor['gamma'][-1]:.5g}  omega={monitor['omega'][-1]:.5g}")


# ---------------------------------------------------------------------------
# 3. Mode structure from the complex field (phase-independent)
# ---------------------------------------------------------------------------

def read_late_fields(run, n_snapshots):
    """Complex fields of the dominant ky at every snapshot of the second half of the run."""
    field_times = np.asarray(run.field.read_all_times())
    second_half = list(range(len(field_times) // 2, len(field_times)))

    times, fields = [], []
    for time, arrays in run.field.stream_selected(second_half):
        times.append(time)
        fields.append(np.asarray(arrays))   # (n_fields, nx, nky, nz)
    fields = np.asarray(fields)             # (nt, n_fields, nx, nky, nz)

    # Dominant ky: largest |phi| in the last snapshot (the only one when nky0 = 1)
    ky_index = int(np.argmax(np.abs(fields[-1, 0]).max(axis=(0, 2))))
    fields = fields[:, :, :, ky_index, :]    # (nt, n_fields, nx, nz)

    late = np.linspace(0, len(times) - 1, min(n_snapshots, len(times))).astype(int)
    return np.asarray(times), fields, late, ky_index


def normalised_envelope(field_xz):
    """|f|(x, z) scaled to unit maximum: removes both the growth and the oscillation phase."""
    envelope = np.abs(field_xz)
    return envelope / envelope.max()


def buffer_masks(run, nx):
    """Boolean masks of the lower and upper Krook buffer zones, from the run's own &nonlocal_x."""
    nonlocal_x = run.params.get(0).get("nonlocal_x", {}) or {}
    n_lower = int(nonlocal_x.get("l_buffer_size", 0.0) * nx)
    n_upper = int(nonlocal_x.get("u_buffer_size", 0.0) * nx)
    lower, upper = np.zeros(nx, bool), np.zeros(nx, bool)
    lower[:n_lower] = True
    if n_upper > 0:
        upper[-n_upper:] = True
    return lower, upper


def plot_envelope_maps(times, fields, late, x_over_a, z_axis, field_names, figdir):
    """Normalised |field|(x, z) at late times: the panels should look identical once converged."""
    n_rows, n_cols = len(field_names), len(late)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 2.8 * n_rows), squeeze=False)
    for row, name in enumerate(field_names):
        for column, snapshot in enumerate(late):
            envelope = normalised_envelope(fields[snapshot, row])
            axis = axes[row, column]
            mesh = axis.pcolormesh(x_over_a, z_axis / np.pi, envelope.T, vmin=0, vmax=1,
                                   cmap="viridis", shading="auto")
            axis.set_title(f"|{name}|/max  t={times[snapshot]:.1f}", fontsize=9)
            axis.set_xlabel(r"$x/a$")
            if column == 0:
                axis.set_ylabel(r"$z/\pi$")
    fig.colorbar(mesh, ax=axes, shrink=0.8)
    fig.savefig(figdir / "3a_envelope_maps.png", dpi=150)
    plt.close(fig)


def plot_envelope_profiles(run, times, fields, late, x_over_a, z_axis, figdir):
    """Radial and parallel envelopes of |phi|, overlaid at late times, with the buffers shaded."""
    lower, upper = buffer_masks(run, len(x_over_a))
    print(f"\nKrook buffers read from &nonlocal_x: {lower.sum()} lower and {upper.sum()} upper x points"
          + ("  (none found: check parameters.dat)" if not (lower.any() or upper.any()) else ""))
    fig, (axis_x, axis_z) = plt.subplots(1, 2, figsize=(12, 4))
    colours = plt.cm.viridis(np.linspace(0, 1, len(late)))

    for colour, snapshot in zip(colours, late):
        envelope = normalised_envelope(fields[snapshot, 0])
        radial = np.sqrt(np.mean(envelope**2, axis=1))
        parallel = np.sqrt(np.mean(envelope**2, axis=0))
        label = f"t={times[snapshot]:.1f}"
        axis_x.plot(x_over_a, radial / radial.max(), color=colour, label=label)
        axis_z.semilogy(z_axis / np.pi, parallel / parallel.max(), color=colour, label=label)

    for mask in (lower, upper):
        if mask.any():
            axis_x.axvspan(x_over_a[mask][0], x_over_a[mask][-1], color="grey", alpha=0.25)
    axis_x.set_xlabel(r"$x/a$  (grey: Krook buffers)")
    axis_x.set_ylabel(r"$\langle|\phi|^2\rangle_z^{1/2}$ (normalised)")
    axis_z.set_xlabel(r"$z/\pi$")
    axis_z.set_ylabel(r"$\langle|\phi|^2\rangle_x^{1/2}$ (normalised)")
    for axis in (axis_x, axis_z):
        axis.grid(True)
        axis.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figdir / "3b_envelope_profiles.png", dpi=150)
    plt.close(fig)

    # Share of the mode's |phi|^2 sitting inside the buffers, at the last time
    last_power = np.sum(np.abs(fields[-1, 0])**2, axis=1)
    buffer_share = last_power[lower | upper].sum() / last_power.sum()
    print(f"\nShare of |phi|^2 inside the Krook buffers (last time): {100 * buffer_share:.2f} %")


def plot_shape_change(times, fields, figdir):
    """Relative change of the normalised envelope between consecutive snapshots: should go to zero."""
    changes = []
    for snapshot in range(1, len(times)):
        current = normalised_envelope(fields[snapshot, 0])
        previous = normalised_envelope(fields[snapshot - 1, 0])
        changes.append(np.linalg.norm(current - previous) / np.linalg.norm(current))

    fig, axis = plt.subplots(figsize=(6, 4))
    axis.semilogy(times[1:], changes, ".-")
    axis.set_xlabel(r"$t\;[L_{\rm ref}/c_{\rm ref}]$")
    axis.set_ylabel(r"$\|e_k - e_{k-1}\| / \|e_k\|$")
    axis.set_title("mode-shape change between snapshots")
    axis.grid(True)
    fig.tight_layout()
    fig.savefig(figdir / "3c_shape_change.png", dpi=150)
    plt.close(fig)
    print(f"Mode-shape change between the last two snapshots: {changes[-1]:.2e}")


def plot_amplitude_ratio(times, fields, field_names, figdir):
    """max|A_par| / max|phi| over time: constant once a single mode dominates."""
    if len(field_names) < 2:
        return
    ratio = np.abs(fields[:, 1]).max(axis=(1, 2)) / np.abs(fields[:, 0]).max(axis=(1, 2))
    fig, axis = plt.subplots(figsize=(6, 4))
    axis.plot(times, ratio, ".-")
    axis.set_xlabel(r"$t\;[L_{\rm ref}/c_{\rm ref}]$")
    axis.set_ylabel(r"$\max|A_\parallel| / \max|\phi|$")
    axis.grid(True)
    fig.tight_layout()
    fig.savefig(figdir / "3d_apar_phi_ratio.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Numerical resolution
# ---------------------------------------------------------------------------

def power_by_mode_number(field, axis):
    """|FFT|^2 along one axis, summed over the other and folded onto |mode number|."""
    n_points = field.shape[axis]
    power = np.sum(np.abs(np.fft.fft(field, axis=axis))**2, axis=1 - axis)
    mode_numbers = np.rint(np.abs(np.fft.fftfreq(n_points) * n_points)).astype(int)
    return np.bincount(mode_numbers, weights=power)


def plot_resolution_spectra(fields, figdir):
    """Power of phi versus radial and parallel mode index: it should fall off before the grid end."""
    phi = fields[-1, 0]   # (nx, nz), last time
    # x is non-periodic in a global run and z carries the twist-and-shift phase,
    # so these spectra are a rough indicator of resolution, not exact eigen-spectra.
    radial_power = power_by_mode_number(phi, axis=0)
    parallel_power = power_by_mode_number(phi, axis=1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for axis, power, label in ((axes[0], radial_power, "radial"),
                               (axes[1], parallel_power, "parallel")):
        axis.semilogy(power / power.max(), ".-")
        axis.set_xlabel(f"{label} mode index")
        axis.set_ylabel("normalised power")
        axis.grid(True)
        top_quarter_share = power[3 * len(power) // 4:].sum() / power.sum()
        axis.set_title(f"{label}: {100 * top_quarter_share:.2g} % of power in top quarter")
        print(f"{label.capitalize()} power in the highest quarter of modes: {100 * top_quarter_share:.2g} %")
    fig.tight_layout()
    fig.savefig(figdir / "4_resolution_spectra.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Mode summary in normalised and physical units
# ---------------------------------------------------------------------------

def converged_eigenvalue(run, ky_value, field_times):
    """(gamma, omega) in c_ref/L_ref: GENE's own omega file if written, else a fit of the last quarter."""
    for ext in reversed(run.extensions):
        monitor = read_omega(run.path, ext)
        if monitor is None:
            continue
        row = int(np.argmin(np.abs(monitor["ky"] - ky_value)))
        return monitor["gamma"][row], monitor["omega"][row], f"omega{ext} (GENE convergence monitor)"

    last_quarter = (field_times[3 * len(field_times) // 4], field_times[-1])
    fit = run.growthrate.dataset(t=last_quarter).sel(ky=ky_value, method="nearest")
    return float(fit["gamma"]), float(fit["omega"]), f"field fit over t = {last_quarter[0]:.1f}-{last_quarter[1]:.1f}"


def write_mode_summary(run, ky_index, field_times, figdir):
    """Print and save n, ky, gamma, omega with the reference values that convert them to SI."""
    params = run.params.get(0)
    units = params["units"]
    ky_value = float(np.asarray(run.coords[0]["ky"])[ky_index])
    toroidal_n = params["box"].get("n0_global")
    gamma, omega, source = converged_eigenvalue(run, ky_value, field_times)

    # c_ref/L_ref is the frequency unit of every normalised rate GENE reports
    rate_unit = units["cref"] / units["Lref"]                  # [1/s]
    gamma_si = gamma * rate_unit                                # [1/s]
    omega_si = omega * rate_unit                                # [rad/s]
    frequency_khz = omega_si / (2 * np.pi) / 1e3                # [kHz]

    lines = [
        "Mode summary",
        "------------",
        f"  toroidal mode number n  : {toroidal_n if toroidal_n is not None else 'n/a (not in &box)'}",
        f"  ky rho_ref              : {ky_value:.5g}",
        f"  source of gamma, omega  : {source}",
        "",
        "  normalised (c_ref/L_ref)",
        f"    gamma                 : {gamma:.5g}",
        f"    omega                 : {omega:.5g}",
        "",
        "  physical",
        f"    gamma                 : {gamma_si:.5g} 1/s  = {gamma_si / 1e3:.5g} 1/ms",
        f"    omega                 : {omega_si:.5g} rad/s",
        f"    f = omega / 2 pi      : {frequency_khz:.5g} kHz",
        f"    growth time 1/gamma   : {1e6 / gamma_si:.5g} us" if gamma_si > 0 else "    growth time           : mode is damped",
        "",
        "  reference values",
        f"    T_ref                 : {units['Tref']:.5g} keV",
        f"    n_ref                 : {units['nref']:.5g} 1e19 m^-3",
        f"    B_ref                 : {units['Bref']:.5g} T",
        f"    L_ref                 : {units['Lref']:.5g} m",
        f"    m_ref                 : {units['mref']:.5g} m_p",
        f"    c_ref = sqrt(T/m)     : {units['cref']:.5g} m/s",
        f"    c_ref / L_ref         : {rate_unit:.5g} 1/s",
        f"    Omega_ref = eB/m      : {units['Oref']:.5g} rad/s",
        f"    rho_ref = c/Omega     : {units['rhoref']:.5g} m",
        f"    rho_ref / L_ref       : {units['rho_starref']:.5g}",
        f"    rhostar = rho_ref / a : {params['geometry'].get('rhostar', float('nan')):.5g}",
        "",
        "  omega keeps GENE's sign convention (Im d ln phi / dt).",
    ]
    if units.get("omegatorref", 0.0) == 0.0:
        lines.append("  No toroidal rotation in the run: the frequency is in the plasma frame, without Doppler shift.")

    summary = "\n".join(lines)
    print("\n" + summary)
    (figdir / "mode_summary.txt").write_text(summary + "\n")


# ---------------------------------------------------------------------------

def main():
    args = parse_arguments()
    figdir = Path(args.save)
    figdir.mkdir(parents=True, exist_ok=True)

    run = Run(args.rundir)
    print(f"Run: {run.path}  geometry: {run.geometry_kind}  segments: {run.extensions}")

    times = plot_nrg_traces(run, figdir)
    print_growth_rate_windows(run, times, args.windows)

    field_times, fields, late, ky_index = read_late_fields(run, args.snapshots)
    field_names = ["phi", "A_par", "B_par"][:fields.shape[1]]
    coords = run.coords[0]
    x_over_a = np.asarray(coords["x_o_a"])
    z_axis = np.asarray(coords["z"])
    print(f"\nMode analysis on ky index {ky_index}, fields: {', '.join(field_names)}")

    plot_background_profiles(run, fields, figdir)
    plot_envelope_maps(field_times, fields, late, x_over_a, z_axis, field_names, figdir)
    plot_envelope_profiles(run, field_times, fields, late, x_over_a, z_axis, figdir)
    plot_shape_change(field_times, fields, figdir)
    plot_amplitude_ratio(field_times, fields, field_names, figdir)
    plot_resolution_spectra(fields, figdir)
    write_mode_summary(run, ky_index, field_times, figdir)

    print(f"\nFigures written to {figdir.resolve()}")


if __name__ == "__main__":
    main()
