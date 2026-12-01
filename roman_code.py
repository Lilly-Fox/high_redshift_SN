import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.integrate import trapezoid
from astropy import units as u
from astroquery.svo_fps import SvoFps

ROMAN_FILTERS = [
    "Roman/WFI.F062",
    "Roman/WFI.F087",
    "Roman/WFI.F106",
    "Roman/WFI.F129",
    "Roman/WFI.F158",
    "Roman/WFI.F184",
    "Roman/WFI.F213"]

GALAXY_DIR = Path(r"C:\Users\lmf53\OneDrive - University of Canterbury\CAS\templates")
LBG_DIR = Path(r"C:\Users\lmf53\OneDrive - University of Canterbury\CAS\LBG_templates\LBG_templates")
OUTPUT_DIR = Path(r"C:\Users\lmf53\OneDrive - University of Canterbury\CAS\trial_Roman_plots")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


NORM_MIN = 1300.0
NORM_MAX = 1500.0

LYMAN_LIMIT = 912.0
LYMAN_ALPHA = 1215.67

LBG_REFERENCE_REDSHIFT = 2.96

C = 2.99792458E18  # Speed of light in Angstrom/s (https://www.convertunits.com/from/speed+of+light+%5bvacuum%5d/to/angstrom/second)

FILTER_NAMES = ["u", "g", "r", "i", "z"]
MIN_FILTER_COVERAGE = 0.99
EXTEND_TO = 10000.0
WAVELENGTH_STEP = 1.0
NOISE_WINDOW = 100.0
RANDOM_SEED = 42
EXCLUDE_ELLIPTICAL_ABOVE_Z2 = False
COLOUR_MIN = -1.0
COLOUR_MAX = 4.0
EVOLUTION_COLOUR_LIMIT = 15.0
EVOLUTION_COLOURS = ["u-g", "g-r", "g-i", "u-r","r-i", "r-z", "i-z"]
Z_MARKER_INTERVAL = 0.5



ROMAN_FILTER_NAMES = ["f062", "f087", "f106", "f129", "f158", "f184", "f213"]
ROMAN_FILTER_LABELS = {"f062": "F062", "f087": "F087", "f106": "F106", "f129": "F129", "f158": "F158", "f184": "F184", "f213": "F213"}
ROMAN_COLOUR_NAMES = [
    f"{ROMAN_FILTER_NAMES[i]}-{ROMAN_FILTER_NAMES[j]}"
    for i in range(len(ROMAN_FILTER_NAMES))
    for j in range(i + 1, len(ROMAN_FILTER_NAMES))]

ROMAN_Z_MAX = 15.0
ROMAN_Z_STEP = 0.1
ROMAN_LBG_Z_MIN = 2.5
ROMAN_TEMPLATE_MAX = 30000.0
ROMAN_TEMPLATE_STEP = 5.0
ROMAN_EXTRAPOLATION_FIT_WIDTH = 2500.0
ROMAN_COLOUR_MIN = -1.0
ROMAN_COLOUR_MAX = 8.0
ROMAN_COLOUR_DISPLAY_MAX = 12.0


MADAU_1995_LYMAN_SERIES = (
    ("Ly-alpha", 1215.67, 0.0036),
    ("Ly-beta", 1025.72, 0.0017),
    ("Ly-gamma", 972.537, 0.0012),
    ("Ly-delta", 949.743, 0.00093))


ROMAN_REDSHIFT_BINS = [
    ("z=0-3", 0.0, 3.0),
    ("z=3-6", 3.0, 6.0),
    ("z=6-9", 6.0, 9.0),
    ("z=9-12", 9.0, 12.0),
    ("z=12-15", 12.0, 15.0),
]

ROMAN_SELECTION_PANELS = [
    ("f062-f087", "f087-f106", "F062-F087 vs F087-F106"),
    ("f087-f106", "f106-f129", "F087-F106 vs F106-F129"),
    ("f106-f129", "f129-f158", "F106-F129 vs F129-F158"),
    ("f129-f158", "f158-f184", "F129-F158 vs F158-F184"),
    ("f158-f184", "f184-f213", "F158-F184 vs F184-F213"),
]

def load_dat_file(filename):
    data = np.loadtxt(filename)
    wavelength = np.asarray(data[:, 0], dtype=float)
    values = np.asarray(data[:, 1], dtype=float)
    return wavelength, values


def load_spectra(directory):
    spectra = {}
    files = sorted(list(directory.glob("*.dat")) + list(directory.glob("*.txt")))
    for filename in files:
        wavelength, flux = load_dat_file(filename)
        spectra[filename.stem] = {"wavelength": wavelength, "flux": flux}
    return spectra


def load_roman_filters():
    filters = {}
    for filter_id, filter_name in zip(ROMAN_FILTERS, ROMAN_FILTER_NAMES):
        data = SvoFps.get_transmission_data(filter_id)
        wavelength = np.asarray(data["Wavelength"].quantity.to_value(u.AA),dtype=float)
        throughput = np.asarray(data["Transmission"], dtype=float)
        filters[filter_name] = {"wavelength": wavelength, "throughput": throughput}
    return filters


def normalise_spectrum(wavelength, flux, spectrum_name="spectrum"):
    """Normalise by mean f_lambda between 1300 and 1500 Angstrom."""
    mask = ((wavelength >= NORM_MIN) & (wavelength <= NORM_MAX) & np.isfinite(flux))
    norm_wave = wavelength[mask]
    norm_flux = flux[mask]
    width = norm_wave[-1] - norm_wave[0]
    mean_flux = trapezoid(norm_flux, norm_wave) / width
    return flux / mean_flux


def normalise_all_spectra(spectra, family_name):
    for name, spectrum in spectra.items():
        spectrum["flux"] = normalise_spectrum(spectrum["wavelength"], spectrum["flux"], spectrum_name=name)
        wave = spectrum["wavelength"]
        flux = spectrum["flux"]
        finite = np.isfinite(flux)
    return spectra


def apply_lyman_limit(wavelength, flux):
    flux = flux.copy()
    flux[wavelength < LYMAN_LIMIT] = 0.0
    return flux



def madau1995_effective_optical_depth(wavelength, redshift):
    """Return a reconstructed Madau-like mean IGM effective optical depth.

    This implements the common analytic Madau (1995)-style approximation using
    Ly-alpha through Ly-delta line blanketing plus optional Lyman-continuum
    opacity. It is a documented reconstruction, not recovered legacy source
    code.
    """
    wavelength = np.asarray(wavelength, dtype=float)

    if wavelength.ndim != 1:
        raise ValueError("Wavelength grid must be one-dimensional")
    if not np.all(np.isfinite(wavelength)) or np.any(wavelength <= 0.0):
        raise ValueError("Wavelength grid must contain positive finite values")
    if not np.isfinite(redshift) or redshift < 0.0:
        raise ValueError("Redshift must be finite and non-negative")

    source_scale = 1.0 + redshift
    observed_wavelength = wavelength * source_scale
    tau = np.zeros_like(wavelength, dtype=float)

    for _name, line_wavelength, coefficient in MADAU_1995_LYMAN_SERIES:
        affected = (
            (observed_wavelength > line_wavelength)
            & (observed_wavelength < line_wavelength * source_scale)
        )
        tau[affected] += (
            coefficient
            * (observed_wavelength[affected] / line_wavelength) ** 3.46
        )

    return tau


def madau1995_igm_transmission(wavelength, redshift):
    """Return exp(-tau_eff) for the reconstructed Madau-like IGM model."""
    tau = madau1995_effective_optical_depth(wavelength, redshift)
    return np.exp(-tau)


def madau1995_redshift_transport_ratio(
    wavelength,
    redshift,
    reference_redshift=LBG_REFERENCE_REDSHIFT,
):
    """Return ``T(lambda, z) / T(lambda, z_ref)`` for an embedded IGM decrement.

    ``forest_only`` changes 912 through 1215.67 Angstrom using line blanketing
    only. ``full_available_wavelength`` changes every available wavelength
    below 1215.67 Angstrom and includes the reconstructed Lyman continuum.
    Values above one are intentional de-attenuation when ``z < z_ref``.
    """
    wavelength = np.asarray(wavelength, dtype=float)

    if wavelength.ndim != 1:
        raise ValueError("Wavelength grid must be one-dimensional")
    if not np.all(np.isfinite(wavelength)):
        raise ValueError("Wavelength grid must contain only finite values")
    if not np.isfinite(redshift) or redshift < 0.0:
        raise ValueError("Redshift must be finite and non-negative")
    if not np.isfinite(reference_redshift) or reference_redshift < 0.0:
        raise ValueError("Reference redshift must be finite and non-negative")

    ratio = np.ones_like(wavelength, dtype=float)
    forest = (
        (wavelength >= LYMAN_LIMIT)
        & (wavelength < LYMAN_ALPHA)
    )

    if np.any(forest):
        target_transmission = madau1995_igm_transmission(
            wavelength[forest], redshift
        )
        reference_transmission = madau1995_igm_transmission(
            wavelength[forest], reference_redshift
        )
        ratio[forest] = target_transmission / reference_transmission

    if not np.all(np.isfinite(ratio)) or np.any(ratio <= 0.0):
        raise ValueError("IGM transport ratio must be positive and finite")

    return ratio


def apply_madau1995_forest(wavelength, flux, redshift):
    """Apply Madau forest transmission to normal galaxy templates."""
    flux = flux.copy()
    forest = ((wavelength >= LYMAN_LIMIT) & (wavelength < LYMAN_ALPHA))
    if np.any(forest):
        flux[forest] *= madau1995_igm_transmission(wavelength[forest], redshift)
    return flux


def correct_lbg_forest(wavelength, flux, redshift):
    """Differentially transport the embedded LBG forest from z_ref=2.96."""
    flux = flux.copy()
    ratio = madau1995_redshift_transport_ratio(wavelength, redshift, reference_redshift=LBG_REFERENCE_REDSHIFT)
    flux *= ratio
    return flux


def prepare_spectrum(wavelength, flux, redshift, is_lbg=False):
    """Apply the Lyman limit and the appropriate Madau forest correction."""
    flux = apply_lyman_limit(wavelength, flux)

    if is_lbg:
        flux = correct_lbg_forest(wavelength, flux, redshift)
    else:
        flux = apply_madau1995_forest(wavelength, flux, redshift)

    observed_wavelength = wavelength * (1.0 + redshift)
    observed_flux = flux / (1.0 + redshift)
    return observed_wavelength, observed_flux


def extend_spectrum_roman(wavelength, flux, extend_to=ROMAN_TEMPLATE_MAX,
                          wavelength_step=ROMAN_TEMPLATE_STEP,
                          fit_width=ROMAN_EXTRAPOLATION_FIT_WIDTH):
    """Extend a spectrum redward with a fitted power-law continuum.

    The original template samples are retained unchanged. A log-log power law
    is fitted to the positive finite samples in the red end of the template.
    This is an extrapolation for broad-band colour modelling, not a substitute
    for a physically modelled stellar-population spectrum.
    """
    wavelength = np.asarray(wavelength, dtype=float)
    flux = np.asarray(flux, dtype=float)

    valid = np.isfinite(wavelength) & np.isfinite(flux) & (wavelength > 0)
    wavelength = wavelength[valid]
    flux = flux[valid]

    order = np.argsort(wavelength)
    wavelength = wavelength[order]
    flux = flux[order]

    if wavelength.size < 3:
        raise ValueError("A spectrum needs at least three valid samples to extend")
    if np.any(np.diff(wavelength) <= 0):
        unique_wave, unique_indices = np.unique(wavelength, return_index=True)
        wavelength = unique_wave
        flux = flux[unique_indices]

    if extend_to <= wavelength[-1]:
        return wavelength, flux

    fit_mask = (
        (wavelength >= max(wavelength[0], wavelength[-1] - fit_width))
        & (wavelength <= wavelength[-1])
        & np.isfinite(flux)
        & (flux > 0)
    )
    fit_wave = wavelength[fit_mask]
    fit_flux = flux[fit_mask]

    if fit_wave.size >= 3:
        slope, intercept = np.polyfit(np.log(fit_wave), np.log(fit_flux), 1)
        # Avoid unstable extreme slopes from short/noisy template tails.
        slope = float(np.clip(slope, -5.0, 3.0))
        new_wave = np.arange(
            wavelength[-1] + wavelength_step,
            extend_to + wavelength_step / 2,
            wavelength_step
        )
        new_flux = np.exp(intercept + slope * np.log(new_wave))
    else:
        # Fallback for templates whose red tail contains too few positive
        # samples: continue the final finite positive level as a constant.
        positive = flux[np.isfinite(flux) & (flux > 0)]
        baseline = float(np.median(positive[-min(10, positive.size):])) if positive.size else 0.0
        new_wave = np.arange(
            wavelength[-1] + wavelength_step,
            extend_to + wavelength_step / 2,
            wavelength_step
        )
        new_flux = np.full(new_wave.size, baseline, dtype=float)

    return np.concatenate((wavelength, new_wave)), np.concatenate((flux, new_flux))


def extend_roman_templates(galaxy_spectra, lbg_spectra):
    """Extend galaxy and LBG templates across the Roman WFI wavelength range."""
    for spectra in (galaxy_spectra, lbg_spectra):
        normalise_all_spectra(spectra)
        for name, spectrum in spectra.items():
            wave, flux = extend_spectrum_roman(
                spectrum["wavelength"], spectrum["flux"]
            )
            spectrum["wavelength"] = wave
            spectrum["flux"] = flux

    # Preserve the original LBG blueward-zero extension as well.
    for name, spectrum in lbg_spectra.items():
        wave, flux = extend_lbg_blueward(
            spectrum["wavelength"], spectrum["flux"]
        )
        spectrum["wavelength"] = wave
        spectrum["flux"] = flux

    return galaxy_spectra, lbg_spectra



def calculate_filter_flux(spectrum_wavelength,spectrum_flux,filter_wavelength,filter_throughput):
    """Calculate the mean f_nu (flux density per frequency) through a filter """
    total_response = trapezoid(filter_throughput / filter_wavelength,filter_wavelength)
    covered = ((filter_wavelength >= spectrum_wavelength[0]) & (filter_wavelength <= spectrum_wavelength[-1]))
    covered_wavelength = filter_wavelength[covered]
    throughput = filter_throughput[covered]
    flux = np.interp(covered_wavelength,spectrum_wavelength,spectrum_flux)
    covered_response = trapezoid(throughput / covered_wavelength,covered_wavelength)
    coverage_fraction = covered_response / total_response
    if coverage_fraction < MIN_FILTER_COVERAGE:
        return np.nan

    numerator = trapezoid(flux * throughput * covered_wavelength, covered_wavelength)
    mean_fnu = numerator / (C * covered_response)
    if not np.isfinite(mean_fnu):
        return np.nan
    if mean_fnu == 0:
        return 0.0
    if mean_fnu < 0:
        return np.nan

    return mean_fnu


def calculate_ab_magnitude(mean_fnu):
    if mean_fnu == 0:
        return np.inf
    if not np.isfinite(mean_fnu) or mean_fnu < 0:
        return np.nan
    return -2.5 * np.log10(mean_fnu)


def extend_lbg_blueward(wavelength, flux, blue_limit=0.0):
    step = np.median(np.diff(wavelength))
    new_wavelength = np.arange(blue_limit,wavelength[0],step)
    new_flux = np.zeros_like(new_wavelength)
    wavelength_extended = np.concatenate((new_wavelength, wavelength))
    flux_extended = np.concatenate((new_flux, flux))
    return wavelength_extended, flux_extended


def calculate_roman_magnitudes(wavelength, flux, filters):
    """Calculate AB magnitudes through the seven Roman broad-band filters."""
    magnitudes = {}
    for name in ROMAN_FILTER_NAMES:
        filt = filters[name]
        mean_fnu = calculate_filter_flux(
            wavelength, flux, filt["wavelength"], filt["throughput"]
        )
        magnitudes[name] = calculate_ab_magnitude(mean_fnu)
    return magnitudes


def calculate_roman_colours(magnitudes):
    """Calculate every unique colour formed from the seven Roman filters."""
    colours = {}
    for i, first_filter in enumerate(ROMAN_FILTER_NAMES):
        for second_filter in ROMAN_FILTER_NAMES[i + 1:]:
            colour_name = f"{first_filter}-{second_filter}"
            colours[colour_name] = (
                magnitudes[first_filter] - magnitudes[second_filter]
            )
    return colours


def calculate_roman_evolution_tracks(spectra, filters, redshifts, is_lbg=False):
    """Calculate all Roman filter colours for every template and redshift."""
    tracks = {}

    for name, spectrum in spectra.items():
        wavelength = spectrum["wavelength"]
        flux = spectrum["flux"]
        track = {"redshift": []}
        for colour_name in ROMAN_COLOUR_NAMES:
            track[colour_name] = []

        for redshift in redshifts:
            obs_wave, obs_flux = prepare_spectrum(
                wavelength, flux, redshift, is_lbg=is_lbg
            )
            magnitudes = calculate_roman_magnitudes(obs_wave, obs_flux, filters)
            colours = calculate_roman_colours(magnitudes)

            track["redshift"].append(redshift)
            for colour_name, colour_value in colours.items():
                track[colour_name].append(colour_value)

        for key in track:
            track[key] = np.asarray(track[key], dtype=float)
        tracks[name] = track

    return tracks



# def calculate_evolution_tracks(spectra, filters, redshifts, is_lbg=False):
#     """Calculate colours for every spectrum at each redshift."""
#     colour_names = ["u-g", "u-r", "u-i", "u-z", "g-r", "g-i", "g-z", "r-i", "r-z", "i-z"]    
#     tracks = {}

#     for name, spectrum in spectra.items():
#         wavelength = spectrum["wavelength"]
#         flux = spectrum["flux"]
#         track = {"redshift": []}
#         for colour_name in colour_names:
#             track[colour_name] = []

#         for redshift in redshifts:
#             obs_wave, obs_flux = prepare_spectrum(wavelength, flux, redshift, is_lbg=is_lbg)
#             magnitudes = calculate_magnitudes(obs_wave, obs_flux, filters)
#             colours = calculate_colours(magnitudes)
#             track["redshift"].append(redshift)

#             for colour_name, colour_value in colours.items():
#                 track[colour_name].append(colour_value)

#         for key in track:
#             track[key] = np.asarray(track[key], dtype=float)
#         tracks[name] = track
#     return tracks


def make_template_colours(galaxy_tracks, lbg_tracks):
    galaxy_palette = ["darkred", "red", "blue", "green", "darkgreen", "darkblue", "darkorange", "purple", "brown", "teal"]
    lbg_palette = ["magenta", "cyan", "gold", "deepskyblue", "black"]
    galaxy_colours = {name: galaxy_palette[i % len(galaxy_palette)] for i, name in enumerate(galaxy_tracks)}
    lbg_colours = {name: lbg_palette[i % len(lbg_palette)] for i, name in enumerate(lbg_tracks)}
    return galaxy_colours, lbg_colours


def plot_values_for_display(values):
    values = np.asarray(values, dtype=float).copy()
    values[np.isposinf(values)] = COLOUR_MAX
    values[np.isneginf(values)] = COLOUR_MIN
    return values


def marker_indices_for_redshift(redshifts):
    return np.where(
        np.isclose(redshifts / Z_MARKER_INTERVAL, np.round(redshifts / Z_MARKER_INTERVAL), atol=1e-8))[0]


def plot_tracks(ax, tracks, x_colour, y_colour, colour_map, linestyle="-"):
    for name, track in tracks.items():
        redshift = track["redshift"]
        x = plot_values_for_display(track[x_colour])
        y = plot_values_for_display(track[y_colour])
        marker_indices = marker_indices_for_redshift(redshift)
        ax.plot(x, y,color=colour_map[name],label=name.replace("_", " "),linestyle=linestyle,marker="o",
        markevery=marker_indices,markersize=3)

def _subset_roman_tracks(tracks, z_min, z_max, lbg=False):
    subset = {}
    for name, track in tracks.items():
        redshift = track["redshift"]
        if lbg:
            mask = (
                (redshift >= max(z_min, ROMAN_LBG_Z_MIN))
                & (redshift <= z_max)
            )
        else:
            mask = (redshift >= z_min) & (redshift <= z_max)

        subset[name] = {
            key: values[mask] for key, values in track.items()
        }
    return subset


def plot_roman_redshift_bin(bin_name, z_min, z_max,
                            galaxy_tracks, lbg_tracks):
    """Plot a compact set of adjacent-filter colour diagrams for one z bin."""
    galaxy_colours, lbg_colours = make_template_colours(
        galaxy_tracks, lbg_tracks
    )
    galaxy_subset = _subset_roman_tracks(
        galaxy_tracks, z_min, z_max, lbg=False
    )
    lbg_subset = _subset_roman_tracks(
        lbg_tracks, z_min, z_max, lbg=True
    )

    ncols = 2
    nrows = int(np.ceil(len(ROMAN_SELECTION_PANELS) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(13, 5.4 * nrows), squeeze=False
    )
    axes = axes.flatten()

    for panel_index, (ax, panel) in enumerate(
        zip(axes, ROMAN_SELECTION_PANELS)
    ):
        x_colour, y_colour, panel_title = panel

        plot_tracks(
            ax, galaxy_subset, x_colour, y_colour,
            galaxy_colours, linestyle="-"
        )
        plot_tracks(
            ax, lbg_subset, x_colour, y_colour,
            lbg_colours, linestyle="--"
        )

        ax.set_xlabel(x_colour.upper())
        ax.set_ylabel(y_colour.upper())
        ax.set_xlim(ROMAN_COLOUR_MIN, ROMAN_COLOUR_MAX)
        ax.set_ylim(ROMAN_COLOUR_MIN, ROMAN_COLOUR_MAX)
        ax.set_title(panel_title)
        ax.grid(alpha=0.2)
        ax.set_aspect("equal", adjustable="box")

        # Keep individual panels uncluttered; the first panel carries the
        # template legend and the line style distinguishes galaxies from LBGs.
        if panel_index == 0:
            ax.legend(loc="best", fontsize="x-small", ncol=2)

    for ax in axes[len(ROMAN_SELECTION_PANELS):]:
        ax.set_visible(False)

    fig.suptitle(
        f"Roman WFI colour-colour tracks: {bin_name} "
        f"(solid = galaxy templates; dashed = LBG templates)",
        fontsize=14
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    safe_name = bin_name.replace("=", "").replace("-", "_")
    fig.savefig(
        OUTPUT_DIR / f"Roman_colour_colour_{safe_name}.png",
        dpi=200, bbox_inches="tight"
    )
    plt.show()


def plot_roman_redshift_sequence(galaxy_tracks, lbg_tracks):
    """Generate the ordered set of Roman colour-colour redshift figures."""
    for bin_name, z_min, z_max in ROMAN_REDSHIFT_BINS:
        plot_roman_redshift_bin(bin_name, z_min, z_max, galaxy_tracks, lbg_tracks)




# def plot_all_colour_combinations(galaxy_tracks, lbg_tracks):
#     colour_names = ["u-g", "u-r", "u-i", "u-z","g-r", "g-i", "g-z","r-i", "r-z","i-z"]
#     galaxy_colours, lbg_colours = make_template_colours(galaxy_tracks, lbg_tracks)
#     combinations = [
#         (colour_names[i], colour_names[j])
#         for i in range(len(colour_names))
#         for j in range(i + 1, len(colour_names))]

#     plots_per_page = 9
#     for page_start in range(0, len(combinations), plots_per_page):
#         page_combinations = combinations[page_start:page_start + plots_per_page]
#         fig, axes = plt.subplots(3, 3,figsize=(15, 14))
#         axes = axes.flatten()
#         for ax, (x_colour, y_colour) in zip(axes, page_combinations):
#             plot_tracks(ax,galaxy_tracks,x_colour,y_colour,galaxy_colours)
#             plot_tracks(ax,lbg_tracks,x_colour,y_colour,lbg_colours,linestyle="--")
#             ax.set_xlabel(x_colour)
#             ax.set_ylabel(y_colour)
#             ax.set_xlim(COLOUR_MIN, COLOUR_MAX)
#             ax.set_ylim(COLOUR_MIN, COLOUR_MAX)
#             ax.set_title(f"{y_colour} vs. {x_colour}")
#             ax.set_aspect("equal", adjustable="box")
#             ax.legend(loc="best",fontsize="xx-small",ncol=2)

#         for ax in axes[len(page_combinations):]:
#             ax.set_visible(False)

#         fig.suptitle(f"All CFHTLS colour-colour combinations", fontsize=15)
#         fig.tight_layout()
#         output_file = OUTPUT_DIR / (f"all_colour_combinations_page_{page_start // plots_per_page + 1}.png")
#         fig.savefig(output_file,dpi=200,bbox_inches="tight")
#         plt.show()


# def prepare_evolution_plot_values(values, limit=EVOLUTION_COLOUR_LIMIT):
#     values = np.asarray(values, dtype=float).copy()
#     values[np.isposinf(values)] = limit
#     values[np.isneginf(values)] = -limit
#     return values



# def plot_colour_evolution(galaxy_tracks,lbg_tracks, colour_names=None, z_max=5.5,filename="colour_evolution.png)"):
#     colour_names = EVOLUTION_COLOURS
#     n_colours = len(colour_names)
#     ncols = 2
#     nrows = int(np.ceil(n_colours / ncols))
#     fig, axes = plt.subplots(nrows, ncols, figsize=(12, 4.5 * nrows))
#     axes = axes.flatten()
#     galaxy_colours, lbg_colours = make_template_colours(galaxy_tracks,lbg_tracks)
#     for ax, colour_name in zip(axes, colour_names):
#         for name, track in galaxy_tracks.items():
#             redshift = track["redshift"]
#             mask = redshift <= z_max
#             z = redshift[mask]
#             colour = prepare_evolution_plot_values(track[colour_name][mask])
#             marker_indices = marker_indices_for_redshift(z)
#             ax.plot(z,colour,color=galaxy_colours[name],marker="o",markevery=marker_indices,label=name.replace("_", " "))

#         for name, track in lbg_tracks.items():
#             redshift = track["redshift"]
#             mask = redshift <= z_max
#             z = redshift[mask]
#             colour = prepare_evolution_plot_values(track[colour_name][mask])
#             marker_indices = marker_indices_for_redshift(z)
#             ax.plot(z, colour, color=lbg_colours[name], marker="o", markevery=marker_indices, label=name.replace("_", " "))

#         ax.set_xlabel("Redshift")
#         ax.set_ylabel(colour_name)
#         ax.set_xlim(0, z_max)
#         ax.set_ylim(-1,15)
#         ax.set_xticks(np.arange(0, z_max + 0.01, 0.5))
#         ax.legend(loc="best",fontsize="x-small", ncol=2)
#         ax.set_title(f"{colour_name} evolution")

#     for ax in axes[n_colours:]:
#         ax.set_visible(False)

#     fig.tight_layout()
#     output_file = OUTPUT_DIR / filename
#     fig.savefig(output_file,dpi=200,bbox_inches="tight")
#     plt.show()


# def plot_selection_colour_evolution(galaxy_tracks, lbg_tracks):
#     selection_colours = {
#         "z3": ["u-g", "g-r", "g-i", "u-r", "r-i", "r-z"],
#         "z4": [ "g-r", "r-i", "r-z", "g-i", "i-z"],
#         "z5": ["r-i", "i-z"]}

#     selection_max_redshifts = {"z3": 3.5, "z4": 4.5, "z5": 5.5}
#     for selection_name, colours in selection_colours.items():
#         plot_colour_evolution(galaxy_tracks,lbg_tracks, colour_names=colours, z_max=selection_max_redshifts[selection_name], filename=f"{selection_name}_colour_evolution.png")





def main_roman():
    """Run the complete Roman WFI high-redshift colour-track workflow."""
    galaxy_spectra = load_spectra(GALAXY_DIR)
    lbg_spectra = load_spectra(LBG_DIR)
    filters = load_roman_filters()

    galaxy_spectra, lbg_spectra = extend_roman_templates(
        galaxy_spectra, lbg_spectra
    )

    galaxy_redshifts = np.round(
        np.arange(0.0, ROMAN_Z_MAX + ROMAN_Z_STEP / 2, ROMAN_Z_STEP), 2
    )
    lbg_redshifts = np.round(
        np.arange(
            ROMAN_LBG_Z_MIN,
            ROMAN_Z_MAX + ROMAN_Z_STEP / 2,
            ROMAN_Z_STEP
        ), 2
    )

    # Plot the throughput curves first so the loaded filter set can be checked.
    galaxy_tracks = calculate_roman_evolution_tracks(
        galaxy_spectra, filters, galaxy_redshifts, is_lbg=False
    )
    lbg_tracks = calculate_roman_evolution_tracks(
        lbg_spectra, filters, lbg_redshifts, is_lbg=True
    )

    # Main requested output: five ordered redshift ranges, z=0 through z=15.
    plot_roman_redshift_sequence(galaxy_tracks, lbg_tracks)

    # Optional plots retained in the file but disabled as requested:
    # plot_colour_evolution(
    #     galaxy_tracks, lbg_tracks,
    #     colour_names=ROMAN_COLOUR_NAMES,
    #     z_max=ROMAN_Z_MAX,
    #     filename="Roman_all_colour_evolution.png"
    # )
    # plot_all_colour_combinations(galaxy_tracks, lbg_tracks)


main_roman()


