import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.integrate import trapezoid
from astropy import units as u
from astroquery.svo_fps import SvoFps
from itertools import combinations
from astropy.io import fits
import pandas as pd


GALAXY_DIR = Path(r"C:\Users\lmf53\OneDrive - University of Canterbury\CAS\templates")
LBG_DIR = Path(r"C:\Users\lmf53\OneDrive - University of Canterbury\CAS\LBG_templates\LBG_templates")
OUTPUT_DIR = Path(r"C:\Users\lmf53\OneDrive - University of Canterbury\CAS\Roman_UCD_plots")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LARSON_TEMPLATE_DIR = Path(r"C:\Users\lmf53\OneDrive - University of Canterbury\CAS\Larson_templates_processed")
USE_LARSON_TEMPLATES = False

LRD_TEMPLATE_DIR = Path(r"C:\Users\lmf53\OneDrive - University of Canterbury\CAS\LRD_templates\Anna_LRDs\DJA_LRDs")
LRD_REDSHIFT_CSV = Path(r"C:\Users\lmf53\OneDrive - University of Canterbury\CAS\LRD_templates\Anna_LRDs\lrd_candidates_251112.csv")
USE_LRD_TEMPLATES = False

UCD_TEMPLATE_DIR = Path(r"C:\Users\lmf53\OneDrive - University of Canterbury\CAS\UCD_standards")
USE_UCD_STANDARDS = True


NORM_MIN = 1300.0
NORM_MAX = 1500.0

LYMAN_LIMIT = 912.0
LYMAN_ALPHA = 1215.67

LBG_REFERENCE_REDSHIFT = 2.96
C = 2.99792458E18  # Speed of light in Angstrom/s (https://www.convertunits.com/from/speed+of+light+%5bvacuum%5d/to/angstrom/second)

MIN_FILTER_COVERAGE = 0.99
EXTEND_TO = 10000.0
WAVELENGTH_STEP = 1.0
Z_MARKER_INTERVAL = 0.5


ROMAN_FILTERS = [
    "Roman/WFI.F062",
    "Roman/WFI.F087",
    "Roman/WFI.F106",
    "Roman/WFI.F129",
    "Roman/WFI.F158",
    "Roman/WFI.F184",
    "Roman/WFI.F213"]



ROMAN_FILTER_NAMES = ["F062","F087","F106","F129","F158","F184","F213"]
ROMAN_COLOUR_NAMES = []
ROMAN_SELECTION_PANELS = []

for i in range(len(ROMAN_FILTER_NAMES) - 2):
    for j in range(i + 1, len(ROMAN_FILTER_NAMES) - 1):
        for k in range(j + 1, len(ROMAN_FILTER_NAMES)):
            x_colour = (f"{ROMAN_FILTER_NAMES[i]}-{ROMAN_FILTER_NAMES[j]}")
            y_colour = (f"{ROMAN_FILTER_NAMES[j]}-{ROMAN_FILTER_NAMES[k]}")
            panel_title = f"{x_colour} vs {y_colour}"
            ROMAN_SELECTION_PANELS.append((x_colour, y_colour, panel_title))


ROMAN_COLOUR_PAIRS = [f"{filter1}-{filter2}"
    for filter1, filter2 in combinations(ROMAN_FILTER_NAMES, 2)]

ROMAN_Z_MAX = 15.0
ROMAN_Z_STEP = 0.1
ROMAN_LBG_Z_MIN = 2.5
ROMAN_TEMPLATE_MAX = 30000.0
ROMAN_TEMPLATE_STEP = 5.0
ROMAN_EXTRAPOLATION_FIT_WIDTH = 2500.0
ROMAN_COLOUR_MIN = -1.0
ROMAN_COLOUR_MAX = 50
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
    ("z=12-15", 12.0, 15.0)]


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


def load_lrd_fits(filename, original_redshift):
    """FITS SPEC1D table."""
    with fits.open(filename) as hdul:
        data = hdul["SPEC1D"].data
        wavelength = np.asarray(data["wave"], dtype=float)
        flux = np.asarray(data["flux"], dtype=float)

    wavelength = wavelength * 1E4
    wavelength = wavelength / (1.0 + original_redshift)
    valid = (np.isfinite(wavelength) & np.isfinite(flux) & (wavelength > 0))
    wavelength = wavelength[valid]
    flux = flux[valid]
    sort_indices = np.argsort(wavelength)
    wavelength = wavelength[sort_indices]
    flux = flux[sort_indices]
    return wavelength, flux



def load_lrd_templates(directory, redshift_csv):
    directory = Path(directory)
    df = pd.read_csv(redshift_csv)
    df["match_file"] = (df["file"].astype(str).str.strip().str.replace("\\", "/", regex=False).str.split("/").str[-1].str.lower())
    redshift_lookup = dict(zip(df["match_file"], df["z"]))

    fits_files = sorted(directory.glob("*.fits"))
    spectra = {}
    unmatched_files = []

    for fits_file in fits_files:
        fits_name = fits_file.name.strip().lower()
        if fits_name not in redshift_lookup:
            unmatched_files.append(fits_file.name)
            continue

        original_redshift = redshift_lookup[fits_name]

        wavelength, flux = load_lrd_fits(fits_file,original_redshift)
        wavelength, flux = extend_spectrum_roman(wavelength,flux)
        template_name = f"LRD_{fits_file.stem}"
        spectra[template_name] = {"wavelength": wavelength, "flux": flux}

    return spectra


def calculate_lrd_roman_tracks(filters, redshifts):
    lrd_spectra = load_lrd_templates(LRD_TEMPLATE_DIR, LRD_REDSHIFT_CSV)
    lrd_tracks = calculate_roman_evolution_tracks(lrd_spectra,filters,redshifts,is_lbg=False)
    return lrd_tracks

def load_ucd_standards(directory):
    directory = Path(directory)
    spectra = {}
    csv_files = sorted(directory.glob("*.csv"))
    for filename in csv_files:
        data = pd.read_csv(filename)
        wavelength = np.asarray(data.iloc[:, 0], dtype=float)
        flux = np.asarray(data.iloc[:, 1], dtype=float)
        wavelength = wavelength * 1.0e4
        valid = (np.isfinite(wavelength) & np.isfinite(flux) & (wavelength > 0))
        wavelength = wavelength[valid]
        flux = flux[valid]
        template_name = f"UCD_{filename.stem}"
        spectra[template_name] = {"wavelength": wavelength, "flux": flux}
    return spectra


def calculate_ucd_roman_tracks(filters):
    ucd_spectra = load_ucd_standards(UCD_TEMPLATE_DIR)
    ucd_tracks = {}
    for name, spectrum in ucd_spectra.items():
        wavelength = spectrum["wavelength"]
        flux = spectrum["flux"]
        magnitudes = calculate_roman_magnitudes(wavelength,flux,filters)
        colours = calculate_roman_colours(magnitudes)
        track = {"redshift": np.array([0.0])}
        for colour_name, colour_value in colours.items():
            track[colour_name] = np.array([colour_value])

        ucd_tracks[name] = track

    return ucd_tracks



def normalise_spectrum(wavelength, flux, spectrum_name="spectrum"):
    """Normalise by mean f_lambda between 1300 and 1500 Angstrom."""
    mask = ((wavelength >= NORM_MIN) & (wavelength <= NORM_MAX) & np.isfinite(flux))
    norm_wave = wavelength[mask]
    norm_flux = flux[mask]
    width = norm_wave[-1] - norm_wave[0]
    mean_flux = trapezoid(norm_flux, norm_wave) / width
    return flux / mean_flux


def normalise_all_spectra(spectra):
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
        affected = ((observed_wavelength > line_wavelength) & (observed_wavelength < line_wavelength * source_scale))
        tau[affected] += (coefficient * (observed_wavelength[affected] / line_wavelength) ** 3.46)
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


def extend_spectrum_roman(wavelength, flux, extend_to=ROMAN_TEMPLATE_MAX, wavelength_step=ROMAN_TEMPLATE_STEP, fit_width=ROMAN_EXTRAPOLATION_FIT_WIDTH):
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

    fit_mask = ((wavelength >= max(wavelength[0], wavelength[-1] - fit_width))
        & (wavelength <= wavelength[-1]) & np.isfinite(flux) & (flux > 0))
    fit_wave = wavelength[fit_mask]
    fit_flux = flux[fit_mask]

    slope, intercept = np.polyfit(np.log(fit_wave), np.log(fit_flux), 1)
    slope = float(np.clip(slope, -5.0, 3.0))
    new_wave = np.arange(wavelength[-1] + wavelength_step, extend_to + wavelength_step / 2, wavelength_step)
    new_flux = np.exp(intercept + slope * np.log(new_wave))
    return np.concatenate((wavelength, new_wave)), np.concatenate((flux, new_flux))


def extend_roman_templates(galaxy_spectra, lbg_spectra):
    """Extend galaxy and LBG templates across the Roman WFI wavelength range."""
    for spectra in (galaxy_spectra, lbg_spectra):
        normalise_all_spectra(spectra)
        for name, spectrum in spectra.items():
            wave, flux = extend_spectrum_roman(spectrum["wavelength"], spectrum["flux"])
            spectrum["wavelength"] = wave
            spectrum["flux"] = flux

    for name, spectrum in lbg_spectra.items():
        wave, flux = extend_lbg_blueward(spectrum["wavelength"], spectrum["flux"])
        spectrum["wavelength"] = wave
        spectrum["flux"] = flux

    return galaxy_spectra, lbg_spectra



def load_larson_template_group(directory, group_name):
    spectra = {}
    files = sorted(directory.glob("*.dat"))
    for filename in files:
        data = np.loadtxt(filename)
        wavelength = np.asarray(data[:, 0], dtype=float)
        flux = np.asarray(data[:, 1], dtype=float)
        order = np.argsort(wavelength)
        wavelength = wavelength[order]
        flux = flux[order]
        wavelength, flux = extend_spectrum_roman(wavelength,flux)
        name = f"Larson_{group_name}_{filename.stem}"
        spectra[name] = {"wavelength": wavelength,"flux": flux}
    return spectra


def calculate_larson_roman_tracks(filters):
    larson_tracks = {}

    # z~4-7 - BPASS-only & reduced Lya templates
    z4_7_spectra = load_larson_template_group(LARSON_TEMPLATE_DIR / "z4_7", "z4_7")
    z4_7_redshifts = np.round(np.arange(4.0, 7.0 + ROMAN_Z_STEP / 2, ROMAN_Z_STEP), 2)
    z4_7_tracks = calculate_roman_evolution_tracks(z4_7_spectra,filters,z4_7_redshifts,is_lbg=False)
    larson_tracks.update(z4_7_tracks)

    # z > 8 - BPASS-only & no Lya templates
    z_gt8_spectra = load_larson_template_group(LARSON_TEMPLATE_DIR / "z_gt8","z_gt8")
    z_gt8_redshifts = np.round(np.arange(8.1,ROMAN_Z_MAX + ROMAN_Z_STEP / 2,ROMAN_Z_STEP),2)
    z_gt8_tracks = calculate_roman_evolution_tracks(z_gt8_spectra,filters,z_gt8_redshifts,is_lbg=False)
    larson_tracks.update(z_gt8_tracks)

    return larson_tracks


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
            colours[colour_name] = (magnitudes[first_filter] - magnitudes[second_filter])
    return colours


def calculate_roman_evolution_tracks(spectra, filters, redshifts, is_lbg=False):
    """Calculate all Roman filter colours for every template and redshift."""
    tracks = {}

    for name, spectrum in spectra.items():
        wavelength = spectrum["wavelength"]
        flux = spectrum["flux"]
        track = {"redshift": []}
        for redshift in redshifts:
            if name.upper().startswith(("ESO", "E2G")) and redshift > 4.0:
                continue
            obs_wave, obs_flux = prepare_spectrum(wavelength,flux,redshift,is_lbg=is_lbg)
            magnitudes = calculate_roman_magnitudes(obs_wave, obs_flux,filters)
            colours = calculate_roman_colours(magnitudes)
            track["redshift"].append(redshift)
            for colour_name, colour_value in colours.items():
                if colour_name not in track:
                    track[colour_name] = []

                track[colour_name].append(colour_value)

        for key in track:
            track[key] = np.asarray(track[key], dtype=float)
        tracks[name] = track

    return tracks



# def make_template_colours(galaxy_tracks, lbg_tracks):
#     galaxy_palette = ["darkred", "red", "blue", "green", "darkgreen", "darkblue", "darkorange", "purple", "brown", "teal"]
#     lbg_palette = ["magenta", "cyan", "gold", "deepskyblue", "black"]
#     galaxy_colours = {name: galaxy_palette[i % len(galaxy_palette)] for i, name in enumerate(galaxy_tracks)}
#     lbg_colours = {name: lbg_palette[i % len(lbg_palette)] for i, name in enumerate(lbg_tracks)}
#     return galaxy_colours, lbg_colours


def make_template_colours(galaxy_tracks, lbg_tracks):
    """
    Generate a unique colour for every template being plotted.
    The number of colours automatically adjusts to the number
    of galaxy and LBG templates.
    """

    # Combine all template names so colours are unique across
    # both galaxy and LBG populations.
    all_names = sorted(set(galaxy_tracks) | set(lbg_tracks))

    n_templates = len(all_names)

    # Generate n_templates evenly spaced colours.
    colour_map = plt.get_cmap("hsv", n_templates)

    all_colours = {
        name: colour_map(i)
        for i, name in enumerate(all_names)
    }

    # Separate the colours back into galaxy and LBG dictionaries.
    galaxy_colours = {
        name: all_colours[name]
        for name in galaxy_tracks
    }

    lbg_colours = {
        name: all_colours[name]
        for name in lbg_tracks
    }

    return galaxy_colours, lbg_colours


def plot_values_for_display(values):
    values = np.asarray(values, dtype=float).copy()
    values[np.isposinf(values)] = ROMAN_COLOUR_MAX
    values[np.isneginf(values)] = ROMAN_COLOUR_MIN
    return values


def marker_indices_for_redshift(redshifts):
    return np.where(
        np.isclose(redshifts / Z_MARKER_INTERVAL, np.round(redshifts / Z_MARKER_INTERVAL), atol=1e-8))[0]


def plot_tracks(ax, tracks, x_colour, y_colour, colour_map, linestyle="-"):
    for name, track in tracks.items():
        redshift = track["redshift"]
        # x = plot_values_for_display(track[x_colour])
        # y = plot_values_for_display(track[y_colour])

        track_keys = {key.lower(): key for key in track.keys()}

        x_key = track_keys[x_colour.lower()]
        y_key = track_keys[y_colour.lower()]

        x = plot_values_for_display(track[x_key])
        y = plot_values_for_display(track[y_key])

        if name.startswith("Larson_"):
            linestyle = "--"
        if name.startswith("LRD_"):
            linestyle = "None"
        elif name.startswith("UCD_"):
            linestyle = ":"
        else:
            linestyle = linestyle
        marker_indices = marker_indices_for_redshift(redshift)
        ax.plot(x, y,color=colour_map[name],label=name.replace("_", " "),linestyle=linestyle,marker="o",
        markevery=marker_indices,markersize=3)


def _subset_roman_tracks(tracks, z_min, z_max, lbg=False):
    subset = {}
    for name, track in tracks.items():
        redshift = track["redshift"]
        if name.startswith("UCD_"):
            subset[name] = track.copy()
            continue
        if lbg:
            mask = ((redshift >= max(z_min, ROMAN_LBG_Z_MIN)) & (redshift <= z_max))
        else:
            mask = ((redshift >= z_min) & (redshift <= z_max))

        subset[name] = {key: values[mask] for key, values in track.items()}
    return subset



def plot_roman_redshift_bin(bin_name, z_min, z_max, galaxy_tracks, lbg_tracks):
    galaxy_colours, lbg_colours = make_template_colours(galaxy_tracks, lbg_tracks)
    galaxy_subset = _subset_roman_tracks(galaxy_tracks, z_min, z_max, lbg=False)
    lbg_subset = _subset_roman_tracks(lbg_tracks, z_min, z_max, lbg=True)

    if z_min == 0 and z_max == 3:
        colour_limit = 3
    elif z_min == 3 and z_max == 6:
        colour_limit = 5
    elif z_min == 6 and z_max == 9:
        colour_limit = 20
    elif z_min == 9 and z_max == 12:
        colour_limit = 35
    else:
        colour_limit = ROMAN_COLOUR_MAX

    panels_per_page = 12
    ncols = 3
    nrows = 4

    total_panels = len(ROMAN_SELECTION_PANELS)
    total_pages = int(np.ceil(total_panels / panels_per_page))
    for page in range(total_pages):
        start = page * panels_per_page
        end = min(start + panels_per_page, total_panels)
        page_panels = ROMAN_SELECTION_PANELS[start:end]
        fig, axes = plt.subplots(nrows,ncols,figsize=(18, 16))
        axes = axes.flatten()
        legend_handles = {}

        for ax, panel in zip(axes, page_panels):
            x_colour, y_colour, panel_title = panel
            plot_tracks(ax,galaxy_subset,x_colour,y_colour,galaxy_colours,linestyle="-")
            plot_tracks(ax,lbg_subset,x_colour,y_colour,lbg_colours,linestyle="--")
            handles, labels = ax.get_legend_handles_labels()

            for handle, label in zip(handles, labels):
                if label not in legend_handles:
                    legend_handles[label] = handle

            if ax.get_legend() is not None:
                ax.get_legend().remove()

            ax.set_xlabel(x_colour.upper())
            ax.set_ylabel(y_colour.upper())
            ax.set_xlim(0, colour_limit)
            ax.set_ylim(0, colour_limit)
            ax.set_title(panel_title)
            ax.tick_params(axis="both", labelsize=9)
            ax.grid()
            ax.set_aspect("equal", adjustable="box")

        for ax in axes[len(page_panels):]:
            ax.set_visible(False)

        fig.legend(
            handles=list(legend_handles.values()), labels=list(legend_handles.keys()),
            loc="center left", bbox_to_anchor=(0.80, 0.5), fontsize=8,
            ncol=1,frameon=True, framealpha=1, edgecolor="0.8", handlelength=2, labelspacing=0.5)

        fig.suptitle(f"Roman WFI colour-colour tracks: {bin_name} (Page {page + 1}/{total_pages})")
        fig.subplots_adjust(
            left=0.07,
            right=0.77,
            bottom=0.06,
            top=0.93,
            wspace=0.38,
            hspace=0.48)

        save_name = bin_name.replace("=", "").replace("-", "_")
        fig.savefig(OUTPUT_DIR / f"Roman_colour_colour_{save_name}_page_{page + 1}.png")
        plt.close(fig)



def plot_roman_redshift_sequence(galaxy_tracks, lbg_tracks):
    for bin_name, z_min, z_max in ROMAN_REDSHIFT_BINS:
        plot_roman_redshift_bin(bin_name, z_min, z_max, galaxy_tracks, lbg_tracks)



def main():
    galaxy_spectra = load_spectra(GALAXY_DIR)
    lbg_spectra = load_spectra(LBG_DIR)
    filters = load_roman_filters()
    galaxy_spectra, lbg_spectra = extend_roman_templates(galaxy_spectra, lbg_spectra)
    galaxy_redshifts = np.round(np.arange(0.0, ROMAN_Z_MAX + ROMAN_Z_STEP / 2, ROMAN_Z_STEP), 2)
    lbg_redshifts = np.round(np.arange(ROMAN_LBG_Z_MIN,ROMAN_Z_MAX + ROMAN_Z_STEP / 2, ROMAN_Z_STEP), 2)
    galaxy_tracks = calculate_roman_evolution_tracks(galaxy_spectra, filters, galaxy_redshifts, is_lbg=False)
    lbg_tracks = calculate_roman_evolution_tracks(lbg_spectra, filters, lbg_redshifts, is_lbg=True)
    if USE_LARSON_TEMPLATES:
        larson_tracks = calculate_larson_roman_tracks(filters)
        galaxy_tracks.update(larson_tracks)
    if USE_LRD_TEMPLATES:
        lrd_tracks = calculate_lrd_roman_tracks(filters,galaxy_redshifts)
        galaxy_tracks.update(lrd_tracks)
    if USE_UCD_STANDARDS:
        ucd_tracks = calculate_ucd_roman_tracks(filters)
        galaxy_tracks.update(ucd_tracks)
    
    plot_roman_redshift_sequence(galaxy_tracks, lbg_tracks)



main()