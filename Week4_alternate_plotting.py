import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.integrate import trapezoid
from astropy import units as u
from astroquery.svo_fps import SvoFps
from itertools import combinations
from astropy.io import fits
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D



GALAXY_DIR = Path(r"C:\Users\lmf53\OneDrive - University of Canterbury\CAS\templates")
LBG_DIR = Path(r"C:\Users\lmf53\OneDrive - University of Canterbury\CAS\LBG_templates\LBG_templates")

LARSON_TEMPLATE_DIR = Path(r"C:\Users\lmf53\OneDrive - University of Canterbury\CAS\Larson_templates_processed")
USE_LARSON_TEMPLATES = True

LRD_TEMPLATE_DIR = Path(r"C:\Users\lmf53\OneDrive - University of Canterbury\CAS\LRD_templates\Anna_LRDs\DJA_LRDs")
LRD_REDSHIFT_CSV = Path(r"C:\Users\lmf53\OneDrive - University of Canterbury\CAS\LRD_templates\Anna_LRDs\lrd_candidates_251112.csv")
USE_LRD_TEMPLATES = True

UCD_TEMPLATE_DIR = Path(r"C:\Users\lmf53\OneDrive - University of Canterbury\CAS\UCD_standards")
USE_UCD_STANDARDS = True

OUTPUT_DIR = Path(r"C:\Users\lmf53\OneDrive - University of Canterbury\CAS\week4_unique_plotting")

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


REDSHIFT_COLOUR_BINS = [0.0, 3.0, 6.0, 9.0, 12.0, 15.0]
REDSHIFT_COLOUR_LABELS = ["0-3", "3-6", "6-9", "9-12", "12-15"]
REDSHIFT_CMAP = "turbo"

# The zoomed plots use the end 25% of the finite colour values.
ZOOM_PERCENTILES = (0, 25.0)
PLOTS_PER_PAGE = 12
PLOT_NCOLS = 3
PLOT_NROWS = 4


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

        wavelength, flux = load_lrd_fits(fits_file, original_redshift)
        real_wavelength_min = float(np.nanmin(wavelength))
        real_wavelength_max = float(np.nanmax(wavelength))
        wavelength, flux = extend_spectrum_roman(wavelength, flux)
        template_name = f"LRD_{fits_file.stem}"
        spectra[template_name] = {
            "wavelength": wavelength,
            "flux": flux,
            "real_wavelength_min": real_wavelength_min,
            "real_wavelength_max": real_wavelength_max,
        }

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
        spectra[template_name] = {
            "wavelength": wavelength,
            "flux": flux,
            "real_wavelength_min": float(np.nanmin(wavelength)),
            "real_wavelength_max": float(np.nanmax(wavelength)),
        }
    return spectra


def calculate_ucd_roman_tracks(filters):
    ucd_spectra = load_ucd_standards(UCD_TEMPLATE_DIR)
    ucd_tracks = {}
    for name, spectrum in ucd_spectra.items():
        wavelength = spectrum["wavelength"]
        flux = spectrum["flux"]
        magnitudes = calculate_roman_magnitudes(wavelength,flux,filters)
        colours = calculate_roman_colours(magnitudes)
        track = {
            "redshift": np.array([0.0]),
            "real_data": np.array([[True] * len(ROMAN_FILTER_NAMES)], dtype=bool)}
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
            spectrum["real_wavelength_min"] = float(np.nanmin(spectrum["wavelength"]))
            spectrum["real_wavelength_max"] = float(np.nanmax(spectrum["wavelength"]))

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
        real_wavelength_min = float(np.nanmin(wavelength))
        real_wavelength_max = float(np.nanmax(wavelength))
        wavelength, flux = extend_spectrum_roman(wavelength, flux)
        name = f"Larson_{group_name}_{filename.stem}"
        spectra[name] = {
            "wavelength": wavelength,
            "flux": flux,
            "real_wavelength_min": real_wavelength_min,
            "real_wavelength_max": real_wavelength_max}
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


def filter_is_covered(filter_data, wavelength_min, wavelength_max):
    """Return True when the original spectrum covers enough filter response."""
    filter_wavelength = filter_data["wavelength"]
    throughput = filter_data["throughput"]
    total_response = trapezoid(throughput / filter_wavelength, filter_wavelength)
    covered = ((filter_wavelength >= wavelength_min)& (filter_wavelength <= wavelength_max))
    if np.count_nonzero(covered) < 2 or total_response <= 0:
        return False

    covered_response = trapezoid(
        throughput[covered] / filter_wavelength[covered],
        filter_wavelength[covered])
    return (covered_response / total_response) >= MIN_FILTER_COVERAGE


def calculate_roman_evolution_tracks(spectra, filters, redshifts, is_lbg=False):
    """Calculate Roman colours and record original-versus-extended coverage."""
    tracks = {}

    for name, spectrum in spectra.items():
        wavelength = spectrum["wavelength"]
        flux = spectrum["flux"]

        real_min = spectrum.get("real_wavelength_min", float(np.nanmin(wavelength)))
        real_max = spectrum.get("real_wavelength_max", float(np.nanmax(wavelength)))

        track = {"redshift": [], "real_data": []}

        for redshift in redshifts:
            if name.upper().startswith(("ESO", "E2G")) and redshift > 4.0:
                continue

            obs_wave, obs_flux = prepare_spectrum(wavelength, flux, redshift, is_lbg=is_lbg)
            magnitudes = calculate_roman_magnitudes(obs_wave, obs_flux, filters)
            colours = calculate_roman_colours(magnitudes)

            observed_real_min = real_min * (1.0 + redshift)
            observed_real_max = real_max * (1.0 + redshift)

            # A colour-colour point is considered real only if all three filters
            # used by that panel are adequately covered by the original spectrum.
            track["real_data"].append(
                np.asarray([
                    filter_is_covered(filters[filter_name], observed_real_min, observed_real_max)
                    for filter_name in ROMAN_FILTER_NAMES], dtype=bool))
            track["redshift"].append(redshift)

            for colour_name, colour_value in colours.items():
                if colour_name not in track:
                    track[colour_name] = []
                track[colour_name].append(colour_value)

        for key in track:
            track[key] = np.asarray(track[key])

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
    colour_map = plt.get_cmap("hsv", n_templates)
    all_colours = {name: colour_map(i) for i, name in enumerate(all_names)}
    galaxy_colours = {name: all_colours[name] for name in galaxy_tracks}
    lbg_colours = {name: all_colours[name] for name in lbg_tracks}

    return galaxy_colours, lbg_colours


def plot_values_for_display(values):
    values = np.asarray(values, dtype=float).copy()
    values[np.isposinf(values)] = ROMAN_COLOUR_MAX
    values[np.isneginf(values)] = ROMAN_COLOUR_MIN
    return values


def marker_indices_for_redshift(redshifts):
    redshifts = np.asarray(redshifts, dtype=float)
    return np.where(
        np.isclose(redshifts / Z_MARKER_INTERVAL,np.round(redshifts / Z_MARKER_INTERVAL),atol=1e-8))[0]


def get_panel_filter_names(x_colour, y_colour):
    return list(dict.fromkeys(x_colour.split("-") + y_colour.split("-")))


def get_panel_real_mask(track, x_colour, y_colour):
    """Determine which redshift samples use only original spectral coverage."""
    real_data = track.get("real_data")
    if real_data is None:
        return np.ones(len(track["redshift"]), dtype=bool)

    required_filters = get_panel_filter_names(x_colour, y_colour)
    filter_indices = [ROMAN_FILTER_NAMES.index(name) for name in required_filters]
    return np.all(real_data[:, filter_indices], axis=1)


def finite_track_values(tracks, colour_name):
    values = []
    for track in tracks.values():
        if colour_name not in track:
            continue
        array = plot_values_for_display(track[colour_name])
        finite = array[np.isfinite(array)]
        if finite.size:
            values.append(finite)
    return np.concatenate(values) if values else np.asarray([], dtype=float)


def padded_limits(values, percentiles=None):
    values = np.asarray(values, dtype=float).ravel()
    values = values[np.isfinite(values)]
    if values.size == 0:
        return (-1.0, 1.0)
    if percentiles is not None:
        low, high = np.percentile(values, percentiles)
    else:
        low = np.min(values)
        high = np.max(values)
    if low == high:
        padding = max(abs(low) * 0.05, 0.1)
    else:
        padding = (high - low) * 0.08

    return (float(low - padding),float(high + padding))


def calculate_panel_limits(tracks, x_colour, y_colour, zoom=False):
    x_values = finite_track_values(tracks, x_colour)
    y_values = finite_track_values(tracks, y_colour)

    percentiles = ZOOM_PERCENTILES if zoom else None
    return (padded_limits(x_values, percentiles), padded_limits(y_values, percentiles))


def add_redshift_track(ax, track, name, x_colour, y_colour, cmap, norm):
    redshift = np.asarray(track["redshift"], dtype=float)
    x = plot_values_for_display(track[x_colour])
    y = plot_values_for_display(track[y_colour])

    valid = np.isfinite(redshift) & np.isfinite(x) & np.isfinite(y)
    if not np.any(valid):
        return

    real_mask = get_panel_real_mask(track, x_colour, y_colour)
    points = np.column_stack((x, y))
    segments = []
    segment_colours = []
    segment_styles = []

    for i in range(len(redshift) - 1):
        if not (valid[i] and valid[i + 1]):
            continue

        segments.append(points[i:i + 2])
        midpoint_z = 0.5 * (redshift[i] + redshift[i + 1])
        segment_colours.append(cmap(norm(midpoint_z)))
        segment_styles.append(
            "solid" if (real_mask[i] and real_mask[i + 1]) else "dashed"
        )

    if segments:
        collection = LineCollection(
            segments,
            colors=segment_colours,
            linestyles=segment_styles,
            linewidths=1.35,
            alpha=0.9,
            zorder=2,
        )
        ax.add_collection(collection)

    marker_indices = marker_indices_for_redshift(redshift)
    marker_indices = marker_indices[valid[marker_indices]]
    if marker_indices.size:
        ax.scatter(
            x[marker_indices],
            y[marker_indices],
            c=redshift[marker_indices],
            cmap=cmap,
            norm=norm,
            s=9,
            edgecolors="none",
            zorder=3,
        )

    # A one-point UCD track has no line segment, so its point is still shown.
    if len(redshift) == 1:
        ax.scatter(
            x[valid], y[valid], c=redshift[valid], cmap=cmap, norm=norm,
            s=22, edgecolors="black", linewidths=0.35, zorder=4
        )


def plot_family_colour_colour(family_name, tracks):
    if not tracks:
        return

    family_dir = OUTPUT_DIR / family_name
    full_dir = family_dir / "Full_Range"
    zoom_dir = family_dir / "Zoomed"
    full_dir.mkdir(parents=True, exist_ok=True)
    zoom_dir.mkdir(parents=True, exist_ok=True)

    cmap = plt.get_cmap(REDSHIFT_CMAP)
    norm = Normalize(vmin=0.0, vmax=ROMAN_Z_MAX)

    total_panels = len(ROMAN_SELECTION_PANELS)
    total_pages = int(np.ceil(total_panels / PLOTS_PER_PAGE))

    for zoom, output_dir, range_label in (
        (False, full_dir, "Full_Range"),
        (True, zoom_dir, "Zoomed"),
    ):
        for page in range(total_pages):
            start = page * PLOTS_PER_PAGE
            end = min(start + PLOTS_PER_PAGE, total_panels)
            page_panels = ROMAN_SELECTION_PANELS[start:end]

            fig, axes = plt.subplots(
                PLOT_NROWS, PLOT_NCOLS, figsize=(18, 16), squeeze=False
            )
            axes = axes.flatten()

            for ax, panel in zip(axes, page_panels):
                x_colour, y_colour, panel_title = panel

                for name, track in tracks.items():
                    add_redshift_track(
                        ax, track, name, x_colour, y_colour, cmap, norm
                    )

                x_limits, y_limits = calculate_panel_limits(
                    tracks, x_colour, y_colour, zoom=zoom
                )
                ax.set_xlim(*x_limits)
                ax.set_ylim(*y_limits)
                ax.set_xlabel(x_colour.upper())
                ax.set_ylabel(y_colour.upper())
                ax.set_title(panel_title)
                ax.tick_params(axis="both", labelsize=8)
                ax.grid()

            for ax in axes[len(page_panels):]:
                ax.set_visible(False)

            scalar_map = ScalarMappable(norm=norm, cmap=cmap)
            scalar_map.set_array([])
            colour_bar = fig.colorbar(
                scalar_map, ax=list(axes[:len(page_panels)]),
                fraction=0.025, pad=0.025)
            colour_bar.set_label("Redshift")
            colour_bar.set_ticks([1.5, 4.5, 7.5, 10.5, 13.5])
            colour_bar.set_ticklabels(REDSHIFT_COLOUR_LABELS)

            style_handles = [
                Line2D([0], [0], color="black", lw=1.6, linestyle="-",
                       label="Original spectral coverage"),
                Line2D([0], [0], color="black", lw=1.6, linestyle="--",
                       label="Artificially extended region"),
            ]
            fig.legend(
                handles=style_handles,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.995),
                ncol=2,
                frameon=True,
                fontsize=9,
            )

            zoom_text = (
                f"Zoomed ({ZOOM_PERCENTILES[0]:g}-{ZOOM_PERCENTILES[1]:g}th percentile)"
                if zoom else "Full colour range"
            )
            fig.suptitle(
                f"Roman WFI colour-colour tracks: {family_name.replace('_', ' ')} "
                f"— {zoom_text} (Page {page + 1}/{total_pages})",
                y=1.025,
                fontsize=13,
            )
            fig.subplots_adjust(
                left=0.07, right=0.91, bottom=0.06, top=0.91,
                wspace=0.38, hspace=0.48
            )

            filename = (
                f"{family_name}_Roman_colour_colour_{range_label}"
                f"_page_{page + 1:02d}.png"
            )
            fig.savefig(output_dir / filename, dpi=250, bbox_inches="tight")
            plt.close(fig)


def build_template_families(galaxy_tracks, lbg_tracks):
    families = {
        "Galaxy_Templates": {},
        "Larson_Templates": {},
        "LRD_Templates": {},
        "LBG_Templates": dict(lbg_tracks),
        "UCD_Standards": {},
    }

    for name, track in galaxy_tracks.items():
        if name.startswith("Larson_"):
            families["Larson_Templates"][name] = track
        elif name.startswith("LRD_"):
            families["LRD_Templates"][name] = track
        elif name.startswith("UCD_"):
            families["UCD_Standards"][name] = track
        else:
            families["Galaxy_Templates"][name] = track

    return families



def plot_roman_redshift_sequence(galaxy_tracks, lbg_tracks):
    """Generate the full and zoomed plot sets for each template family."""
    families = build_template_families(galaxy_tracks, lbg_tracks)

    for family_name, tracks in families.items():
        plot_family_colour_colour(family_name, tracks)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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