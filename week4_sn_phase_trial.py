
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from itertools import combinations
from scipy.integrate import trapezoid
from astropy import units as u
from astroquery.svo_fps import SvoFps
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable


SN_DIR = Path(r"C:\Users\lmf53\OneDrive - University of Canterbury\CAS\trial_sn\sn1997do")
OUTPUT_DIR = Path(r"C:\Users\lmf53\OneDrive - University of Canterbury\CAS\sn_trial_plots")

FILTERS = [
    "Roman/WFI.F062",
    "Roman/WFI.F087",
    "Roman/WFI.F106",
    "Roman/WFI.F129",
    "Roman/WFI.F158",
    "Roman/WFI.F184",
    "Roman/WFI.F213"
]

FILTER_NAMES = [
    "F062", "F087", "F106", "F129",
    "F158", "F184", "F213"
]

Z_MIN = 0.0
Z_MAX = 7.0
Z_STEP = 0.05

Z_MARKER_INTERVAL = 0.5
MIN_FILTER_COVERAGE = 0.99
C = 2.99792458e18
REDSHIFT_CMAP = "turbo"

PLOTS_PER_PAGE = 12
PLOT_NCOLS = 3
PLOT_NROWS = 4

COLOUR_MIN = 0.0
COLOUR_MAX = 30.0



SELECTION_PANELS = []

for i in range(len(FILTER_NAMES) - 2):
    for j in range(i + 1, len(FILTER_NAMES) - 1):
        for k in range(j + 1, len(FILTER_NAMES)):

            x_colour = f"{FILTER_NAMES[i]}-{FILTER_NAMES[j]}"
            y_colour = f"{FILTER_NAMES[j]}-{FILTER_NAMES[k]}"

            panel_title = f"{x_colour} vs {y_colour}"

            SELECTION_PANELS.append(
                (x_colour, y_colour, panel_title)
            )

COLOUR_PAIRS = [
    f"{first}-{second}"
    for first, second in combinations(FILTER_NAMES, 2)
]


def load_dat_file(filename):
    data = np.loadtxt(filename, comments="#", ndmin=2)
    wavelength = np.asarray(data[:, 0], dtype=float)
    flux = np.asarray(data[:, 1], dtype=float)
    valid = ( np.isfinite(wavelength) & np.isfinite(flux) & (wavelength > 0))
    wavelength = wavelength[valid]
    flux = flux[valid]
    return wavelength, flux


def load_spectra(directory):
    spectra = {}
    files = sorted(directory.glob("*.flm"))
    for filename in files:
        wavelength, flux = load_dat_file(filename)
        spectra[filename.stem] = {"wavelength": wavelength,"flux": flux}
    return spectra


def load_filters():
    filters = {}
    for filter_id, filter_name in zip(FILTERS, FILTER_NAMES):
        data = SvoFps.get_transmission_data(filter_id)
        wavelength = np.asarray(data["Wavelength"].quantity.to_value(u.AA),dtype=float)
        throughput = np.asarray(data["Transmission"],dtype=float)
        order = np.argsort(wavelength)

        wavelength = wavelength[order]
        throughput = throughput[order]
        filters[filter_name] = {
            "wavelength": wavelength,
            "throughput": throughput}

    return filters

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
    if not np.isfinite(mean_fnu) or mean_fnu <= 0:
        return np.nan
    return -2.5 * np.log10(mean_fnu)


def calculate_magnitudes(wavelength, flux, filters):
    magnitudes = {}
    for filter_name in FILTER_NAMES:
        filt = filters[filter_name]
        mean_fnu = calculate_filter_flux(wavelength,flux,filt["wavelength"],filt["throughput"])
        magnitudes[filter_name] = calculate_ab_magnitude(mean_fnu)
    return magnitudes


def calculate_colours(magnitudes):
    colours = {}
    for first_filter, second_filter in combinations(FILTER_NAMES, 2):
        colour_name = f"{first_filter}-{second_filter}"
        first_mag = magnitudes[first_filter]
        second_mag = magnitudes[second_filter]
        if np.isfinite(first_mag) and np.isfinite(second_mag):
            colours[colour_name] = first_mag - second_mag
        else:
            colours[colour_name] = np.nan
    return colours


def redshift_spectrum(wavelength, flux, redshift):
    observed_wavelength = wavelength * (1.0 + redshift)
    observed_flux = flux / (1.0 + redshift)
    return observed_wavelength, observed_flux


def calculate_redshift_tracks(spectra, filters, redshifts):
    tracks = {}
    for name, spectrum in spectra.items():
        wavelength = spectrum["wavelength"]
        flux = spectrum["flux"]
        track = {"redshift": [],"real_data": []}
        for redshift in redshifts:
            obs_wave, obs_flux = redshift_spectrum(wavelength,flux,redshift)
            magnitudes = calculate_magnitudes(obs_wave,obs_flux,filters)
            colours = calculate_colours(magnitudes)
            track["redshift"].append(redshift)

            for colour_name, colour_value in colours.items():
                if colour_name not in track:
                    track[colour_name] = []

                track[colour_name].append(colour_value)

        for key in track:
            track[key] = np.asarray(track[key])

        tracks[name] = track
    return tracks


def marker_indices_for_redshift(redshifts):
    redshifts = np.asarray(redshifts, dtype=float)
    return np.where(
        np.isclose(redshifts / Z_MARKER_INTERVAL, np.round(redshifts / Z_MARKER_INTERVAL),atol=1e-8))[0]


def add_redshift_track(ax,track,x_colour,y_colour,cmap,norm):
    redshift = track["redshift"]
    x = track[x_colour]
    y = track[y_colour]
    valid = (np.isfinite(redshift) & np.isfinite(x) & np.isfinite(y) )
    points = np.column_stack((x, y))
    segments = []
    segment_colours = []
    for i in range(len(redshift) - 1):
        if not (valid[i] and valid[i + 1]):
            continue
        segments.append(points[i:i + 2])
        midpoint_z = 0.5 * (redshift[i] + redshift[i + 1])
        segment_colours.append(cmap(norm(midpoint_z)))

    if segments:
        collection = LineCollection(segments,colors=segment_colours,linewidths=1.5)
        ax.add_collection(collection)

    marker_indices = marker_indices_for_redshift(redshift)
    marker_indices = marker_indices[valid[marker_indices]]
    if marker_indices.size:
        ax.scatter(x[marker_indices],y[marker_indices],
            c=redshift[marker_indices],cmap=cmap,norm=norm,s=12,edgecolors="none",zorder=3)


def plot_colour_colour(tracks):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cmap = plt.get_cmap(REDSHIFT_CMAP)
    norm = Normalize(vmin=Z_MIN,vmax=Z_MAX)
    total_panels = len(SELECTION_PANELS)
    total_pages = int(np.ceil(total_panels / PLOTS_PER_PAGE))
    for page in range(total_pages):
        start = page * PLOTS_PER_PAGE
        end = min(start + PLOTS_PER_PAGE,total_panels)
        page_panels = SELECTION_PANELS[start:end]
        fig, axes = plt.subplots(PLOT_NROWS,PLOT_NCOLS,figsize=(18, 16),squeeze=False)
        axes = axes.flatten()

        for ax, panel in zip(axes, page_panels):
            x_colour, y_colour, panel_title = panel
            for name, track in tracks.items():
                add_redshift_track(ax, track,x_colour,y_colour,cmap,norm)

            ax.set_xlim(COLOUR_MIN, COLOUR_MAX)
            ax.set_ylim(COLOUR_MIN, COLOUR_MAX)
            ax.set_xlabel(x_colour)
            ax.set_ylabel(y_colour)
            ax.set_title(panel_title)

            ax.grid()
            ax.tick_params(axis="both",labelsize=8)

        for ax in axes[len(page_panels):]:ax.set_visible(False)
        scalar_map = ScalarMappable(norm=norm,cmap=cmap)
        scalar_map.set_array([])
        colour_bar = fig.colorbar(scalar_map,ax=list(axes[:len(page_panels)]),fraction=0.025)
        colour_bar.set_label("Redshift")
        fig.suptitle(f"Supernova colour-colour redshift tracks (Page {page + 1}/{total_pages})",fontsize=14)
        filename = (f"SN_colour_colour_page_{page + 1:02d}.png")
        fig.savefig(OUTPUT_DIR / filename)
        plt.close(fig)



def main():
    spectra = load_spectra(SN_DIR)
    filters = load_filters()
    redshifts = np.round(np.arange(Z_MIN, Z_MAX + Z_STEP / 2, Z_STEP),3)
    tracks = calculate_redshift_tracks(spectra,filters,redshifts)
    plot_colour_colour(tracks)



main()
