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

SN_DIR = Path(r"C:\Users\lmf53\OneDrive - University of Canterbury\CAS\trial_sn")
OUTPUT_DIR = Path(r"C:\Users\lmf53\OneDrive - University of Canterbury\CAS\sn_trial_plots")

FILTERS = ["Roman/WFI.F062","Roman/WFI.F087","Roman/WFI.F106","Roman/WFI.F129","Roman/WFI.F158","Roman/WFI.F184","Roman/WFI.F213"]
FILTER_NAMES = ["F062","F087","F106","F129","F158","F184","F213"]

MIN_FILTER_COVERAGE = 0.99
C = 2.99792458e18
TIME_CMAP = "turbo"
PLOTS_PER_PAGE = 12
PLOT_NCOLS = 3
PLOT_NROWS = 4
COLOUR_MIN = 0.0
COLOUR_MAX = 5.0

SELECTION_PANELS = []
for i in range(len(FILTER_NAMES)-2):
    for j in range(i+1,len(FILTER_NAMES)-1):
        for k in range(j+1,len(FILTER_NAMES)):
            x_colour = f"{FILTER_NAMES[i]}-{FILTER_NAMES[j]}"
            y_colour = f"{FILTER_NAMES[j]}-{FILTER_NAMES[k]}"
            SELECTION_PANELS.append((x_colour,y_colour,f"{x_colour} vs {y_colour}"))

COLOUR_PAIRS = [f"{a}-{b}" for a,b in combinations(FILTER_NAMES,2)]

def load_dat_file(filename):
    data = np.loadtxt(filename,comments="#",ndmin=2)
    time, wavelength, flux = data[:,0], data[:,1], data[:,2]
    valid = np.isfinite(time) & np.isfinite(wavelength) & np.isfinite(flux)&(wavelength>0)
    return time[valid], wavelength[valid], flux[valid]

# def load_spectra(directory):
#     spectra = {}
#     files = sorted(directory.glob("*.dat"))
#     if not files:
#         raise FileNotFoundError(f"No .dat files found in {directory}")
#     for filename in files:
#         time,wavelength,flux = load_dat_file(filename)
#         epochs = []
#         for epoch_time in np.unique(time):
#             mask = np.isclose(time,epoch_time,rtol=0,atol=1e-10)
#             order = np.argsort(wavelength[mask])
#             epochs.append({"time":epoch_time,"wavelength":wavelength[mask][order],"flux":flux[mask][order]})
#         spectra[filename.stem] = epochs
#     return spectra

def load_spectra(directory):
    spectra = {}
    files = sorted(list(directory.glob("*.day"))+list(directory.glob("*.dat")))
    for filename in files:
        time,wavelength,flux = load_dat_file(filename)
        epochs = []
        for epoch_time in np.unique(time):
            mask = np.isclose(time,epoch_time,rtol=0,atol=1e-10)
            order = np.argsort(wavelength[mask])
            epochs.append({"time":epoch_time,"wavelength":wavelength[mask][order],"flux":flux[mask][order]})
        spectra[filename.stem] = epochs
    return spectra


def load_filters():
    filters = {}
    for filter_id,filter_name in zip(FILTERS,FILTER_NAMES):
        data = SvoFps.get_transmission_data(filter_id)
        wavelength = np.asarray(data["Wavelength"].quantity.to_value(u.AA),dtype=float)
        throughput = np.asarray(data["Transmission"],dtype=float)
        order = np.argsort(wavelength)
        filters[filter_name] = {"wavelength":wavelength[order],"throughput":throughput[order]}
    return filters

def calculate_filter_flux(spectrum_wavelength,spectrum_flux,filter_wavelength,filter_throughput):
    total_response = trapezoid(filter_throughput/filter_wavelength,filter_wavelength)
    if total_response <= 0:
        return np.nan
    covered = (filter_wavelength>=spectrum_wavelength[0])&(filter_wavelength<=spectrum_wavelength[-1])
    covered_wavelength = filter_wavelength[covered]
    throughput = filter_throughput[covered]
    if len(covered_wavelength)<2:
        return np.nan
    flux = np.interp(covered_wavelength,spectrum_wavelength,spectrum_flux)
    covered_response = trapezoid(throughput/covered_wavelength,covered_wavelength)
    if covered_response/total_response < MIN_FILTER_COVERAGE:
        return np.nan
    numerator = trapezoid(flux*throughput*covered_wavelength,covered_wavelength)
    mean_fnu = numerator/(C*covered_response)
    return mean_fnu if np.isfinite(mean_fnu) and mean_fnu>0 else np.nan

def calculate_ab_magnitude(mean_fnu):
    return -2.5*np.log10(mean_fnu) if np.isfinite(mean_fnu) and mean_fnu>0 else np.nan

def calculate_magnitudes(wavelength,flux,filters):
    return {name:calculate_ab_magnitude(calculate_filter_flux(wavelength,flux,filters[name]["wavelength"],filters[name]["throughput"])) for name in FILTER_NAMES}

def calculate_colours(magnitudes):
    colours = {}
    for first,second in combinations(FILTER_NAMES,2):
        a,b = magnitudes[first],magnitudes[second]
        colours[f"{first}-{second}"] = a-b if np.isfinite(a) and np.isfinite(b) else np.nan
    return colours


def calculate_time_tracks(spectra,filters):
    tracks = {}
    for name,epochs in spectra.items():
        track = {"time":[]}
        for colour in COLOUR_PAIRS:
            track[colour] = []

        for epoch in epochs:
            magnitudes = calculate_magnitudes(epoch["wavelength"],epoch["flux"],filters)
            colours = calculate_colours(magnitudes)
            track["time"].append(epoch["time"])
            for colour,value in colours.items():
                track[colour].append(value)

        tracks[name] = {key:np.asarray(value,dtype=float) for key,value in track.items()}
    return tracks



# def add_time_track(ax,track,x_colour,y_colour,cmap,norm):
#     time = track["time"]
#     x,y = track[x_colour],track[y_colour]
#     valid = np.isfinite(time)&np.isfinite(x)&np.isfinite(y)
#     points = np.column_stack((x,y))
#     segments,segment_times = [],[]
#     for i in range(len(time)-1):
#         if valid[i] and valid[i+1]:
#             segments.append(points[i:i+2])
#             segment_times.append(0.5*(time[i]+time[i+1]))
#     if segments:
#         collection = LineCollection(segments,cmap=cmap,norm=norm,linewidths=1.5)
#         collection.set_array(np.asarray(segment_times))
#         ax.add_collection(collection)
#     if np.any(valid):
#         ax.scatter(x[valid],y[valid],c=time[valid],cmap=cmap,norm=norm,s=12,edgecolors="none",zorder=3)

def add_time_track(ax,track,x_colour,y_colour,cmap,norm,linestyle):
    time = track["time"]
    x,y = track[x_colour],track[y_colour]
    valid = np.isfinite(time)&np.isfinite(x)&np.isfinite(y)
    points = np.column_stack((x,y))
    segments,segment_times = [],[]
    for i in range(len(time)-1):
        if valid[i] and valid[i+1]:
            segments.append(points[i:i+2])
            segment_times.append(0.5*(time[i]+time[i+1]))
    if segments:
        collection = LineCollection(segments,cmap=cmap,norm=norm,linewidths=1.5,linestyles=linestyle)
        collection.set_array(np.asarray(segment_times))
        ax.add_collection(collection)
    if np.any(valid):
        ax.scatter(x[valid],y[valid],c=time[valid],cmap=cmap,norm=norm,s=8,edgecolors="none",zorder=3)


# def plot_colour_colour(tracks):
#     OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
#     cmap = plt.get_cmap(TIME_CMAP)
#     all_times = np.concatenate([track["time"] for track in tracks.values()])
#     time_min,time_max = np.nanmin(all_times),np.nanmax(all_times)
#     norm = Normalize(vmin=time_min-0.5,vmax=time_max+0.5) if np.isclose(time_min,time_max) else Normalize(vmin=time_min,vmax=time_max)
#     total_panels = len(SELECTION_PANELS)
#     total_pages = int(np.ceil(total_panels/PLOTS_PER_PAGE))
#     for page in range(total_pages):
#         page_panels = SELECTION_PANELS[page*PLOTS_PER_PAGE:min((page+1)*PLOTS_PER_PAGE,total_panels)]
#         fig,axes = plt.subplots(PLOT_NROWS,PLOT_NCOLS,figsize=(18,16),squeeze=False)
#         axes = axes.flatten()
#         for ax,(x_colour,y_colour,panel_title) in zip(axes,page_panels):
#             for track in tracks.values():
#                 add_time_track(ax,track,x_colour,y_colour,cmap,norm)

#             all_x = np.concatenate([t[x_colour] for t in tracks.values()])
#             all_y = np.concatenate([t[y_colour] for t in tracks.values()])
#             valid_x = all_x[np.isfinite(all_x)]
#             valid_y = all_y[np.isfinite(all_y)]

#             if len(valid_x) and len(valid_y):
#                 x_min,x_max = np.min(valid_x),np.max(valid_x)
#                 y_min,y_max = np.min(valid_y),np.max(valid_y)
#                 x_pad = max((x_max-x_min)*0.1,0.2)
#                 y_pad = max((y_max-y_min)*0.1,0.2)
#                 ax.set_xlim(x_min-x_pad,x_max+x_pad)
#                 ax.set_ylim(y_min-y_pad,y_max+y_pad)

#             ax.set_xlabel(x_colour)
#             ax.set_ylabel(y_colour)
#             ax.set_title(panel_title)
#             ax.grid()
#             ax.tick_params(axis="both",labelsize=8)
#         for ax in axes[len(page_panels):]:
#             ax.set_visible(False)
#         scalar_map = ScalarMappable(norm=norm,cmap=cmap)
#         scalar_map.set_array([])
#         colour_bar = fig.colorbar(scalar_map,ax=list(axes[:len(page_panels)]),fraction=0.025)
#         colour_bar.set_label("Time since explosion (days)")
#         fig.suptitle(f"Supernova colour-colour time evolution (Page {page+1}/{total_pages})",fontsize=14)
#         filename = f"SN_colour_colour_time_page_{page+1:02d}.png"
#         fig.savefig(OUTPUT_DIR/filename,dpi=300,bbox_inches="tight")
#         plt.close(fig)

def plot_colour_colour(tracks):
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    cmap = plt.get_cmap(TIME_CMAP)
    all_times = np.concatenate([t["time"] for t in tracks.values()])
    time_min,time_max = np.nanmin(all_times),np.nanmax(all_times)
    norm = Normalize(vmin=time_min-0.5,vmax=time_max+0.5) if np.isclose(time_min,time_max) else Normalize(vmin=time_min,vmax=time_max)

    line_styles = ["solid","dashed","dashdot","dotted",(0,(5,1)),(0,(3,1,1,1)),(0,(5,2,1,2))]
    from matplotlib.lines import Line2D
    names = list(tracks.keys())
    styles = {name:line_styles[i%len(line_styles)] for i,name in enumerate(names)}

    legend_handles = [
        Line2D([0],[0],color="black",linestyle=styles[name],linewidth=1.8,label=name)
        for name in names
    ]

    total_panels = len(SELECTION_PANELS)
    total_pages = int(np.ceil(total_panels/PLOTS_PER_PAGE))

    for page in range(total_pages):
        page_panels = SELECTION_PANELS[page*PLOTS_PER_PAGE:min((page+1)*PLOTS_PER_PAGE,total_panels)]
        fig,axes = plt.subplots(PLOT_NROWS,PLOT_NCOLS,figsize=(18,16),squeeze=False)
        axes = axes.flatten()

        for ax,(x_colour,y_colour,panel_title) in zip(axes,page_panels):
            for name,track in tracks.items():
                add_time_track(ax,track,x_colour,y_colour,cmap,norm,styles[name])

            all_x = np.concatenate([t[x_colour] for t in tracks.values()])
            all_y = np.concatenate([t[y_colour] for t in tracks.values()])
            valid_x,valid_y = all_x[np.isfinite(all_x)],all_y[np.isfinite(all_y)]

            if len(valid_x) and len(valid_y):
                x_min,x_max = valid_x.min(),valid_x.max()
                y_min,y_max = valid_y.min(),valid_y.max()
                x_pad = max((x_max-x_min)*0.1,0.2)
                y_pad = max((y_max-y_min)*0.1,0.2)
                ax.set_xlim(x_min-x_pad,x_max+x_pad)
                ax.set_ylim(y_min-y_pad,y_max+y_pad)

            ax.set_xlabel(x_colour)
            ax.set_ylabel(y_colour)
            ax.set_title(panel_title)
            ax.grid()
            ax.tick_params(axis="both",labelsize=8)

        for ax in axes[len(page_panels):]:
            ax.set_visible(False)

        scalar_map = ScalarMappable(norm=norm,cmap=cmap)
        scalar_map.set_array([])
        colour_bar = fig.colorbar(scalar_map,ax=list(axes[:len(page_panels)]),fraction=0.025)
        colour_bar.set_label("Time since explosion (days)")

        fig.legend(handles=legend_handles,loc="lower center",bbox_to_anchor=(0.5,0.005),ncol=min(len(names),4),fontsize=8,title="Supernova templates")
        fig.suptitle(f"Supernova colour-colour time evolution (Page {page+1}/{total_pages})",fontsize=14,y=0.99)
        fig.subplots_adjust(bottom=0.12,top=0.94)

        filename = f"SN_colour_colour_time_page_{page+1:02d}.png"
        fig.savefig(OUTPUT_DIR/filename,dpi=300,bbox_inches="tight")
        plt.close(fig)

def main():
    spectra = load_spectra(SN_DIR)
    filters = load_filters()
    tracks = calculate_time_tracks(spectra,filters)
    plot_colour_colour(tracks)


main()
