from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
#import pandas as pd
#from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
#from matplotlib.lines import Line2D
from matplotlib.patches import Patch



NUMBER_OF_BINS = 15 
UCD_LAYER = 15       

BIN_COLOURS = [
    "#ae0303", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
    "#42d4f4", "#f032e6", "#808000", "#000075", "#ffe119",
    "#9a6324", "#469990", "#761F1F", "#b7ff00", "#000000",
]

COLOUR_MIN = -1.0
COLOUR_MAX = 5.0
CELL_SIZE = 0.05 #mag
NUMBER_OF_CELLS = 100 
COLOUR_ERROR = 0.05
MAX_JUMP = 1.0 # don't join points further apart than this
GREY = (0.75, 0.75, 0.75, 1.0)
PANELS_PER_PAGE = 12


def find_bin(z):
    bin_number = int(z + 0.00000001)
    if bin_number > NUMBER_OF_BINS - 1:
        bin_number = NUMBER_OF_BINS - 1
    return bin_number


def find_cell(colour):
    cell = int((colour - COLOUR_MIN) / CELL_SIZE)
    if cell < 0:
        cell = 0
    if cell > NUMBER_OF_CELLS - 1:
        cell = NUMBER_OF_CELLS - 1
    return cell


def get_track_points(track, x_colour, y_colour, filter_names):
    """one track."""
    x = np.array(track[x_colour], dtype=float)
    y = np.array(track[y_colour], dtype=float)
    z = np.array(track["redshift"], dtype=float)

    x = np.clip(x, COLOUR_MIN, COLOUR_MAX)
    y = np.clip(y, COLOUR_MIN, COLOUR_MAX)
    filters_used = x_colour.split("-") + y_colour.split("-")

    is_real = np.ones(len(z), dtype=bool) #Each filter has data
    for filter_name in filters_used:
        column = filter_names.index(filter_name)
        is_real = is_real & track["real_data"][:, column]

    return x, y, z, is_real



def fill_in_track(x, y, z, is_real):
    new_x = []
    new_y = []
    new_z = []
    new_real = []

    for i in range(len(z)):
        if np.isfinite(x[i]) and np.isfinite(y[i]):
            new_x.append(x[i])
            new_y.append(y[i])
            new_z.append(z[i])
            new_real.append(is_real[i])

    for i in range(len(z) - 1):
        if not np.isfinite(x[i]) or not np.isfinite(y[i]):
            continue
        if not np.isfinite(x[i + 1]) or not np.isfinite(y[i + 1]):
            continue

        x_step = x[i + 1] - x[i]
        y_step = y[i + 1] - y[i]
        length = max(abs(x_step), abs(y_step))
        if length > MAX_JUMP:
            continue

        number_of_points = int(np.ceil(length / (CELL_SIZE / 2))) + 2
        for k in range(1, number_of_points - 1):
            fraction = k / (number_of_points - 1)
            new_x.append(x[i] + fraction * x_step)
            new_y.append(y[i] + fraction * y_step)
            new_z.append(z[i] + fraction * (z[i + 1] - z[i]))
            new_real.append(is_real[i] and is_real[i + 1])

    return new_x, new_y, new_z, new_real


def make_purity_map(tracks, x_colour, y_colour, filter_names):
    """
        pure_bin  : the bin number of a pure cell, or -1 if not pure
        pure_real : True if a pure cell is backed by real data
        occupied  : True if anything at all lands in the cell
    """
    shape = (NUMBER_OF_BINS + 1, NUMBER_OF_CELLS, NUMBER_OF_CELLS)
    all_points = np.zeros(shape, dtype=bool)
    real_points = np.zeros(shape, dtype=bool)

    for name in tracks:
        x, y, z, is_real = get_track_points(tracks[name], x_colour, y_colour,filter_names)
        x, y, z, is_real = fill_in_track(x, y, z, is_real)

        for i in range(len(x)):
            if name.startswith("UCD_"):
                layer = UCD_LAYER
            else:
                layer = find_bin(z[i])

            row = find_cell(y[i])
            column = find_cell(x[i])
            all_points[layer, row, column] = True
            if is_real[i]:
                real_points[layer, row, column] = True

    count = np.zeros((NUMBER_OF_CELLS, NUMBER_OF_CELLS), dtype=int)
    any_real = np.zeros((NUMBER_OF_CELLS, NUMBER_OF_CELLS), dtype=bool)
    for layer in range(NUMBER_OF_BINS + 1):
        count = count + all_points[layer]
        any_real = any_real | real_points[layer]

    pure_bin = np.full((NUMBER_OF_CELLS, NUMBER_OF_CELLS), -1)
    for b in range(NUMBER_OF_BINS):
        only_this_bin = all_points[b] & (count == 1)
        pure_bin[only_this_bin] = b

    pure_real = (pure_bin >= 0) & any_real
    occupied = count > 0

    return pure_bin, pure_real, occupied


def find_completeness(tracks, pure_bin, x_colour, y_colour, filter_names):
    """For each bin, what fraction of its template points are in its pure region?"""
    hits = np.zeros(NUMBER_OF_BINS)
    totals = np.zeros(NUMBER_OF_BINS)

    for name in tracks:
        if name.startswith("UCD_"):
            continue

        x, y, z, is_real = get_track_points(tracks[name], x_colour, y_colour,filter_names)
        for i in range(len(z)):
            b = find_bin(z[i])
            totals[b] += 1 

            if np.isfinite(x[i]) and np.isfinite(y[i]):
                if pure_bin[find_cell(y[i]), find_cell(x[i])] == b:
                    hits[b] += 1

    fractions = np.zeros(NUMBER_OF_BINS)
    for b in range(NUMBER_OF_BINS):
        if totals[b] > 0:
            fractions[b] = hits[b] / totals[b]

    return fractions


def draw_regions(ax, pure_bin, pure_real, occupied, only_bin=None):
    """Colour in the grid. If only_bin is given, only that bin is coloured."""
    image = np.zeros((NUMBER_OF_CELLS, NUMBER_OF_CELLS, 4))

    image[occupied] = GREY
    for b in range(NUMBER_OF_BINS):
        if only_bin is not None and b != only_bin:
            continue

        red, green, blue = to_rgb(BIN_COLOURS[b])
        real_cells = (pure_bin == b) & pure_real
        image[real_cells] = (red, green, blue, 1.0)

    limits = (COLOUR_MIN, COLOUR_MAX, COLOUR_MIN, COLOUR_MAX)
    ax.imshow(image, origin="lower", interpolation="nearest", aspect="auto",extent=limits)


def save_region_pages(panels, maps, folder):
    handles = []
    for b in range(NUMBER_OF_BINS):
        handles.append(Patch(color=BIN_COLOURS[b], label=f"z= {b}-{b + 1}"))
    handles.append(Patch(color=GREY, label="contaminated"))

    page = 1
    for start in range(0, len(panels), PANELS_PER_PAGE):
        page_panels = panels[start:start + PANELS_PER_PAGE]
        fig, axes = plt.subplots(4, 3, figsize=(18, 20), constrained_layout=True)
        axes = axes.flatten()

        for i in range(len(page_panels)):
            x_colour = page_panels[i][0]
            y_colour = page_panels[i][1]
            pure_bin, pure_real, occupied = maps[(x_colour, y_colour)]
            draw_regions(axes[i], pure_bin, pure_real, occupied)

            axes[i].set_xlim(COLOUR_MIN, COLOUR_MAX)
            axes[i].set_ylim(COLOUR_MIN, COLOUR_MAX)
            axes[i].set_xlabel(x_colour)
            axes[i].set_ylabel(y_colour)
            axes[i].grid(alpha=0.3)

        title = f"Redshift regions, all templates (page {page})"
        filename = folder / f"regions_page_{page}.png"
        for i in range(len(page_panels), PANELS_PER_PAGE):
            axes[i].set_visible(False)

        fig.legend(handles=handles, loc="outside lower center", ncol=6)
        fig.suptitle(title)
        fig.savefig(filename)
        plt.close(fig)
        page += 1


def make_region_products(galaxy_tracks, lbg_tracks, panels, filter_names, output_dir):
    folder = Path(output_dir) / "Redshift_Regions"
    folder.mkdir(parents=True, exist_ok=True)
    galaxy_family = {}
    larson_family = {}
    lrd_family = {}
    ucd_family = {}

    for name in galaxy_tracks:
        if name.startswith("Larson_"):
            larson_family[name] = galaxy_tracks[name]
        elif name.startswith("LRD_"):
            lrd_family[name] = galaxy_tracks[name]
        elif name.startswith("UCD_"):
            ucd_family[name] = galaxy_tracks[name]
        else:
            galaxy_family[name] = galaxy_tracks[name]

    all_tracks = {}
    for name in galaxy_tracks:
        all_tracks[name] = galaxy_tracks[name]
    for name in lbg_tracks:
        all_tracks["LBG_" + name] = lbg_tracks[name]

    maps = {}
    rows = []
    for panel in panels:
        x_colour = panel[0]
        y_colour = panel[1]
        pure_bin, pure_real, occupied = make_purity_map(all_tracks, x_colour,y_colour, filter_names)
        maps[(x_colour, y_colour)] = (pure_bin, pure_real, occupied)

        fractions = find_completeness(all_tracks, pure_bin, x_colour, y_colour, filter_names)
        for b in range(NUMBER_OF_BINS):
            row = {
                "z_bin": f"{b}-{b + 1}",
                "bin_index": b,
                "x_colour": x_colour,
                "y_colour": y_colour,
                "completeness": fractions[b]}
            rows.append(row)

    save_region_pages(panels, maps, folder)
