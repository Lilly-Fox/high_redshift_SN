from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.ndimage import binary_dilation


NUMBER_OF_BINS = 15 
UCD_LAYER = 15       

# Neighbouring bins deliberately jump around the colour wheel.
BIN_COLOURS = [
    "#ae0303", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
    "#42d4f4", "#f032e6", "#808000", "#000075", "#ffe119",
    "#9a6324", "#469990", "#761F1F", "#b7ff00", "#000000",
]

COLOUR_MIN = 0.0      # also try -1.0
COLOUR_MAX = 5.0
CELL_SIZE = 0.05 #mag
NUMBER_OF_CELLS = 100 
COLOUR_ERROR = 0.05
MAX_JUMP = 1.0 # don't join points further apart than this
GREY = (0.75, 0.75, 0.75, 1.0)
PANELS_PER_PAGE = 12


def bin_name(bin_number):
    return f"{bin_number}-{bin_number + 1}"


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
    """Get the x, y, redshift and coverage values of one track."""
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

    # Then add points along the line joining each pair of neighbours.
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


def make_circle():
    """A small circular stamp used to widen the tracks."""
    radius = int(round(COLOUR_ERROR / CELL_SIZE))  # radius in grid cells
    size = 2 * radius + 1
    circle = np.zeros((size, size), dtype=bool)

    for row in range(size):
        for column in range(size):
            distance_squared = (row - radius) ** 2 + (column - radius) ** 2
            if distance_squared <= radius ** 2:
                circle[row, column] = True

    return circle



def make_purity_map(tracks, x_colour, y_colour, filter_names):
    """
        pure_bin  : the bin number of a pure cell, or -1 if not pure
        pure_real : True if a pure cell is backed by real spectral data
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

    # Widen the marked cells to allow for noise.
    circle = make_circle()
    for layer in range(NUMBER_OF_BINS + 1):
        all_points[layer] = binary_dilation(all_points[layer], structure=circle)
        real_points[layer] = binary_dilation(real_points[layer], structure=circle)

    count = np.zeros((NUMBER_OF_CELLS, NUMBER_OF_CELLS), dtype=int)
    any_real = np.zeros((NUMBER_OF_CELLS, NUMBER_OF_CELLS), dtype=bool)
    for layer in range(NUMBER_OF_BINS + 1):
        count = count + all_points[layer]
        any_real = any_real | real_points[layer]

    # A cell is pure if exactly one redshift bin is there, and no UCD.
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

        x, y, z, is_real = get_track_points(tracks[name], x_colour, y_colour,
                                            filter_names)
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



def draw_tracks(ax, tracks, x_colour, y_colour, filter_names):
    """Draw tracks, coloured by bin, with a black dot at each bin change."""
    for name in tracks:
        x, y, z, is_real = get_track_points(tracks[name], x_colour, y_colour,filter_names)

        if name.startswith("UCD_"):
            ax.scatter(x, y, marker="*", s=30, color="grey", zorder=4)
            continue

        lines = []
        colours = []
        styles = []
        for i in range(len(z) - 1):
            lines.append([(x[i], y[i]), (x[i + 1], y[i + 1])])

            middle_z = 0.5 * (z[i] + z[i + 1])
            colours.append(BIN_COLOURS[find_bin(middle_z)])

            if is_real[i] and is_real[i + 1]:
                styles.append("solid")
            else:
                styles.append("dashed")

        if len(lines) > 0:
            ax.add_collection(LineCollection(lines, colors=colours,linestyles=styles, linewidths=1.3))

        # Add a dot where the track reaches a whole-number redshift.
        dot_x = []
        dot_y = []
        for i in range(1, len(z)):
            is_whole_number = abs(z[i] - round(z[i])) < 0.000001
            if is_whole_number and z[i] < NUMBER_OF_BINS:
                dot_x.append(x[i])
                dot_y.append(y[i])
        ax.scatter(dot_x, dot_y, s=9, color="black", edgecolors="white",linewidths=0.4, zorder=3)


def draw_regions(ax, pure_bin, pure_real, occupied, only_bin=None):
    """Colour in the grid. If only_bin is given, only that bin is coloured."""
    image = np.zeros((NUMBER_OF_CELLS, NUMBER_OF_CELLS, 4))

    image[occupied] = GREY

    for b in range(NUMBER_OF_BINS):
        if only_bin is not None and b != only_bin:
            continue

        red, green, blue = to_rgb(BIN_COLOURS[b])
        real_cells = (pure_bin == b) & pure_real
        extended_cells = (pure_bin == b) & ~pure_real  # ~ means "not"

        image[real_cells] = (red, green, blue, 1.0)
        image[extended_cells] = (red, green, blue, 0.35)  # pale

    limits = (COLOUR_MIN, COLOUR_MAX, COLOUR_MIN, COLOUR_MAX)
    ax.imshow(image, origin="lower", interpolation="nearest", aspect="auto",
              extent=limits)


def finish_axis(ax, x_colour, y_colour):
    ax.set_xlim(COLOUR_MIN, COLOUR_MAX)
    ax.set_ylim(COLOUR_MIN, COLOUR_MAX)
    ax.set_xlabel(x_colour)
    ax.set_ylabel(y_colour)
    ax.grid(alpha=0.3)


def make_bin_legend():
    """One coloured square for each redshift bin."""
    handles = []
    for b in range(NUMBER_OF_BINS):
        handles.append(Patch(color=BIN_COLOURS[b], label="z=" + bin_name(b)))
    return handles


def new_page():
    fig, axes = plt.subplots(4, 3, figsize=(18, 20), constrained_layout=True)
    axes = axes.flatten()
    return fig, axes


def save_page(fig, axes, number_used, handles, title, filename):
    for i in range(number_used, PANELS_PER_PAGE):
        axes[i].set_visible(False)

    fig.legend(handles=handles, loc="outside lower center", ncol=6)
    fig.suptitle(title)
    fig.savefig(filename)
    plt.close(fig)


def save_track_pages(panels, tracks, family, filter_names, folder):
    handles = make_bin_legend()
    handles.append(Line2D([0], [0], color="black", label="original coverage"))
    handles.append(Line2D([0], [0], color="black", linestyle="--",label="extrapolated"))

    page = 1
    for start in range(0, len(panels), PANELS_PER_PAGE):
        page_panels = panels[start:start + PANELS_PER_PAGE]
        fig, axes = new_page()

        for i in range(len(page_panels)):
            x_colour = page_panels[i][0]
            y_colour = page_panels[i][1]
            draw_tracks(axes[i], tracks, x_colour, y_colour, filter_names)
            finish_axis(axes[i], x_colour, y_colour)

        title = f"{family} tracks (page {page})"
        filename = folder / f"tracks_{family}_page_{page}.png"
        save_page(fig, axes, len(page_panels), handles, title, filename)
        page += 1


def save_region_pages(panels, maps, folder):
    handles = make_bin_legend()
    handles.append(Patch(color=GREY, label="mixed / stars"))

    page = 1
    for start in range(0, len(panels), PANELS_PER_PAGE):
        page_panels = panels[start:start + PANELS_PER_PAGE]
        fig, axes = new_page()

        for i in range(len(page_panels)):
            x_colour = page_panels[i][0]
            y_colour = page_panels[i][1]
            pure_bin, pure_real, occupied = maps[(x_colour, y_colour)]
            draw_regions(axes[i], pure_bin, pure_real, occupied)
            finish_axis(axes[i], x_colour, y_colour)

        title = f"Redshift regions, all templates (page {page})"
        filename = folder / f"regions_page_{page}.png"
        save_page(fig, axes, len(page_panels), handles, title, filename)
        page += 1


def save_best_panels(table, maps, folder):
    """One figure showing the best panel for each redshift bin."""
    fig, axes = plt.subplots(5, 3, figsize=(16, 24), constrained_layout=True)
    axes = axes.flatten()
    for b in range(NUMBER_OF_BINS):
        ax = axes[b]

        rows_for_this_bin = table[table["bin_index"] == b]
        best = rows_for_this_bin.iloc[0]
        x_colour = best["x_colour"]
        y_colour = best["y_colour"]
        percent = 100 * best["completeness"]

        pure_bin, pure_real, occupied = maps[(x_colour, y_colour)]
        draw_regions(ax, pure_bin, pure_real, occupied, only_bin=b)
        finish_axis(ax, x_colour, y_colour)
        ax.set_title(f"z={bin_name(b)}: {percent:.0f}% of template points isolated")

    fig.suptitle("Best single panel for each redshift bin")
    fig.savefig(folder / "best_panel_per_bin.png", dpi=200)
    plt.close(fig)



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

    families = {
        "Galaxy": galaxy_family,
        "Larson": larson_family,
        "LRD": lrd_family,
        "LBG": lbg_tracks,
        "UCD": ucd_family,
    }

    # Track plots: one set of pages per family.
    for family in families:
        if len(families[family]) > 0:
            save_track_pages(panels, families[family], family, filter_names, folder)

    # Put every template together for the region maps.
    all_tracks = {}
    for name in galaxy_tracks:
        all_tracks[name] = galaxy_tracks[name]
    for name in lbg_tracks:
        all_tracks["LBG_" + name] = lbg_tracks[name]

    # Work out the pure regions and completeness for every panel.
    maps = {}
    rows = []
    for panel in panels:
        x_colour = panel[0]
        y_colour = panel[1]

        pure_bin, pure_real, occupied = make_purity_map(all_tracks, x_colour,
                                                        y_colour, filter_names)
        maps[(x_colour, y_colour)] = (pure_bin, pure_real, occupied)

        fractions = find_completeness(all_tracks, pure_bin, x_colour, y_colour,
                                      filter_names)
        for b in range(NUMBER_OF_BINS):
            row = {
                "z_bin": bin_name(b),
                "bin_index": b,
                "x_colour": x_colour,
                "y_colour": y_colour,
                "completeness": fractions[b],
            }
            rows.append(row)

    save_region_pages(panels, maps, folder)

    table = pd.DataFrame(rows)
    table = table.sort_values(["bin_index", "completeness"], ascending=[True, False])
    save_best_panels(table, maps, folder)