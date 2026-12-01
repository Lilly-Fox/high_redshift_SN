
# import numpy as np
# from pathlib import Path


# # --------------------------------------------------
# # DIRECTORIES
# # --------------------------------------------------

# INPUT_DIR = Path(r"C:\Users\lmf53\OneDrive - University of Canterbury\CAS\Larson2022_SEDs")

# OUTPUT_DIR = Path(r"C:\Users\lmf53\OneDrive - University of Canterbury\CAS\Larson_templates_processed")


# NORM_MIN = 1300.0
# NORM_MAX = 1500.0

# # 2.301 microns observed at z = 10
# WEBSITE_NORM_WAVELENGTH = 23010.0 / 11.0

# def normalise_spectrum(wavelength, flux, method="window"):
#     if method == "window":
#         mask = (
#             (wavelength >= NORM_MIN)
#             & (wavelength <= NORM_MAX)
#             & np.isfinite(flux)
#             & np.isfinite(wavelength))

#         norm_wave = wavelength[mask]
#         norm_flux = flux[mask]

#         mean_flux = np.trapz(norm_flux, norm_wave) / (norm_wave[-1] - norm_wave[0])

#     elif method == "website":
#         mean_flux = np.interp(WEBSITE_NORM_WAVELENGTH,wavelength,flux)

#     else:
#         raise ValueError(
#             "method must be 'window' or 'website'"
#         )

#     return flux / mean_flux


# # --------------------------------------------------
# # LOAD, NORMALISE AND SAVE TEMPLATE
# # --------------------------------------------------

# def process_template(input_file, output_file, method="window"):

#     data = np.loadtxt(input_file)

#     wavelength = data[:, 0]
#     flux = data[:, 1]

#     # Sort by wavelength
#     order = np.argsort(wavelength)

#     wavelength = wavelength[order]
#     flux = flux[order]

#     # Normalise flux
#     normalised_flux = normalise_spectrum(
#         wavelength,
#         flux,
#         method=method
#     )

#     # Save wavelength and normalised flux
#     output_file.parent.mkdir(
#         parents=True,
#         exist_ok=True
#     )

#     output_data = np.column_stack(
#         (wavelength, normalised_flux)
#     )

#     np.savetxt(
#         output_file,
#         output_data,
#         fmt=["%.7e", "%.7e"],
#         header="Wavelength (Angstroms)    Normalised Flambda"
#     )


# # --------------------------------------------------
# # PROCESS TEMPLATE SETS
# # --------------------------------------------------

# def process_larson_templates(
#     input_dir,
#     output_dir,
#     method="window",
#     include_set35=False
# ):

#     ages = ["6", "65", "7"]

#     # Set 1: BPASS only
#     set1_suffix = ".dat"

#     # Set 3: BPASS + Cloudy, reduced Ly-alpha
#     set3_suffix = "_cloudy_LyaReduced.dat"

#     # Set 3.5: BPASS + Cloudy, less reduced Ly-alpha
#     set35_suffix = "_cloudy_LyaReducedNarrowband.dat"

#     # Set 4: BPASS + Cloudy, no Ly-alpha
#     set4_suffix = "_cloudy.dat"

#     # Output groups
#     groups = {
#         "z4_7": [set1_suffix, set3_suffix],
#         "z_gt8": [set1_suffix, set4_suffix]
#     }

#     if include_set35:
#         groups["z4_7"].append(set35_suffix)

#     for group_name, suffixes in groups.items():

#         for age in ages:

#             for suffix in suffixes:

#                 filename = (
#                     f"binc100z001age{age}{suffix}"
#                 )

#                 input_file = input_dir / filename

#                 if not input_file.exists():
#                     print(f"File not found: {filename}")
#                     continue

#                 output_file = (
#                     output_dir
#                     / group_name
#                     / filename
#                 )

#                 process_template(
#                     input_file,
#                     output_file,
#                     method=method
#                 )

#                 print(f"Processed: {filename} -> {group_name}")

#     print("\nTemplate processing complete.")

# process_larson_templates(
#     input_dir=INPUT_DIR,
#     output_dir=OUTPUT_DIR,
#     method="window",
#     include_set35=False
# )

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

folder = Path(r"C:\Users\lmf53\OneDrive - University of Canterbury\CAS\Larson_templates_processed\z_gt8")

def plot_full_seds(folder):
    files = sorted(folder.glob("*.dat"))
    fig, ax = plt.subplots(figsize=(11, 7))
    for file in files:
        data = np.loadtxt(file)
        wavelength = data[:, 0]
        flux = data[:, 1]
        mask = (np.isfinite(wavelength) & np.isfinite(flux) & (wavelength > 0) & (flux > 0))

        wavelength = wavelength[mask]
        flux = flux[mask]

        order = np.argsort(wavelength)
        wavelength = wavelength[order]
        flux = flux[order]

        ax.plot(wavelength,flux,label=file.stem,linewidth=1)

    ax.set_xscale("log")
    ax.set_yscale("log")

    ax.set_xlabel("Rest-frame wavelength (Angstroms)")
    ax.set_ylabel(r"Flux ($F_\lambda$)")

    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.savefig(r"C:\Users\lmf53\OneDrive - University of Canterbury\CAS\Larson_templates_processed\z_gt8\plot.png")
    plt.show()


plot_full_seds(folder)

