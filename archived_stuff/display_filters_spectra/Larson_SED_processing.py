"""Processing and normalizing the Larson et al 2022 SEDs"""

import numpy as np
from pathlib import Path

INPUT_DIR = Path(r"C:\Users\lmf53\OneDrive - University of Canterbury\CAS\Larson2022_SEDs")
OUTPUT_DIR = Path(r"C:\Users\lmf53\OneDrive - University of Canterbury\CAS\Larson_templates_processed")

NORM_MIN = 1300.0
NORM_MAX = 1500.0

# 2.3 microns observed at z = 10
WEBSITE_NORM_WAVELENGTH = 23000.0 / 11.0 #Could interpolate over this to normalize np.interp(WEBSITE_NORM_WAVELENGTH, wavelength, flux)

def normalise_spectrum(wavelength, flux):
    mask = ((wavelength >= NORM_MIN) & (wavelength <= NORM_MAX) & np.isfinite(flux) & np.isfinite(wavelength))
    norm_wave = wavelength[mask]
    norm_flux = flux[mask]
    mean_flux = np.trapz(norm_flux, norm_wave) / (norm_wave[-1] - norm_wave[0])
    return flux / mean_flux


def process_template(input_file, output_file):
    data = np.loadtxt(input_file)
    wavelength = data[:, 0]
    flux = data[:, 1]
    order = np.argsort(wavelength)
    wavelength = wavelength[order]
    flux = flux[order]

    normalised_flux = normalise_spectrum(wavelength,flux)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_data = np.column_stack((wavelength, normalised_flux))
    np.savetxt(output_file,output_data,fmt=["%.7e", "%.7e"],
        header="Wavelength (Angstroms)    Normalised Flambda")


def process_larson_templates(input_dir, output_dir, method="window"):
    ages = ["6", "65", "7"] #Really 6, 6.5, 7
    set1_suffix = ".dat" #BPASS only
    set3_suffix = "_cloudy_LyaReduced.dat" #BPASS + Cloudy, reduced Lya (10%)
    set4_suffix = "_cloudy.dat" #BPASS + Cloudy, no Lya

    # Output groups
    groups = {"z4_7": [set1_suffix, set3_suffix], "z_gt8": [set1_suffix, set4_suffix]}

    for group_name, suffixes in groups.items():
        for age in ages:
            for suffix in suffixes:
                filename = (f"binc100z001age{age}{suffix}")
                input_file = input_dir / filename
                output_file = (output_dir / group_name / filename)
                process_template(input_file,output_file)

process_larson_templates(input_dir=INPUT_DIR, output_dir=OUTPUT_DIR)



# """Plotting the processed templates, just for interest"""

# import numpy as np
# import matplotlib.pyplot as plt
# from pathlib import Path

# folder = Path(r"C:\Users\lmf53\OneDrive - University of Canterbury\CAS\Larson_templates_processed\z_gt8")

# def plot_full_seds(folder):
#     files = sorted(folder.glob("*.dat"))
#     fig, ax = plt.subplots(figsize=(11, 7))
#     for file in files:
#         data = np.loadtxt(file)
#         wavelength = data[:, 0]
#         flux = data[:, 1]
#         mask = (np.isfinite(wavelength) & np.isfinite(flux) & (wavelength > 0) & (flux > 0))
#         wavelength = wavelength[mask]
#         flux = flux[mask]
#         order = np.argsort(wavelength)
#         wavelength = wavelength[order]
#         flux = flux[order]
#         ax.plot(wavelength,flux,label=file.stem,linewidth=1)

#     ax.set_xscale("log")
#     ax.set_yscale("log")
#     ax.set_xlabel("Rest-frame wavelength (Angstroms)")
#     ax.set_ylabel(r"Flux ($F_\lambda$)")
#     ax.legend()
#     ax.grid(True)
#     plt.tight_layout()
#     plt.savefig(r"C:\Users\lmf53\OneDrive - University of Canterbury\CAS\Larson_templates_processed\z_gt8\plot.png")
#     plt.show()

# plot_full_seds(folder)