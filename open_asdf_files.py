
import roman_datamodels as rdm
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.colors import AsinhNorm

def open_asdf(filename):
    filename=Path(filename)
    with rdm.open(filename) as dm:
        try:
            primary=dm.get_primary_array_name()
        except Exception:
            primary="data"

        arrays={}
        for name in ["data","err","var_poisson","var_rnoise","var_flat","weight"]:
            arr=np.asarray(getattr(dm,name))
            if arr.ndim==2:
                arrays[name]=arr

        if primary not in arrays:
            try:
                arr=np.asarray(getattr(dm,primary))
                if arr.ndim==2:
                    arrays[primary]=arr
            except Exception:
                pass

        for name,arr in arrays.items():
            fig,ax=plt.subplots(figsize=(10,8))
            if name=="dq":
                im=ax.imshow(arr,origin="lower",cmap="viridis",interpolation="nearest")
            else:
                finite=arr[np.isfinite(arr)]
                if finite.size==0:
                    print(f"{name}: no finite values; skipping.")
                    plt.close(fig)
                    continue
                vmin,vmax=np.nanpercentile(finite,[1,99.5])
                if vmax<=vmin:
                    vmax=vmin+1
                im=ax.imshow(arr,origin="lower",cmap="gray",
                             norm=AsinhNorm(linear_width=1,vmin=vmin,vmax=vmax), interpolation="nearest")
            ax.set_title(f"{name.upper()} - {filename.name}")
            ax.set_xlabel("X pixel")
            ax.set_ylabel("Y pixel")
            fig.colorbar(im,ax=ax,label=name)
            fig.tight_layout()
        plt.show()

open_asdf(r"C:\Users\lmf53\OneDrive - University of Canterbury\CAS\MAST_2026-12-15T1120\roman_wfi\r01006_p_v01001001001001_082m68x58y31_f213_coadd.asdf")
