# High Redshift Supernova with CFHT and Roman

This is where I'll be putting my high-redshift supernova code, filters, files, etc. Eventually the code will be cleaned up so that there is a clear workflow, but I'm currently just including everything for posterity. 

There are no crazy packages needed, mostly scipy, numpy, and matplotlib, alongside stuff like pathlib that already comes with Python. The versions I am using are the most up-to-date as of November 2026 and am having no issues with it. All CFHT and Roman filters, along with the galaxy templates and LBG templates, are available in this directory.

The Week 1 code is my first attempt at replicating the color-color plots from Cooke J., Omori Y., Ryan-Weber E. V., 2013, MNRAS, 433, 2122. To avoid overwriting potentially useful code, I created Week2.py to fix the issues I hadn't properly dealt with. The final version of CFHT code is the Week3 version, with the path for Kinney spectra available in Week4. 

Roman filters and extended plots up to z~15 are seen in Week3_Roman.py and associated output folders. Larson is the Larson et al 2022 high-redshift galaxy templates and spectra available on their online repository. LRDs are a selection of little red dot spectra with confirmed redshift, although the plotting isn't very good and it is difficult to distinguish individual objects. 


Lilly Fox
Supervised by Prof. Jeff Cooke, Swinburne University of Technology
