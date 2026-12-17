# High-Throughput DFT Workflow for High-Entropy Oxide (HEO) Slabs

This directory contains the Python batch-processing scripts used to construct the 72-atom rutile-type (110) high-entropy oxide (HEO) slab library and extract DFT-derived descriptors ($\Delta E_{\text{H}_2\text{O}}$, $\Delta G_{*\text{O}_3}$, and electronic-structure features) using VASP (version 5.4.4, PAW–PBE).

---

## Directory Structure & Script Overview

```text
01_dft_workflow/
├── README.md
├── extract_h2o_diss_energy.py          # Batch extract ΔE_H2O = E(*H + *OH) - E(*H2O) from VASP vasprun.xml
├── extract_o3_deltaG.py                # Batch extract ΔG_*O3 ≈ E(*O) + E(O2,g) - E(*O3) from VASP vasprun.xml
├── extract_oxidation_states.py         # Batch estimate element-averaged oxidation states from relaxed CONTCARs
├── 01_slab_generation/
│   └── heo_poscar_generator.py         # Generate 600 random 5–8 component HEO slab POSCARs (ΔS_mix >= 1.5R)
├── 02_electronic_features/
│   └── extract_heo_features.py         # Batch extract Bader charges, band gap, and surface d-band center
├── 03_h2o_adsorption/
│   └── h2o_adsorb_batch.py             # Batch place molecular H2O on surface metal sites (*H2O POSCARs)
├── 04_h2o_dissociation/
│   └── h2o_dissociation_batch.py       # Batch generate dissociated *H + *OH POSCARs paired 1-to-1 with *H2O
├── 05_o3_adsorption/
│   └── o3_adsorb_batch.py              # Batch place pre-optimized O3 parallel to surface metal sites (*O3 POSCARs)
├── 06_o_adsorption/
│   └── o3_to_o_batch.py                # Batch generate *O POSCARs paired 1-to-1 from relaxed *O3 structures
└── 08_site_features/
    └── extract_h2o_site_features.py    # Batch extract local active-site descriptors (one-hot metal, Bader, valence)
```

---

## General Usage

1. **Dependencies:** Python >= 3.9, `numpy`, `pandas`, and `pymatgen`.
2. **Batch workflow order:**
   - **Step 1 (`01_slab_generation/heo_poscar_generator.py`):** Provide a parent rutile (110) `CONTCAR` template (72 atoms: 24 metal + 48 O) and set `OUTPUT_MODE = "contcar"` to generate 600 unique 5–8 component HEO `POSCAR` files (`5HEO-1` to `8HEO-150`), then relax them in VASP using the parameters in Supporting Information Table S2.
   - **Step 2 (`02_electronic_features/extract_heo_features.py` & `extract_oxidation_states.py`):** After static VASP + Bader (`ACF.dat`) calculations on the relaxed clean slabs, run these batch scripts to extract element-averaged Bader charges, eigenvalue band gaps, surface average $d$-band centers, and oxidation states.
   - **Step 3 (`03_h2o_adsorption/h2o_adsorb_batch.py` -> `04_h2o_dissociation/h2o_dissociation_batch.py` -> `extract_h2o_diss_energy.py`):** Place molecular $\text{H}_2\text{O}$ on a surface metal site of each relaxed slab, relax in VASP to obtain $*\text{H}_2\text{O}$, construct the paired dissociated $*\text{H} + *\text{OH}$ configuration directly from the relaxed $*\text{H}_2\text{O}$ `CONTCAR`, relax again, and extract $\Delta E_{\text{H}_2\text{O}}$.
   - **Step 4 (`05_o3_adsorption/o3_adsorb_batch.py` -> `06_o_adsorption/o3_to_o_batch.py` -> `extract_o3_deltaG.py`):** Place pre-optimized $\text{O}_3$ parallel above a surface metal site, relax to obtain $*\text{O}_3$, retain the surface-nearest O atom to build the paired $*\text{O}$ configuration, relax again, and extract $\Delta G_{*\text{O}_3}$ using a relaxed triplet gas-phase $\text{O}_2$ reference in a $10 \times 10 \times 10\ \text{Å}^3$ cubic box.
   - **Step 5 (`08_site_features/extract_h2o_site_features.py`):** Extract active-site features (nearest surface metal one-hot encoding, metal–O distance, site Bader charge, site valence electrons, and site oxidation state) for each paired model.
3. **Path configuration:** Before running any batch extraction script, update the directory path constants at the top of the script to point to your local VASP calculation folders.
