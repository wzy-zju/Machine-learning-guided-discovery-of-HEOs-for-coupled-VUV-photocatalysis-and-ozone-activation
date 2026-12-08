from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pymatgen.analysis.bond_valence import BVAnalyzer
from pymatgen.io.vasp.outputs import Vasprun


# =====================
# Global configuration
# =====================
BASE_DIR_H2O = Path("../03_h2o_adsorption")
BASE_DIR_H_OH = Path("../04_h2o_dissociation")
BASE_DIR_BADER = Path("../02_electronic_features")

OUTPUT_CSV = Path("heo_h2o_site_features.csv")
N_HEO_LIST = [5, 6, 7, 8]
INDEX_RANGE = range(1, 151)

ELEMENT_ORDER = ["Fe", "Ti", "V", "Cr", "Nb", "Mo", "W", "Cu", "Al", "Mn"]
METAL_ELEMENTS = set(ELEMENT_ORDER)

# Group valence electron counts for candidate metals
VALENCE_ELECTRONS = {
    "Fe": 8,
    "Ti": 4,
    "V": 5,
    "Cr": 6,
    "Nb": 5,
    "Mo": 6,
    "W": 6,
    "Cu": 11,
    "Al": 3,
    "Mn": 7,
}


@dataclass
class Stats:
    total_folders: int = 0
    success_rows: int = 0
    missing_h2o_vasprun: int = 0
    missing_h_oh_vasprun: int = 0
    missing_bader_files: int = 0
    h2o_parse_failures: int = 0
    h_oh_parse_failures: int = 0
    bader_parse_failures: int = 0
    site_identify_failures: int = 0
    oxidation_state_failures: int = 0


def parse_acf_charges(acf_path: Path) -> List[float]:
    """Parse Bader charges from ACF.dat, skipping header/footer lines."""
    charges: List[float] = []
    with acf_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#") or line.startswith("-"):
                continue
            parts = line.split()
            if len(parts) < 5 or not parts[0].isdigit():
                continue
            try:
                charges.append(float(parts[4]))
            except ValueError:
                continue
    return charges


def read_vasprun_energy(vasprun_path: Path) -> Dict[str, float]:
    vasprun = Vasprun(
        str(vasprun_path),
        parse_dos=False,
        parse_eigen=False,
        parse_potcar_file=False,
        exception_on_bad_xml=False,
    )
    return {
        "energy_eV": float(vasprun.final_energy),
        "electronic_converged": bool(vasprun.converged_electronic),
        "ionic_converged": bool(vasprun.converged_ionic),
        "fully_converged": bool(vasprun.converged),
    }


def read_vasprun_structure(vasprun_path: Path):
    vasprun = Vasprun(
        str(vasprun_path),
        parse_dos=False,
        parse_eigen=False,
        parse_potcar_file=False,
        exception_on_bad_xml=False,
    )
    return vasprun.final_structure


def get_adsorbate_indices(h2o_structure, slab_atom_count: int) -> List[int]:
    """Assume adsorbate atoms are appended after the 72 slab atoms."""
    if len(h2o_structure) <= slab_atom_count:
        raise ValueError(
            f"H2O structure atom count ({len(h2o_structure)}) <= slab atom count ({slab_atom_count})"
        )
    return list(range(slab_atom_count, len(h2o_structure)))


def identify_h2o_oxygen_index(h2o_structure, adsorbate_indices: List[int]) -> int:
    """Identify the oxygen atom belonging to adsorbed H2O."""
    o_indices = [idx for idx in adsorbate_indices if h2o_structure[idx].specie.symbol == "O"]
    h_indices = [idx for idx in adsorbate_indices if h2o_structure[idx].specie.symbol == "H"]

    if not o_indices:
        raise ValueError("No adsorbate O atom found in appended atoms")
    if len(o_indices) == 1 or not h_indices:
        return o_indices[0]

    best_o = o_indices[0]
    best_score = float("inf")
    for o_idx in o_indices:
        o_site = h2o_structure[o_idx]
        dists = sorted(o_site.distance(h2o_structure[h_idx]) for h_idx in h_indices)
        score = sum(dists[:2]) if len(dists) >= 2 else dists[0]
        if score < best_score:
            best_score = score
            best_o = o_idx
    return best_o


def find_nearest_surface_metal_index(h2o_structure, slab_atom_count: int, o_index: int) -> Tuple[int, str, float]:
    """Find the nearest slab metal atom to the adsorbed H2O oxygen."""
    o_site = h2o_structure[o_index]
    nearest_idx: Optional[int] = None
    nearest_symbol: Optional[str] = None
    nearest_dist = float("inf")

    for idx in range(slab_atom_count):
        symbol = h2o_structure[idx].specie.symbol
        if symbol not in METAL_ELEMENTS:
            continue
        dist = o_site.distance(h2o_structure[idx])
        if dist < nearest_dist:
            nearest_dist = dist
            nearest_idx = idx
            nearest_symbol = symbol

    if nearest_idx is None or nearest_symbol is None:
        raise ValueError("No slab metal atom found near adsorbed H2O oxygen")

    return nearest_idx, nearest_symbol, float(nearest_dist)


def build_one_hot(symbol: str) -> Dict[str, int]:
    return {f"site_{el}": int(el == symbol) for el in ELEMENT_ORDER}


def get_site_bader_charge(acf_path: Path, slab_structure, site_index: int) -> float:
    charges = parse_acf_charges(acf_path)
    if len(charges) != len(slab_structure):
        raise ValueError(
            f"ACF atom count ({len(charges)}) != slab atom count ({len(slab_structure)})"
        )
    return float(charges[site_index])


def get_site_oxidation_state(slab_structure, site_index: int) -> float:
    """Estimate oxidation state of the active surface metal site via BVAnalyzer."""
    bva = BVAnalyzer()
    oxi_structure = bva.get_oxi_state_decorated_structure(slab_structure)
    specie = oxi_structure[site_index].specie
    oxi = getattr(specie, "oxi_state", None)
    if oxi is None:
        raise ValueError("Failed to obtain oxidation state from BVAnalyzer")
    return float(oxi)


def process_folder(folder_name: str, n_heo: int, index: int, stats: Stats) -> Dict[str, float]:
    row: Dict[str, float] = {
        "folder": folder_name,
        "n_heo": n_heo,
        "index": index,
        "E_H2O_eV": np.nan,
        "E_H_plus_OH_eV": np.nan,
        "deltaE_diss_eV": np.nan,
        "H2O_electronic_converged": np.nan,
        "H2O_ionic_converged": np.nan,
        "H2O_fully_converged": np.nan,
        "H_plus_OH_electronic_converged": np.nan,
        "H_plus_OH_ionic_converged": np.nan,
        "H_plus_OH_fully_converged": np.nan,
        "site_metal_symbol": None,
        "site_metal_index": np.nan,
        "site_metal_distance_to_h2o_O": np.nan,
        "site_oxidation_state": np.nan,
        "site_valence_electrons": np.nan,
        "site_bader_charge": np.nan,
    }
    row.update({f"site_{el}": 0 for el in ELEMENT_ORDER})

    h2o_folder = BASE_DIR_H2O / folder_name
    h_oh_folder = BASE_DIR_H_OH / folder_name
    bader_folder = BASE_DIR_BADER / folder_name

    h2o_vasprun = h2o_folder / "vasprun.xml"
    h_oh_vasprun = h_oh_folder / "vasprun.xml"
    bader_vasprun = bader_folder / "vasprun.xml"
    acf_path = bader_folder / "ACF.dat"

    # 1) Read *H2O and *H + *OH energies
    h2o_ok = False
    h_oh_ok = False

    if not h2o_vasprun.exists():
        stats.missing_h2o_vasprun += 1
        print(f"[WARNING] Missing H2O vasprun.xml: {h2o_vasprun}")
    else:
        try:
            h2o_info = read_vasprun_energy(h2o_vasprun)
            row["E_H2O_eV"] = h2o_info["energy_eV"]
            row["H2O_electronic_converged"] = h2o_info["electronic_converged"]
            row["H2O_ionic_converged"] = h2o_info["ionic_converged"]
            row["H2O_fully_converged"] = h2o_info["fully_converged"]
            h2o_ok = True
        except Exception as exc:
            stats.h2o_parse_failures += 1
            print(f"[WARNING] Failed to parse H2O vasprun.xml in {h2o_folder}: {exc}")

    if not h_oh_vasprun.exists():
        stats.missing_h_oh_vasprun += 1
        print(f"[WARNING] Missing H+OH vasprun.xml: {h_oh_vasprun}")
    else:
        try:
            h_oh_info = read_vasprun_energy(h_oh_vasprun)
            row["E_H_plus_OH_eV"] = h_oh_info["energy_eV"]
            row["H_plus_OH_electronic_converged"] = h_oh_info["electronic_converged"]
            row["H_plus_OH_ionic_converged"] = h_oh_info["ionic_converged"]
            row["H_plus_OH_fully_converged"] = h_oh_info["fully_converged"]
            h_oh_ok = True
        except Exception as exc:
            stats.h_oh_parse_failures += 1
            print(f"[WARNING] Failed to parse H+OH vasprun.xml in {h_oh_folder}: {exc}")

    if h2o_ok and h_oh_ok:
        row["deltaE_diss_eV"] = row["E_H_plus_OH_eV"] - row["E_H2O_eV"]

    # 2) Load relaxed clean slab structure and Bader ACF.dat
    if not bader_vasprun.exists() or not acf_path.exists():
        stats.missing_bader_files += 1
        print(f"[WARNING] Missing Bader file(s): {bader_folder}")
        return row

    try:
        slab_structure = read_vasprun_structure(bader_vasprun)
    except Exception as exc:
        stats.bader_parse_failures += 1
        print(f"[WARNING] Failed to parse slab vasprun.xml in {bader_folder}: {exc}")
        return row

    # 3) Identify adsorbed H2O oxygen and nearest surface metal atom
    if not h2o_ok:
        return row

    try:
        h2o_structure = read_vasprun_structure(h2o_vasprun)
        slab_atom_count = len(slab_structure)
        adsorbate_indices = get_adsorbate_indices(h2o_structure, slab_atom_count)
        h2o_o_index = identify_h2o_oxygen_index(h2o_structure, adsorbate_indices)
        site_index, site_symbol, site_dist = find_nearest_surface_metal_index(
            h2o_structure, slab_atom_count, h2o_o_index
        )

        row["site_metal_symbol"] = site_symbol
        row["site_metal_index"] = int(site_index)
        row["site_metal_distance_to_h2o_O"] = site_dist
        row.update(build_one_hot(site_symbol))
        row["site_valence_electrons"] = float(VALENCE_ELECTRONS[site_symbol])
    except Exception as exc:
        stats.site_identify_failures += 1
        print(f"[WARNING] Failed to identify adsorption site in {h2o_folder}: {exc}")
        return row

    # 4) Active-site Bader charge
    try:
        row["site_bader_charge"] = get_site_bader_charge(acf_path, slab_structure, int(row["site_metal_index"]))
    except Exception as exc:
        stats.bader_parse_failures += 1
        print(f"[WARNING] Failed to get site Bader charge in {bader_folder}: {exc}")

    # 5) Active-site oxidation state
    try:
        row["site_oxidation_state"] = get_site_oxidation_state(slab_structure, int(row["site_metal_index"]))
    except Exception as exc:
        stats.oxidation_state_failures += 1
        print(f"[WARNING] Failed to get site oxidation state in {bader_folder}: {exc}")

    stats.success_rows += 1
    return row


def main() -> None:
    stats = Stats()
    rows: List[Dict[str, float]] = []

    for n_heo in N_HEO_LIST:
        for index in INDEX_RANGE:
            folder_name = f"{n_heo}HEO-{index}"
            stats.total_folders += 1
            rows.append(process_folder(folder_name, n_heo, index, stats))

    columns = [
        "folder",
        "n_heo",
        "index",
        "E_H2O_eV",
        "E_H_plus_OH_eV",
        "deltaE_diss_eV",
        "H2O_electronic_converged",
        "H2O_ionic_converged",
        "H2O_fully_converged",
        "H_plus_OH_electronic_converged",
        "H_plus_OH_ionic_converged",
        "H_plus_OH_fully_converged",
        "site_metal_symbol",
        "site_metal_index",
        "site_metal_distance_to_h2o_O",
        *[f"site_{el}" for el in ELEMENT_ORDER],
        "site_oxidation_state",
        "site_valence_electrons",
        "site_bader_charge",
    ]

    df = pd.DataFrame(rows)[columns]
    df.to_csv(OUTPUT_CSV, index=False)

    print("\n========== Summary ==========")
    print(f"Total folders checked: {stats.total_folders}")
    print(f"Successfully extracted rows: {stats.success_rows}")
    print(f"Missing H2O vasprun.xml: {stats.missing_h2o_vasprun}")
    print(f"Missing H+OH vasprun.xml: {stats.missing_h_oh_vasprun}")
    print(f"Missing Bader file(s): {stats.missing_bader_files}")
    print(f"H2O parse failures: {stats.h2o_parse_failures}")
    print(f"H+OH parse failures: {stats.h_oh_parse_failures}")
    print(f"Bader parse failures: {stats.bader_parse_failures}")
    print(f"Site identify failures: {stats.site_identify_failures}")
    print(f"Oxidation state failures: {stats.oxidation_state_failures}")
    print(f"Output CSV: {OUTPUT_CSV.resolve()}")


if __name__ == "__main__":
    main()
