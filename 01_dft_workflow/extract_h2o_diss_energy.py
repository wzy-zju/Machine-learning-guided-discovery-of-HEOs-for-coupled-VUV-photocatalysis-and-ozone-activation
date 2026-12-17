from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from pymatgen.io.vasp.outputs import Vasprun


# =====================
# Global configuration
# =====================
# Directory containing relaxed *H2O calculations: E(*H2O)
BASE_DIR_H2O = Path("./03_h2o_adsorption")
# Directory containing relaxed *H + *OH calculations: E(*H + *OH)
BASE_DIR_H_OH = Path("./04_h2o_dissociation")

OUTPUT_CSV = Path("heo_h2o_diss_energy.csv")
N_HEO_LIST = [5, 6, 7, 8]
INDEX_RANGE = range(1, 151)

# Descriptor definition:
# deltaE_H2O = E(*H + *OH) - E(*H2O) (in eV)


@dataclass
class Stats:
    total_folders: int = 0
    success_pairs: int = 0
    missing_h2o_vasprun: int = 0
    missing_h_oh_vasprun: int = 0
    h2o_parse_failures: int = 0
    h_oh_parse_failures: int = 0


def read_final_energy(vasprun_path: Path) -> Dict[str, float]:
    """Read final total energy and convergence flags from vasprun.xml."""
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


def process_pair(folder_name: str, n_heo: int, index: int, stats: Stats) -> Dict[str, float]:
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
    }

    h2o_folder = BASE_DIR_H2O / folder_name
    h_oh_folder = BASE_DIR_H_OH / folder_name

    h2o_vasprun = h2o_folder / "vasprun.xml"
    h_oh_vasprun = h_oh_folder / "vasprun.xml"

    h2o_ok = False
    h_oh_ok = False

    if not h2o_vasprun.exists():
        stats.missing_h2o_vasprun += 1
        print(f"[WARNING] Missing H2O vasprun.xml: {h2o_vasprun}")
    else:
        try:
            h2o_info = read_final_energy(h2o_vasprun)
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
            h_oh_info = read_final_energy(h_oh_vasprun)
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
        stats.success_pairs += 1

    return row


def main() -> None:
    stats = Stats()
    rows: List[Dict[str, float]] = []

    for n_heo in N_HEO_LIST:
        for index in INDEX_RANGE:
            folder_name = f"{n_heo}HEO-{index}"
            stats.total_folders += 1
            rows.append(process_pair(folder_name, n_heo, index, stats))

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
    ]

    df = pd.DataFrame(rows)[columns]
    df.to_csv(OUTPUT_CSV, index=False)

    print("\n========== Summary ==========")
    print(f"Total folders checked: {stats.total_folders}")
    print(f"Successfully paired folders: {stats.success_pairs}")
    print(f"Missing H2O vasprun.xml: {stats.missing_h2o_vasprun}")
    print(f"Missing H+OH vasprun.xml: {stats.missing_h_oh_vasprun}")
    print(f"H2O parse failures: {stats.h2o_parse_failures}")
    print(f"H+OH parse failures: {stats.h_oh_parse_failures}")
    print(f"Output CSV: {OUTPUT_CSV.resolve()}")


if __name__ == "__main__":
    main()
