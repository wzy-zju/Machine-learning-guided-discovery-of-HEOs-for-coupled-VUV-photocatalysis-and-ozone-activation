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
PROJECT_ROOT = Path(".")

# Directory containing relaxed *O3 calculations: E(*O3)
BASE_DIR_O3 = PROJECT_ROOT / "05_o3_adsorption"
# Directory containing relaxed *O calculations: E(*O)
BASE_DIR_O = PROJECT_ROOT / "06_o_adsorption"
# Directory containing gas-phase O2 calculation: E(O2,g)
BASE_DIR_O2 = PROJECT_ROOT / "07_gas_phase_o2"

OUTPUT_CSV = Path("heo_o3_deltaG_energy.csv")
N_HEO_LIST = [5, 6, 7, 8]
INDEX_RANGE = range(1, 151)

# Descriptor definition (electronic-energy proxy for high-throughput screening):
# deltaG_*O3 ≈ E(O2,g) + E(*O) - E(*O3) (in eV)


@dataclass
class Stats:
    total_folders: int = 0
    success_pairs: int = 0
    missing_o3_vasprun: int = 0
    missing_o_vasprun: int = 0
    o3_parse_failures: int = 0
    o_parse_failures: int = 0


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


def resolve_o2_vasprun(base_dir: Path) -> Path:
    """Resolve vasprun.xml for gas-phase O2."""
    direct = base_dir / "vasprun.xml"
    if direct.exists():
        return direct

    matches = sorted(base_dir.rglob("vasprun.xml"))
    if matches:
        return matches[0]

    raise FileNotFoundError(f"No vasprun.xml found under: {base_dir}")


def process_pair(
    folder_name: str,
    n_heo: int,
    index: int,
    e_o2: float,
    o2_info: Dict[str, float],
    stats: Stats,
) -> Dict[str, float]:
    row: Dict[str, float] = {
        "folder": folder_name,
        "n_heo": n_heo,
        "index": index,
        "E_O2_free_eV": e_o2,
        "E_O_ads_eV": np.nan,
        "E_O3_ads_eV": np.nan,
        "deltaG_O3_eV": np.nan,
        "O2_electronic_converged": o2_info["electronic_converged"],
        "O2_ionic_converged": o2_info["ionic_converged"],
        "O2_fully_converged": o2_info["fully_converged"],
        "O_ads_electronic_converged": np.nan,
        "O_ads_ionic_converged": np.nan,
        "O_ads_fully_converged": np.nan,
        "O3_ads_electronic_converged": np.nan,
        "O3_ads_ionic_converged": np.nan,
        "O3_ads_fully_converged": np.nan,
    }

    o_folder = BASE_DIR_O / folder_name
    o3_folder = BASE_DIR_O3 / folder_name

    o_vasprun = o_folder / "vasprun.xml"
    o3_vasprun = o3_folder / "vasprun.xml"

    o_ok = False
    o3_ok = False

    if not o_vasprun.exists():
        stats.missing_o_vasprun += 1
        print(f"[WARNING] Missing O adsorption vasprun.xml: {o_vasprun}")
    else:
        try:
            o_info = read_final_energy(o_vasprun)
            row["E_O_ads_eV"] = o_info["energy_eV"]
            row["O_ads_electronic_converged"] = o_info["electronic_converged"]
            row["O_ads_ionic_converged"] = o_info["ionic_converged"]
            row["O_ads_fully_converged"] = o_info["fully_converged"]
            o_ok = True
        except Exception as exc:
            stats.o_parse_failures += 1
            print(f"[WARNING] Failed to parse O adsorption vasprun.xml in {o_folder}: {exc}")

    if not o3_vasprun.exists():
        stats.missing_o3_vasprun += 1
        print(f"[WARNING] Missing O3 adsorption vasprun.xml: {o3_vasprun}")
    else:
        try:
            o3_info = read_final_energy(o3_vasprun)
            row["E_O3_ads_eV"] = o3_info["energy_eV"]
            row["O3_ads_electronic_converged"] = o3_info["electronic_converged"]
            row["O3_ads_ionic_converged"] = o3_info["ionic_converged"]
            row["O3_ads_fully_converged"] = o3_info["fully_converged"]
            o3_ok = True
        except Exception as exc:
            stats.o3_parse_failures += 1
            print(f"[WARNING] Failed to parse O3 adsorption vasprun.xml in {o3_folder}: {exc}")

    if o_ok and o3_ok:
        row["deltaG_O3_eV"] = row["E_O2_free_eV"] + row["E_O_ads_eV"] - row["E_O3_ads_eV"]
        stats.success_pairs += 1

    return row


def main() -> None:
    print(f"[INFO] Reading gas-phase O2 energy from: {BASE_DIR_O2}")
    o2_vasprun = resolve_o2_vasprun(BASE_DIR_O2)
    o2_info = read_final_energy(o2_vasprun)
    e_o2 = o2_info["energy_eV"]
    print(f"[INFO] O2 vasprun.xml: {o2_vasprun}")
    print(f"[INFO] E(O2) = {e_o2:.8f} eV")

    stats = Stats()
    rows: List[Dict[str, float]] = []

    for n_heo in N_HEO_LIST:
        for index in INDEX_RANGE:
            folder_name = f"{n_heo}HEO-{index}"
            stats.total_folders += 1
            rows.append(process_pair(folder_name, n_heo, index, e_o2, o2_info, stats))

    columns = [
        "folder",
        "n_heo",
        "index",
        "E_O2_free_eV",
        "E_O_ads_eV",
        "E_O3_ads_eV",
        "deltaG_O3_eV",
        "O2_electronic_converged",
        "O2_ionic_converged",
        "O2_fully_converged",
        "O_ads_electronic_converged",
        "O_ads_ionic_converged",
        "O_ads_fully_converged",
        "O3_ads_electronic_converged",
        "O3_ads_ionic_converged",
        "O3_ads_fully_converged",
    ]

    df = pd.DataFrame(rows)[columns]
    df.to_csv(OUTPUT_CSV, index=False)

    print("\n========== Summary ==========")
    print(f"Total folders checked: {stats.total_folders}")
    print(f"Successfully paired folders: {stats.success_pairs}")
    print(f"Missing O adsorption vasprun.xml: {stats.missing_o_vasprun}")
    print(f"Missing O3 adsorption vasprun.xml: {stats.missing_o3_vasprun}")
    print(f"O adsorption parse failures: {stats.o_parse_failures}")
    print(f"O3 adsorption parse failures: {stats.o3_parse_failures}")
    print(f"Output CSV: {OUTPUT_CSV.resolve()}")


if __name__ == "__main__":
    main()
