from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from pymatgen.electronic_structure.core import OrbitalType
from pymatgen.io.vasp.outputs import Vasprun


# =====================
# Global configuration
# =====================
BASE_DIR = Path("./static_bader_dos_runs")
OUTPUT_CSV = Path("heo_features.csv")
ELEMENT_ORDER = ["Fe", "Ti", "V", "Cr", "Nb", "Mo", "W", "Cu", "Al", "Mn"]
METAL_ELEMENTS = set(ELEMENT_ORDER)
DZ_THRESHOLD = 1.5


@dataclass
class Stats:
    total_folders: int = 0
    success_folders: int = 0
    missing_required_files: int = 0
    band_gap_failures: int = 0
    d_band_failures: int = 0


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


def compute_bader_features(acf_path: Path, vasprun: Vasprun) -> Dict[str, float]:
    """Compute element-averaged Bader charge for each metal in ELEMENT_ORDER."""
    result = {f"bader_{el}": 0.0 for el in ELEMENT_ORDER}
    charges = parse_acf_charges(acf_path)
    structure = vasprun.final_structure

    if len(charges) != len(structure):
        raise ValueError(
            f"ACF atom count ({len(charges)}) != structure atom count ({len(structure)})"
        )

    accum: Dict[str, List[float]] = {el: [] for el in ELEMENT_ORDER}
    for site, charge in zip(structure, charges):
        element = site.specie.symbol
        if element in accum:
            accum[element].append(charge)

    for element in ELEMENT_ORDER:
        if accum[element]:
            result[f"bader_{element}"] = float(np.mean(accum[element]))

    return result


def compute_band_gap(vasprun: Vasprun) -> float:
    """Extract eigenvalue band gap from vasprun.xml."""
    return float(vasprun.eigenvalue_band_properties[0])


def compute_surface_avg_dband(vasprun: Vasprun, dz_threshold: float) -> float:
    """Compute average d-band center of surface metal atoms within dz_threshold of topmost metal."""
    complete_dos = vasprun.complete_dos
    structure = vasprun.final_structure

    metal_indices = [
        idx for idx, site in enumerate(structure) if site.specie.symbol in METAL_ELEMENTS
    ]
    if not metal_indices:
        raise ValueError("No metal atoms found in structure")

    z_coords = np.array([structure[idx].coords[2] for idx in metal_indices])
    z_max = float(np.max(z_coords))
    surface_indices = [
        idx for idx in metal_indices if (z_max - structure[idx].coords[2]) <= dz_threshold
    ]
    if not surface_indices:
        raise ValueError("No surface metal atoms selected")

    energies = complete_dos.energies
    site_centers: List[float] = []

    for idx in surface_indices:
        site = structure[idx]
        spd_dos = complete_dos.get_site_spd_dos(site)
        d_dos = spd_dos.get(OrbitalType.d)
        if d_dos is None:
            continue

        density = np.zeros_like(energies)
        for values in d_dos.densities.values():
            density += values

        denominator = np.trapz(density, energies)
        if abs(denominator) < 1e-12:
            continue
        numerator = np.trapz(energies * density, energies)
        site_centers.append(float(numerator / denominator))

    if not site_centers:
        raise ValueError("No valid d-band center from selected surface atoms")

    return float(np.mean(site_centers))


def process_folder(folder: Path, n_heo: int, index: int, stats: Stats) -> Dict[str, float]:
    row: Dict[str, float] = {
        "folder": folder.name,
        "n_heo": n_heo,
        "index": index,
        "band_gap": np.nan,
        "surface_avg_dband": np.nan,
    }
    for element in ELEMENT_ORDER:
        row[f"bader_{element}"] = np.nan

    acf_path = folder / "ACF.dat"
    vasprun_path = folder / "vasprun.xml"

    if not acf_path.exists() or not vasprun_path.exists():
        stats.missing_required_files += 1
        print(f"[WARNING] Missing required file(s): {folder}")
        return row

    try:
        vasprun = Vasprun(
            str(vasprun_path),
            parse_dos=True,
            parse_potcar_file=False,
            exception_on_bad_xml=False,
        )
    except Exception as exc:
        stats.missing_required_files += 1
        print(f"[WARNING] Failed to parse vasprun.xml in {folder}: {exc}")
        return row

    try:
        row.update(compute_bader_features(acf_path, vasprun))
    except Exception as exc:
        print(f"[WARNING] Bader extraction failed in {folder}: {exc}")

    try:
        row["band_gap"] = compute_band_gap(vasprun)
    except Exception as exc:
        stats.band_gap_failures += 1
        print(f"[WARNING] Band gap extraction failed in {folder}: {exc}")

    try:
        row["surface_avg_dband"] = compute_surface_avg_dband(vasprun, DZ_THRESHOLD)
    except Exception as exc:
        stats.d_band_failures += 1
        print(f"[WARNING] d-band center extraction failed in {folder}: {exc}")

    stats.success_folders += 1
    return row


def main() -> None:
    stats = Stats()
    rows: List[Dict[str, float]] = []

    for n_heo in [5, 6, 7, 8]:
        for index in range(1, 151):
            folder = BASE_DIR / f"{n_heo}HEO-{index}"
            stats.total_folders += 1
            rows.append(process_folder(folder, n_heo, index, stats))

    columns = (
        ["folder", "n_heo", "index"]
        + [f"bader_{el}" for el in ELEMENT_ORDER]
        + ["band_gap", "surface_avg_dband"]
    )
    df = pd.DataFrame(rows)[columns]
    df.to_csv(OUTPUT_CSV, index=False)

    print("\n========== Summary ==========")
    print(f"Total folders checked: {stats.total_folders}")
    print(f"Successfully processed: {stats.success_folders}")
    print(f"Missing files: {stats.missing_required_files}")
    print(f"Band gap failures: {stats.band_gap_failures}")
    print(f"d-band center failures: {stats.d_band_failures}")
    print(f"Output CSV: {OUTPUT_CSV.resolve()}")


if __name__ == "__main__":
    main()
