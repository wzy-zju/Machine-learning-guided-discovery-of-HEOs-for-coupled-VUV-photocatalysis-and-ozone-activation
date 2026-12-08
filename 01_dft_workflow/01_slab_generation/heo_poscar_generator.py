from __future__ import annotations

import csv
import math
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from pymatgen.core import Element, Structure
from pymatgen.io.vasp import Poscar


# =============================
# Global configuration
# =============================
TEMPLATE_PATH = "template_CONTCAR"
ROOT_DIR = "."
OUTPUT_MODE = "contcar"  # "contcar" to generate POSCARs, or "csv" to export composition ratios
COMPOSITION_CSV_NAME = "heo_composition_ratio.csv"
CSV_SOURCE_DIR = "../00_relaxed_slab_examples"  # Used only when OUTPUT_MODE == "csv"
NUM_STRUCTURES_PER_FOLDER = 150
RANDOM_SEED = 42
MAX_ATTEMPTS_PER_STRUCTURE = 5000

ELEMENT_POOL = ["Ti", "V", "Cr", "Nb", "Mo", "W", "Cu", "Al", "Fe", "Mn"]

TARGET_FOLDERS = {
    "5HEO": 5,
    "6HEO": 6,
    "7HEO": 7,
    "8HEO": 8,
}

COMPOSITION_ORDER = ["Fe", "Ti", "V", "Cr", "Nb", "Mo", "W", "Cu", "Al", "Mn"]


def resolve_template_path(root_dir: Path, template_name: str) -> Path:
    """Resolve template path and provide a fallback search by keyword CONTCAR."""
    direct_path = root_dir / template_name
    if direct_path.exists():
        return direct_path

    candidates = sorted(root_dir.glob("*CONTCAR*"))
    if len(candidates) == 1:
        print(f"[Info] TEMPLATE_PATH not found, fallback to: {candidates[0]}")
        return candidates[0]

    if len(candidates) > 1:
        names = ", ".join(str(p.name) for p in candidates)
        raise FileNotFoundError(
            f"Cannot uniquely determine template file. Found multiple candidates: {names}"
        )

    raise FileNotFoundError(
        f"Template file not found: {direct_path}. Please check TEMPLATE_PATH."
    )


def read_template_structure(template_file: Path):
    """Read POSCAR/CONTCAR template and return pymatgen Structure."""
    poscar = Poscar.from_file(str(template_file))
    return poscar.structure


def sort_elements_by_pool_order(elements: Sequence[str]) -> List[str]:
    """Sort element symbols by ELEMENT_POOL order for consistent POTCAR ordering."""
    order = {symbol: idx for idx, symbol in enumerate(ELEMENT_POOL)}
    return sorted(elements, key=lambda symbol: order[symbol])


def get_metal_and_oxygen_indices(structure) -> Tuple[List[int], List[int]]:
    """Identify metal and oxygen sites from the parent slab structure."""
    metal_indices: List[int] = []
    oxygen_indices: List[int] = []

    for idx, site in enumerate(structure.sites):
        if site.specie.symbol == "O":
            oxygen_indices.append(idx)
        else:
            metal_indices.append(idx)

    if not metal_indices:
        raise ValueError("No metal sites detected in template.")
    if not oxygen_indices:
        print("[Warn] No oxygen sites detected in template.")

    return metal_indices, oxygen_indices


def mixing_entropy_ratio(counts: Sequence[int]) -> float:
    """Return deltaS/R = -sum(x_i ln x_i), where x_i is the metal-site fraction."""
    total = sum(counts)
    fractions = [c / total for c in counts if c > 0]
    return -sum(x * math.log(x) for x in fractions)


def random_valid_counts(
    total_sites: int,
    n_elements: int,
    min_fraction: float = 0.05,
    max_fraction: float = 0.35,
    entropy_limit_ratio: float = 1.5,
    max_tries: int = 2000,
) -> List[int] | None:
    """Sample integer metal counts satisfying elemental fraction and entropy constraints."""
    min_count = math.ceil(min_fraction * total_sites)
    max_count = math.floor(max_fraction * total_sites)

    if min_count > max_count:
        return None
    if n_elements * min_count > total_sites or n_elements * max_count < total_sites:
        return None

    for _ in range(max_tries):
        counts = [min_count] * n_elements
        remain = total_sites - sum(counts)

        while remain > 0:
            available = [i for i, c in enumerate(counts) if c < max_count]
            if not available:
                break
            pick = random.choice(available)
            counts[pick] += 1
            remain -= 1

        if remain != 0:
            continue

        if mixing_entropy_ratio(counts) >= entropy_limit_ratio:
            return counts

    return None


def composition_signature(elements: Sequence[str], counts: Sequence[int]) -> Tuple[Tuple[str, int], ...]:
    """Create an order-independent signature for duplicate-composition checks."""
    return tuple(sorted(zip(elements, counts)))


def replace_metal_sites(
    template_structure,
    metal_indices: Sequence[int],
    selected_elements: Sequence[str],
    counts: Sequence[int],
):
    """Randomly substitute metal sites with selected elements according to counts."""
    if len(selected_elements) != len(counts):
        raise ValueError("selected_elements and counts length mismatch.")
    if sum(counts) != len(metal_indices):
        raise ValueError("Sum of counts must equal number of metal sites.")

    new_structure = template_structure.copy()
    shuffled_indices = list(metal_indices)
    random.shuffle(shuffled_indices)

    cursor = 0
    for element, count in zip(selected_elements, counts):
        for _ in range(count):
            site_idx = shuffled_indices[cursor]
            new_structure[site_idx] = Element(element)
            cursor += 1

    return new_structure


def reorder_structure_grouped_by_species(structure, species_order: Sequence[str]):
    """Reorder sites so coordinates are grouped by species order."""
    grouped_indices: List[int] = []
    for species_symbol in species_order:
        grouped_indices.extend(
            idx for idx, site in enumerate(structure.sites) if site.specie.symbol == species_symbol
        )

    if len(grouped_indices) != len(structure.sites):
        raise ValueError("Grouped index count mismatch when reordering structure.")

    species = [structure.sites[idx].specie for idx in grouped_indices]
    frac_coords = [structure.sites[idx].frac_coords for idx in grouped_indices]
    site_properties = {
        key: [values[idx] for idx in grouped_indices]
        for key, values in structure.site_properties.items()
    }

    return Structure(
        lattice=structure.lattice,
        species=species,
        coords=frac_coords,
        coords_are_cartesian=False,
        site_properties=site_properties,
    )


def write_poscar_clean(poscar: Poscar, out_path: Path, direct: bool = True) -> None:
    """Write VASP5 POSCAR without trailing element labels on coordinate lines."""
    text = poscar.get_str(direct=direct, vasp4_compatible=False)
    lines = text.splitlines()

    if len(lines) < 8:
        out_path.write_text(text + "\n", encoding="utf-8")
        return

    counts = [int(x) for x in lines[6].split()]
    total_sites = sum(counts)

    coord_header_idx = 7
    if lines[7].strip().lower().startswith("selective"):
        coord_header_idx = 8

    first_coord_idx = coord_header_idx + 1
    last_coord_idx = first_coord_idx + total_sites

    for idx in range(first_coord_idx, min(last_coord_idx, len(lines))):
        tokens = lines[idx].split()
        if not tokens:
            continue
        if tokens[-1].isalpha() and tokens[-1] not in {"T", "F", "t", "f"}:
            tokens = tokens[:-1]
        lines[idx] = " ".join(tokens)

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_structure_from_folder(folder: Path):
    for name in ["CONTCAR", "contcar", "POSCAR", "poscar"]:
        file_path = folder / name
        if file_path.exists():
            return Structure.from_file(str(file_path))
    raise FileNotFoundError(f"No CONTCAR/POSCAR found in {folder}")


def composition_row(structure_id: str, structure) -> Dict[str, float | str]:
    metal_symbols = [site.specie.symbol for site in structure.sites if site.specie.symbol != "O"]
    total_metal = len(metal_symbols)
    if total_metal == 0:
        raise ValueError("No metal sites found in structure")

    row: Dict[str, float | str] = {"structure_id": structure_id}
    for element in COMPOSITION_ORDER:
        row[element] = metal_symbols.count(element) / total_metal
    return row


def export_composition_csv(root_dir: Path) -> None:
    rows: List[Dict[str, float | str]] = []
    collected = 0

    for folder_name in TARGET_FOLDERS:
        folder_path = root_dir / folder_name
        if folder_path.exists() and folder_path.is_dir():
            subfolders = [path for path in folder_path.iterdir() if path.is_dir()]
        else:
            subfolders = [
                path
                for path in root_dir.iterdir()
                if path.is_dir() and path.name.startswith(f"{folder_name}-")
            ]

        if not subfolders:
            print(f"[Warn] Folder not found, skipping: {folder_path}")
            continue

        subfolders = sorted(
            subfolders,
            key=lambda p: int(p.name.split("-")[-1]) if "-" in p.name and p.name.split("-")[-1].isdigit() else p.name,
        )

        for subfolder in subfolders:
            structure_id = subfolder.name
            try:
                structure = read_structure_from_folder(subfolder)
                rows.append(composition_row(structure_id, structure))
                collected += 1
            except Exception as error:
                print(f"[Warn] Skip {structure_id}: {error}")

    output_path = root_dir / COMPOSITION_CSV_NAME
    fieldnames = ["structure_id"] + COMPOSITION_ORDER
    with open(output_path, "w", newline="", encoding="utf-8") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[Info] Total structures exported: {collected}")
    print(f"[Done] Composition CSV saved: {output_path}")


def generate_for_folder(
    root_dir: Path,
    folder_name: str,
    n_elements: int,
    template_structure,
    metal_indices: Sequence[int],
    num_structures: int,
):
    """Generate unique HEO POSCAR files for one n-component group."""
    folder_path = root_dir / folder_name
    folder_path.mkdir(parents=True, exist_ok=True)

    total_metal_sites = len(metal_indices)
    seen_signatures = set()

    print("=" * 80)
    print(f"[Start] Generating {folder_name} ({n_elements} metal components)")

    for struct_idx in range(1, num_structures + 1):
        success = False
        for attempt in range(1, MAX_ATTEMPTS_PER_STRUCTURE + 1):
            selected = sort_elements_by_pool_order(random.sample(ELEMENT_POOL, n_elements))
            counts = random_valid_counts(
                total_sites=total_metal_sites,
                n_elements=n_elements,
                min_fraction=0.05,
                max_fraction=0.35,
                entropy_limit_ratio=1.5,
                max_tries=200,
            )
            if counts is None:
                continue

            signature = composition_signature(selected, counts)
            if signature in seen_signatures:
                continue

            ds_over_r = mixing_entropy_ratio(counts)
            new_structure = replace_metal_sites(
                template_structure=template_structure,
                metal_indices=metal_indices,
                selected_elements=selected,
                counts=counts,
            )
            grouped_structure = reorder_structure_grouped_by_species(
                new_structure,
                list(selected) + ["O"],
            )

            subfolder = folder_path / f"{folder_name}-{struct_idx}"
            subfolder.mkdir(parents=True, exist_ok=True)
            out_path = subfolder / "POSCAR"

            write_poscar_clean(
                Poscar(grouped_structure, sort_structure=False, true_names=True),
                out_path,
                direct=True,
            )

            seen_signatures.add(signature)
            success = True
            print(f"[Pass] {folder_name}-{struct_idx}: elements={selected}, counts={counts}, dS/R={ds_over_r:.4f}")
            break

        if not success:
            raise RuntimeError(
                f"Failed to generate {folder_name}-{struct_idx} within {MAX_ATTEMPTS_PER_STRUCTURE} attempts."
            )


def main():
    root_dir = Path(ROOT_DIR).resolve()

    if OUTPUT_MODE.lower() == "csv":
        csv_source_dir = (Path(__file__).resolve().parent / CSV_SOURCE_DIR).resolve()
        export_composition_csv(csv_source_dir)
        return

    if OUTPUT_MODE.lower() != "contcar":
        raise ValueError("OUTPUT_MODE must be 'contcar' or 'csv'")

    random.seed(RANDOM_SEED)
    template_file = resolve_template_path(root_dir, TEMPLATE_PATH)
    template_structure = read_template_structure(template_file)
    metal_indices, oxygen_indices = get_metal_and_oxygen_indices(template_structure)

    print(f"[Template] total={len(template_structure.sites)}, metal={len(metal_indices)}, oxygen={len(oxygen_indices)}")

    for folder_name, n_elements in TARGET_FOLDERS.items():
        generate_for_folder(
            root_dir=root_dir,
            folder_name=folder_name,
            n_elements=n_elements,
            template_structure=template_structure,
            metal_indices=metal_indices,
            num_structures=NUM_STRUCTURES_PER_FOLDER,
        )

    print("[Done] All HEO slab POSCARs generated successfully.")


if __name__ == "__main__":
    main()
