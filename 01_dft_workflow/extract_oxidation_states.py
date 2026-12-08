from pathlib import Path
import csv
import argparse
import re

from pymatgen.core import Structure
from pymatgen.analysis.bond_valence import BVAnalyzer


DEFAULT_BASE_DIR = Path(__file__).resolve().parent / "00_relaxed_slab_examples"
DEFAULT_OUTPUT_CSV = "oxidation_states.csv"

ELEMENT_ORDER = ["Fe", "Ti", "V", "Cr", "Nb", "Mo", "W", "Cu", "Al", "Mn"]


def get_structure(folder: Path) -> Structure:
    for name in ["CONTCAR", "contcar"]:
        file_path = folder / name
        if file_path.exists():
            return Structure.from_file(str(file_path))
    raise FileNotFoundError(f"CONTCAR not found in {folder}")


def guess_oxidation_states(structure: Structure):
    try:
        bv = BVAnalyzer()
        oxi_structure = bv.get_oxi_state_decorated_structure(structure)
        return oxi_structure, "BVAnalyzer"
    except Exception:
        pass

    try:
        copied = structure.copy()
        copied.add_oxidation_state_by_guess()
        return copied, "guess"
    except Exception:
        pass

    raise ValueError("Failed to determine oxidation states")


def extract_avg_oxi_by_element(oxi_structure: Structure):
    element_oxi = {element: [] for element in ELEMENT_ORDER}

    for site in oxi_structure:
        specie = site.specie
        element = specie.symbol
        if element in element_oxi:
            oxi = getattr(specie, "oxi_state", None)
            if oxi is not None:
                element_oxi[element].append(float(oxi))

    avg_dict = {}
    for element in ELEMENT_ORDER:
        if element_oxi[element]:
            avg_dict[element] = sum(element_oxi[element]) / len(element_oxi[element])
        else:
            avg_dict[element] = 0.0
    return avg_dict


def parse_args():
    parser = argparse.ArgumentParser(
        description="Batch extract element-averaged oxidation states from relaxed HEO slabs."
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=DEFAULT_BASE_DIR,
        help="Directory containing relaxed slab subfolders (default: ./00_relaxed_slab_examples)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / DEFAULT_OUTPUT_CSV,
        help="Output CSV path (default: ./oxidation_states.csv)",
    )
    return parser.parse_args()


def natural_key(path: Path):
    name = path.name
    match = re.match(r"^(.*?)-(\d+)$", name)
    if match:
        return (match.group(1), int(match.group(2)), name)
    return (name, -1, name)


def main():
    args = parse_args()
    base_dir = args.base_dir.resolve()
    output_csv = args.output.resolve()

    if not base_dir.exists() or not base_dir.is_dir():
        raise FileNotFoundError(f"Directory does not exist: {base_dir}")

    subfolders = sorted([path for path in base_dir.iterdir() if path.is_dir()], key=natural_key)
    if not subfolders:
        raise ValueError(f"No structure subfolders found in {base_dir}")

    rows = []
    total = len(subfolders)

    for index, folder in enumerate(subfolders, 1):
        folder_name = folder.name
        print(f"[{index}/{total}] Processing: {folder_name}")

        row = {"structure_id": folder_name, "method": "", "status": ""}
        for element in ELEMENT_ORDER:
            row[element] = 0.0

        try:
            structure = get_structure(folder)
            oxi_structure, method = guess_oxidation_states(structure)
            avg_dict = extract_avg_oxi_by_element(oxi_structure)

            row.update(avg_dict)
            row["method"] = method
            row["status"] = "success"
        except Exception as error:
            row["method"] = "failed"
            row["status"] = str(error)

        rows.append(row)

    fieldnames = ["structure_id"] + ELEMENT_ORDER + ["method", "status"]
    with open(output_csv, "w", newline="", encoding="utf-8") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nDone. Results saved to: {output_csv}")


if __name__ == "__main__":
    main()
