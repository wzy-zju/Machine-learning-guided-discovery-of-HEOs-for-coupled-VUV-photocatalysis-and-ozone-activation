import math
import random
import shutil
from pathlib import Path

import numpy as np


# ====== Configurable parameters ======
ROOT_DIR = Path(".")
TARGET_PREFIXES = ["5HEO", "6HEO", "7HEO", "8HEO"]
METAL_ELEMENTS = {"Ti", "V", "Cr", "Nb", "Mo", "W", "Cu", "Al", "Fe", "Mn"}

# Fixed slab atom range (1-based indices for the 72-atom pre-relaxed slab)
FIXED_ATOM_START = 1
FIXED_ATOM_END = 72

# Surface layer tolerance (Angstrom)
SURFACE_LAYER_TOL = 1.5

# Initial H2O geometry parameters
M_H_DISTANCE = 1.85
O_H_BOND = 0.98
HOH_ANGLE_DEG = 104.5

# Overlap avoidance parameters
MIN_DISTANCE_TO_SLAB = 1.0
MAX_PLACE_ATTEMPTS = 30


def parse_poscar(path: Path):
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    if len(lines) < 8:
        raise ValueError(f"POSCAR file too short: {path}")

    title = lines[0].strip() if lines else "POSCAR"
    scale = float(lines[1].split()[0])
    lattice = np.array([[float(x) for x in lines[i].split()[:3]] for i in range(2, 5)], dtype=float)
    lattice *= scale

    symbols = lines[5].split()
    counts = [int(x) for x in lines[6].split()]
    idx = 7

    selective = False
    if idx < len(lines) and lines[idx].strip().lower().startswith("s"):
        selective = True
        idx += 1

    if idx >= len(lines):
        raise ValueError(f"Missing coordinate mode line: {path}")

    is_direct = lines[idx].strip().lower().startswith("d")
    idx += 1

    natoms = sum(counts)
    atom_lines = lines[idx: idx + natoms]
    if len(atom_lines) < natoms:
        raise ValueError(f"Insufficient coordinate lines: {path}")

    frac = []
    flags = []
    for line in atom_lines:
        tokens = line.split()
        if len(tokens) < 3:
            raise ValueError(f"Invalid coordinate line: {path}")
        xyz = np.array([float(tokens[0]), float(tokens[1]), float(tokens[2])], dtype=float)
        if is_direct:
            frac.append(xyz)
        else:
            frac.append(np.linalg.solve(lattice.T, xyz))

        if selective and len(tokens) >= 6:
            flags.append(tokens[3:6])
        else:
            flags.append(["T", "T", "T"])

    frac = np.array(frac, dtype=float)
    cart = frac @ lattice

    species = []
    for sym, cnt in zip(symbols, counts):
        species.extend([sym] * cnt)

    return {
        "title": title,
        "lattice": lattice,
        "symbols": symbols,
        "counts": counts,
        "species": species,
        "frac": frac,
        "cart": cart,
        "flags": flags,
    }


def write_poscar(path: Path, title: str, lattice: np.ndarray, species: list, cart: np.ndarray, flags: list):
    order = []
    for sp in species:
        if sp not in order:
            order.append(sp)

    grouped_indices = []
    for sp in order:
        grouped_indices.extend([i for i, s in enumerate(species) if s == sp])

    species_grouped = [species[i] for i in grouped_indices]
    cart_grouped = cart[grouped_indices]
    flags_grouped = [flags[i] for i in grouped_indices]

    frac = np.linalg.solve(lattice.T, cart_grouped.T).T
    frac = frac - np.floor(frac)

    count_map = {sp: 0 for sp in order}
    for sp in species_grouped:
        count_map[sp] += 1
    counts = [count_map[sp] for sp in order]

    out = [title, "1.0"]
    for vec in lattice:
        out.append(f"  {vec[0]:16.10f}  {vec[1]:16.10f}  {vec[2]:16.10f}")
    out.append("  " + "  ".join(order))
    out.append("  " + "  ".join(str(c) for c in counts))
    out.append("Selective dynamics")
    out.append("Direct")
    for xyz, flg in zip(frac, flags_grouped):
        out.append(
            f"  {xyz[0]:14.10f}  {xyz[1]:14.10f}  {xyz[2]:14.10f}   {flg[0]}   {flg[1]}   {flg[2]}"
        )

    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def fix_slab_flags(flags: list):
    total = len(flags)
    start = max(1, FIXED_ATOM_START)
    end = min(FIXED_ATOM_END, total)
    for i in range(start - 1, end):
        flags[i] = ["F", "F", "F"]


def find_surface_metal_indices(species: list, cart: np.ndarray):
    top_z = float(np.max(cart[:, 2]))
    surface_indices = [i for i, xyz in enumerate(cart) if (top_z - xyz[2]) <= SURFACE_LAYER_TOL]
    return [i for i in surface_indices if species[i] in METAL_ELEMENTS]


def random_unit_xy():
    theta = random.uniform(0.0, 2.0 * math.pi)
    return np.array([math.cos(theta), math.sin(theta), 0.0], dtype=float)


def build_vertical_h2o(site_xyz: np.ndarray):
    h1 = site_xyz + np.array([0.0, 0.0, M_H_DISTANCE], dtype=float)
    o = h1 + np.array([0.0, 0.0, O_H_BOND], dtype=float)

    angle = math.radians(HOH_ANGLE_DEG)
    u1 = np.array([0.0, 0.0, -1.0], dtype=float)
    e_perp = random_unit_xy()
    u2 = math.cos(angle) * u1 + math.sin(angle) * e_perp
    u2 = u2 / np.linalg.norm(u2)
    h2 = o + O_H_BOND * u2
    return np.vstack([o, h1, h2])


def min_distance(points_a: np.ndarray, points_b: np.ndarray):
    d = points_a[:, None, :] - points_b[None, :, :]
    return float(np.min(np.linalg.norm(d, axis=2)))


def place_h2o_on_site(site_xyz: np.ndarray, slab_cart: np.ndarray):
    for _ in range(MAX_PLACE_ATTEMPTS):
        trial_site = site_xyz.copy()
        trial_site[2] += random.uniform(-0.10, 0.15)
        h2o = build_vertical_h2o(trial_site)
        if min_distance(h2o, slab_cart) >= MIN_DISTANCE_TO_SLAB:
            return h2o
    return None


def process_one_folder(folder: Path):
    contcar = folder / "CONTCAR"
    poscar = folder / "POSCAR"

    if not contcar.exists():
        print(f"[Skip] {folder}: missing CONTCAR")
        return

    shutil.copy2(contcar, poscar)

    try:
        structure = parse_poscar(poscar)
    except Exception as exc:
        print(f"[Error] {folder}: failed to parse POSCAR -> {exc}")
        return

    species = structure["species"]
    cart = structure["cart"]
    flags = structure["flags"]

    fix_slab_flags(flags)

    surface_metal_indices = find_surface_metal_indices(species, cart)
    if not surface_metal_indices:
        print(f"[Skip] {folder}: no surface metal site detected")
        return

    site_idx = random.choice(surface_metal_indices)
    site_xyz = cart[site_idx]
    site_element = species[site_idx]

    h2o_cart = place_h2o_on_site(site_xyz, cart)
    if h2o_cart is None:
        print(f"[Skip] {folder}: failed to place H2O without overlap")
        return

    final_species = species + ["O", "H", "H"]
    final_cart = np.vstack([cart, h2o_cart])
    final_flags = flags + [["T", "T", "T"], ["T", "T", "T"], ["T", "T", "T"]]

    try:
        write_poscar(
            poscar,
            title="H2O_on_slab",
            lattice=structure["lattice"],
            species=final_species,
            cart=final_cart,
            flags=final_flags,
        )
        print(f"[Done] {folder}: site {site_element}(#{site_idx + 1}) -> POSCAR written")
    except Exception as exc:
        print(f"[Error] {folder}: failed to write POSCAR -> {exc}")


def iter_target_subfolders(root: Path):
    for prefix in TARGET_PREFIXES:
        class_dir = root / prefix
        if not class_dir.is_dir():
            print(f"[Info] Directory not found: {class_dir}")
            continue
        for sub in sorted(class_dir.iterdir()):
            if sub.is_dir() and sub.name.startswith(prefix + "-"):
                yield sub


def main():
    random.seed()
    folders = list(iter_target_subfolders(ROOT_DIR))
    if not folders:
        print("No target structure subfolders found.")
        return

    print(f"Total folders to process: {len(folders)}")
    for idx, folder in enumerate(folders, start=1):
        print(f"[{idx}/{len(folders)}] Processing: {folder}")
        process_one_folder(folder)

    print("All folders processed.")


if __name__ == "__main__":
    main()
