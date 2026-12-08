import math
import random
import shutil
from pathlib import Path

import numpy as np


# ====== Configurable parameters ======
ROOT_DIR = Path("./relaxed_h2o_slabs")
METAL_ELEMENTS = {"Ti", "V", "Cr", "Nb", "Mo", "W", "Cu", "Al", "Fe", "Mn"}

# Fixed slab atom range (1-based indices for the 72-atom pre-relaxed slab)
FIXED_ATOM_START = 1
FIXED_ATOM_END = 72

# 1-based line numbers of adsorbed H2O (1 O + 2 H) in relaxed CONTCAR
H2O_FILE_LINES_1BASED = [82, 83, 84]

# Surface oxygen search & bond geometry thresholds (Angstrom)
SURFACE_LAYER_TOL = 1.5
MAX_OH_BOND = 1.25
NEARBY_SURFACE_O_RADIUS = 4.0
NEW_OH_BOND = 0.98
MIN_H_COLLISION = 0.75
MAX_PLACE_ATTEMPTS = 50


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
    coord_start_line_1based = idx + 1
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
        "coord_start_line_1based": coord_start_line_1based,
        "natoms": natoms,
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


def normalize(vec: np.ndarray):
    norm = float(np.linalg.norm(vec))
    if norm < 1e-12:
        return None
    return vec / norm


def find_metal_indices(species: list):
    return [i for i, sp in enumerate(species) if sp in METAL_ELEMENTS]


def distance(a: np.ndarray, b: np.ndarray):
    return float(np.linalg.norm(a - b))


def map_h2o_lines_to_atom_indices(species: list, coord_start_line_1based: int, natoms: int):
    atom_indices = []
    for line_no in H2O_FILE_LINES_1BASED:
        atom_idx = line_no - coord_start_line_1based
        if atom_idx < 0 or atom_idx >= natoms:
            return None
        atom_indices.append(atom_idx)

    if len(set(atom_indices)) != 3:
        return None

    o_idx = None
    h_indices = []
    for i in atom_indices:
        if species[i] == "O":
            o_idx = i
        elif species[i] == "H":
            h_indices.append(i)

    if o_idx is None or len(h_indices) != 2:
        return None
    return {"o_idx": o_idx, "h_indices": h_indices}


def find_nearest_metal_to_o(cart: np.ndarray, metal_indices: list, o_idx: int):
    nearest_metal = None
    nearest_dist = 1e9
    for m_idx in metal_indices:
        d_om = distance(cart[o_idx], cart[m_idx])
        if d_om < nearest_dist:
            nearest_dist = d_om
            nearest_metal = m_idx
    return nearest_metal, nearest_dist


def pick_h_to_keep(o_idx: int, h_indices: list, metal_idx: int, cart: np.ndarray):
    h_dist_to_m = [(h_idx, distance(cart[h_idx], cart[metal_idx])) for h_idx in h_indices]
    h_keep = min(h_dist_to_m, key=lambda x: x[1])[0]
    h_move = [h for h in h_indices if h != h_keep][0]
    return h_keep, h_move


def collect_candidate_surface_oxygen(species: list, cart: np.ndarray, metal_idx: int, exclude_o_idx: int):
    oxygen_z = [cart[i][2] for i, sp in enumerate(species) if sp == "O" and i != exclude_o_idx]
    if not oxygen_z:
        return []
    top_z = float(max(oxygen_z))
    candidates = []

    for i, sp in enumerate(species):
        if sp != "O" or i == exclude_o_idx:
            continue
        if (top_z - cart[i][2]) > (SURFACE_LAYER_TOL + 1.0):
            continue
        d = distance(cart[i], cart[metal_idx])
        if d <= NEARBY_SURFACE_O_RADIUS:
            candidates.append((i, d))

    candidates.sort(key=lambda x: x[1])
    return [idx for idx, _ in candidates]


def random_unit_vector_with_upward_bias(base: np.ndarray):
    base_n = normalize(base)
    if base_n is None:
        base_n = np.array([0.0, 0.0, 1.0], dtype=float)

    if base_n[2] < 0.2:
        base_n = normalize(base_n + np.array([0.0, 0.0, 0.7], dtype=float))
        if base_n is None:
            base_n = np.array([0.0, 0.0, 1.0], dtype=float)

    phi = random.uniform(0.0, 2.0 * math.pi)
    tilt = random.uniform(0.0, math.radians(25.0))

    z_axis = base_n
    helper = np.array([1.0, 0.0, 0.0], dtype=float)
    if abs(float(np.dot(helper, z_axis))) > 0.95:
        helper = np.array([0.0, 1.0, 0.0], dtype=float)

    x_axis = normalize(np.cross(z_axis, helper))
    y_axis = normalize(np.cross(z_axis, x_axis))

    vec = (
        math.sin(tilt) * math.cos(phi) * x_axis
        + math.sin(tilt) * math.sin(phi) * y_axis
        + math.cos(tilt) * z_axis
    )
    return normalize(vec)


def can_place_h(cart: np.ndarray, h_idx: int, target_o_idx: int, trial_h: np.ndarray):
    for i in range(len(cart)):
        if i in (h_idx, target_o_idx):
            continue
        if distance(trial_h, cart[i]) < MIN_H_COLLISION:
            return False
    return True


def place_transferred_h(cart: np.ndarray, h_idx: int, target_o_idx: int, metal_idx: int):
    o_xyz = cart[target_o_idx]
    m_xyz = cart[metal_idx]
    base_dir = o_xyz - m_xyz

    for _ in range(MAX_PLACE_ATTEMPTS):
        direction = random_unit_vector_with_upward_bias(base_dir)
        if direction is None:
            continue
        trial_h = o_xyz + NEW_OH_BOND * direction
        if can_place_h(cart, h_idx, target_o_idx, trial_h):
            return trial_h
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

    metal_indices = find_metal_indices(species)
    if not metal_indices:
        print(f"[Skip] {folder}: no metal atoms found")
        return

    h2o_info = map_h2o_lines_to_atom_indices(
        species,
        structure["coord_start_line_1based"],
        structure["natoms"],
    )
    if h2o_info is None:
        print(f"[Skip] {folder}: lines 82-84 cannot be mapped to 1 O + 2 H")
        return

    o_idx = h2o_info["o_idx"]
    h_indices = h2o_info["h_indices"]
    metal_idx, _ = find_nearest_metal_to_o(cart, metal_indices, o_idx)
    if metal_idx is None:
        print(f"[Skip] {folder}: nearest metal site not found")
        return
    h_keep, h_move = pick_h_to_keep(o_idx, h_indices, metal_idx, cart)

    nearby_surface_o = collect_candidate_surface_oxygen(species, cart, metal_idx, o_idx)
    if not nearby_surface_o:
        print(f"[Skip] {folder}: no neighboring surface O found near metal site")
        return

    target_o_idx = random.choice(nearby_surface_o)
    new_h_xyz = place_transferred_h(cart, h_move, target_o_idx, metal_idx)
    if new_h_xyz is None:
        print(f"[Skip] {folder}: failed to place transferred H without collision")
        return

    cart[h_move] = new_h_xyz
    flags[h_keep] = ["T", "T", "T"]
    flags[h_move] = ["T", "T", "T"]

    try:
        write_poscar(
            poscar,
            title="H2O_dissociated_on_slab",
            lattice=structure["lattice"],
            species=species,
            cart=cart,
            flags=flags,
        )
        print(
            f"[Done] {folder}: O#{o_idx + 1}, keep H#{h_keep + 1}, transfer H#{h_move + 1} -> surface O#{target_o_idx + 1}"
        )
    except Exception as exc:
        print(f"[Error] {folder}: failed to write POSCAR -> {exc}")


def iter_target_subfolders(root: Path):
    if not root.is_dir():
        print(f"[Info] Directory not found: {root}")
        return
    for sub in sorted(root.iterdir()):
        if sub.is_dir():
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
