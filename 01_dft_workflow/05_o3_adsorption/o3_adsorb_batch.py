import shutil
from pathlib import Path

import numpy as np


METAL_PRIORITY = ["Ti", "V", "Cr", "Nb", "Mo", "W", "Cu", "Al", "Fe", "Mn"]
TARGET_MODE = "parallel_center"
ADSORPTION_GAP = 2.2
SURFACE_LAYER_TOL = 2.0
O3_FILE = Path("O3") / "CONTCAR"


def parse_poscar(path: Path):
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    if len(lines) < 9:
        raise ValueError(f"POSCAR file too short: {path}")

    scale = float(lines[1].split()[0])
    lattice = np.array([[float(x) for x in lines[i].split()[:3]] for i in range(2, 5)], dtype=float)
    lattice *= scale

    symbols_line = lines[5].split()
    counts_line = lines[6].split()
    if not counts_line:
        raise ValueError(f"Failed to read species counts: {path}")

    try:
        counts = [int(x) for x in counts_line]
        symbols = symbols_line
        idx = 7
    except ValueError:
        symbols = [f"X{i + 1}" for i in range(len(symbols_line))]
        counts = [int(x) for x in symbols_line]
        idx = 6

    selective = False
    if lines[idx].strip().lower().startswith("s"):
        selective = True
        idx += 1

    is_direct = lines[idx].strip().lower().startswith("d")
    idx += 1

    natoms = sum(counts)
    atom_lines = lines[idx: idx + natoms]
    if len(atom_lines) < natoms:
        raise ValueError(f"Insufficient coordinate lines: {path}")

    frac = []
    flags = []
    for line in atom_lines:
        toks = line.split()
        xyz = [float(toks[0]), float(toks[1]), float(toks[2])]
        if is_direct:
            frac.append(xyz)
        else:
            frac.append(np.linalg.solve(lattice.T, np.array(xyz, dtype=float)))

        if selective and len(toks) >= 6:
            flags.append(toks[3:6])
        else:
            flags.append(["T", "T", "T"])

    frac = np.array(frac, dtype=float)
    cart = frac @ lattice

    species = []
    for sym, cnt in zip(symbols, counts):
        species.extend([sym] * cnt)

    return {
        "lattice": lattice,
        "symbols": symbols,
        "species": species,
        "frac": frac,
        "cart": cart,
        "flags": flags,
    }


def unwrap_fractional(frac: np.ndarray) -> np.ndarray:
    base = frac[0].copy()
    out = frac.copy()
    for i in range(len(out)):
        delta = out[i] - base
        out[i] -= np.round(delta)
    return out


def infer_metal_set(species: list) -> set:
    present = set(species)
    return {m for m in METAL_PRIORITY if m in present}


def find_surface_metal_site(slab):
    species = slab["species"]
    cart = slab["cart"]

    metal_set = infer_metal_set(species)
    if not metal_set:
        raise ValueError("No target metal elements found in slab")

    top_z = float(np.max(cart[:, 2]))
    surface_indices = [i for i in range(len(species)) if (top_z - cart[i, 2]) <= SURFACE_LAYER_TOL]
    surface_metal_indices = [i for i in surface_indices if species[i] in metal_set]

    if not surface_metal_indices:
        raise ValueError("No surface metal found within SURFACE_LAYER_TOL")

    surface_metals_present = {species[i] for i in surface_metal_indices}
    chosen_metal = None
    for metal in METAL_PRIORITY:
        if metal in surface_metals_present:
            chosen_metal = metal
            break

    if chosen_metal is None:
        raise ValueError("Failed to select surface metal site")

    candidate_indices = [i for i in surface_metal_indices if species[i] == chosen_metal]
    best_idx = max(candidate_indices, key=lambda i: cart[i, 2])
    return best_idx, chosen_metal, sorted(surface_metals_present)


def identify_o3_indices(species: list) -> tuple:
    o_idx = [i for i, sp in enumerate(species) if sp == "O"]
    if len(o_idx) != 3:
        raise ValueError("O3 structure file must contain exactly 3 O atoms")
    return tuple(o_idx)


def get_o3_center_and_terminals(coords: np.ndarray, o_idx: tuple) -> tuple:
    xyz = coords[list(o_idx)]
    d = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=2)
    center_local = int(np.argmin(d.sum(axis=1)))
    terminal_local = [i for i in range(3) if i != center_local]
    return o_idx[center_local], (o_idx[terminal_local[0]], o_idx[terminal_local[1]])


def orient_o3_parallel_center(o3_cart: np.ndarray, species: list):
    coords = o3_cart.copy()
    centered = coords - coords.mean(axis=0)
    o_idx = identify_o3_indices(species)
    center_idx, (t1_idx, t2_idx) = get_o3_center_and_terminals(coords, o_idx)

    t_mid = 0.5 * (coords[t1_idx] + coords[t2_idx])
    v = t_mid - coords[center_idx]
    norm = np.linalg.norm(v)
    if norm < 1e-12:
        raise ValueError("Degenerate O3 geometry; cannot orient parallel to surface")
    v = v / norm

    target = np.array([1.0, 0.0, 0.0])
    axis = np.cross(v, target)
    axis_norm = np.linalg.norm(axis)

    if axis_norm < 1e-12:
        rotated = centered
    else:
        axis = axis / axis_norm
        angle = np.arccos(float(np.clip(np.dot(v, target), -1.0, 1.0)))
        kx, ky, kz = axis
        km = np.array([[0, -kz, ky], [kz, 0, -kx], [-ky, kx, 0]], dtype=float)
        r = np.eye(3) + np.sin(angle) * km + (1 - np.cos(angle)) * (km @ km)
        rotated = centered @ r.T

    return rotated, center_idx


def place_o3_above_site(o3_rotated: np.ndarray, site_xyz: np.ndarray, anchor_idx: int):
    placed = o3_rotated.copy()
    anchor_xy = placed[anchor_idx, :2]
    shift_xy = site_xyz[:2] - anchor_xy
    placed[:, 0] += shift_xy[0]
    placed[:, 1] += shift_xy[1]

    min_z = float(np.min(placed[:, 2]))
    placed[:, 2] += (site_xyz[2] + ADSORPTION_GAP) - min_z
    return placed


def merge_and_write(slab, o3_cart_final: np.ndarray, output_path: Path):
    lattice = slab["lattice"]
    slab_species = slab["species"]
    slab_cart = slab["cart"]
    slab_flags = [["F", "F", "F"] for _ in slab_species]

    mol_species = ["O"] * 3
    all_species = slab_species + mol_species
    all_cart = np.vstack([slab_cart, o3_cart_final])
    all_flags = slab_flags + [["T", "T", "T"] for _ in mol_species]

    order = []
    for s in slab["symbols"]:
        if s not in order:
            order.append(s)
    if "O" not in order:
        order.append("O")

    grouped_indices = []
    for s in order:
        grouped_indices.extend([i for i, sp in enumerate(all_species) if sp == s])

    grouped_species = [all_species[i] for i in grouped_indices]
    grouped_cart = all_cart[grouped_indices]
    grouped_flags = [all_flags[i] for i in grouped_indices]

    frac = np.linalg.solve(lattice.T, grouped_cart.T).T
    frac = frac - np.floor(frac)

    count_map = {s: 0 for s in order}
    for s in grouped_species:
        count_map[s] += 1
    symbols_out = [s for s in order if count_map[s] > 0]
    counts_out = [count_map[s] for s in symbols_out]

    lines = ["O3_on_slab", "1.0"]
    for v in lattice:
        lines.append(f"  {v[0]:16.10f}  {v[1]:16.10f}  {v[2]:16.10f}")
    lines.append("  " + "  ".join(symbols_out))
    lines.append("  " + "  ".join(str(c) for c in counts_out))
    lines.append("Selective dynamics")
    lines.append("Direct")
    for xyz, flg in zip(frac, grouped_flags):
        lines.append(
            f"  {xyz[0]:14.10f}  {xyz[1]:14.10f}  {xyz[2]:14.10f}   {flg[0]}   {flg[1]}   {flg[2]}"
        )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def find_relaxed_root(base_dir: Path) -> Path:
    for p in base_dir.iterdir():
        if p.is_dir() and p.name.endswith("-slab"):
            return p
    raise FileNotFoundError("Relaxed slab root directory (ending with '-slab') not found")


def iter_targets(relaxed_root: Path):
    for prefix in ["5HEO", "6HEO", "7HEO", "8HEO"]:
        for idx in range(1, 151):
            yield relaxed_root / f"{prefix}-{idx}"


def process_one(folder: Path, o3_data: dict):
    contcar = folder / "CONTCAR"
    poscar = folder / "POSCAR"

    if not contcar.exists():
        print(f"[Skip] Missing CONTCAR: {folder}")
        return

    shutil.copyfile(contcar, poscar)

    slab = parse_poscar(poscar)
    o3_frac_unwrap = unwrap_fractional(o3_data["frac"])
    o3_cart = o3_frac_unwrap @ o3_data["lattice"]

    site_idx, site_metal, surface_metals = find_surface_metal_site(slab)
    site_xyz = slab["cart"][site_idx]

    o3_oriented, anchor_idx = orient_o3_parallel_center(o3_cart, o3_data["species"])
    o3_placed = place_o3_above_site(o3_oriented, site_xyz, anchor_idx)

    merge_and_write(slab, o3_placed, poscar)
    print(
        f"[Done] {folder.name} -> POSCAR | site: {site_metal}#{site_idx} | surface metals: {','.join(surface_metals)}"
    )


def main():
    base_dir = Path(".").resolve()
    relaxed_root = find_relaxed_root(base_dir)
    if not O3_FILE.exists():
        raise FileNotFoundError(f"Pre-optimized O3 structure file not found: {O3_FILE}")

    o3_data = parse_poscar(O3_FILE)
    print(f"Starting batch O3 placement in: {relaxed_root}")

    ok = 0
    skipped = 0
    for folder in iter_targets(relaxed_root):
        try:
            process_one(folder, o3_data)
            ok += 1
        except Exception as exc:
            skipped += 1
            print(f"[Skip] {folder}: {exc}")

    print(f"Batch complete: succeeded={ok}, skipped={skipped}")


if __name__ == "__main__":
    main()
