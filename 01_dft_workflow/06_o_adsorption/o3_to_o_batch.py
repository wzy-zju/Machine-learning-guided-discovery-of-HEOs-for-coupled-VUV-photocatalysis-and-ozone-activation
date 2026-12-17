from pathlib import Path
import numpy as np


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
    atom_start = idx
    atom_end = idx + natoms
    atom_lines = lines[atom_start:atom_end]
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
            flags.append([])

    frac = np.array(frac, dtype=float)
    cart = frac @ lattice

    species = []
    for sym, cnt in zip(symbols, counts):
        species.extend([sym] * cnt)

    return {
        "path": path,
        "lines": lines,
        "lattice": lattice,
        "symbols": symbols,
        "counts": counts,
        "species": species,
        "frac": frac,
        "cart": cart,
        "flags": flags,
        "selective": selective,
        "is_direct": is_direct,
        "atom_start": atom_start,
        "atom_end": atom_end,
    }


def pick_keep_index(data):
    """Identify the appended O3 (last 3 O atoms) and keep the one closest to the slab."""
    species = data["species"]
    cart = data["cart"]
    n = len(species)
    if n < 4:
        return None, None

    tail = [n - 3, n - 2, n - 1]
    if any(species[i] != "O" for i in tail):
        return None, None

    slab_indices = list(range(0, n - 3))
    if not slab_indices:
        return None, None

    slab_xyz = cart[slab_indices]
    min_dist_each_o = [
        float(np.min(np.linalg.norm(slab_xyz - cart[i], axis=1)))
        for i in tail
    ]
    min_local = int(np.argmin(min_dist_each_o))
    return tail[min_local], tail


def rebuild_poscar(data, keep_idx: int, tail_indices: list):
    lines = data["lines"]
    atom_start = data["atom_start"]
    atom_end = data["atom_end"]
    symbols = data["symbols"]
    counts = data["counts"][:]

    remove_set = set(tail_indices) - {keep_idx}
    atom_lines = lines[atom_start:atom_end]
    new_atom_lines = [line for i, line in enumerate(atom_lines) if i not in remove_set]

    if "O" not in symbols:
        raise ValueError("Element O not found in POSCAR species line")
    o_pos = symbols.index("O")
    if counts[o_pos] < 2:
        raise ValueError("Insufficient O atom count to remove 2 O atoms")
    counts[o_pos] -= 2

    lines_out = []
    lines_out.extend(lines[:6])
    lines_out.append("  " + "  ".join(str(c) for c in counts))
    lines_out.extend(lines[7:atom_start])
    lines_out.extend(new_atom_lines)
    lines_out.extend(lines[atom_end:])
    return "\n".join(lines_out) + "\n"


def find_relaxed_root(base_dir: Path):
    for p in base_dir.iterdir():
        if p.is_dir() and "relax" in p.name.lower():
            return p
    for p in base_dir.iterdir():
        if p.is_dir():
            return p
    raise FileNotFoundError("No target data directory found")


def iter_poscars(root: Path):
    for p in root.rglob("POSCAR"):
        if p.is_file():
            yield p


def process_one(poscar: Path):
    data = parse_poscar(poscar)
    keep_idx, tail = pick_keep_index(data)
    if keep_idx is None:
        print(f"[Skip] {poscar}: not a trailing O3 structure or already processed")
        return
    new_text = rebuild_poscar(data, keep_idx, tail)
    poscar.write_text(new_text, encoding="utf-8")
    print(f"[Done] {poscar}")


def main():
    base = Path(".").resolve()
    relaxed_root = find_relaxed_root(base)
    print(f"Processing directory: {relaxed_root}")

    ok = 0
    skip = 0
    for poscar in iter_poscars(relaxed_root):
        try:
            process_one(poscar)
            ok += 1
        except Exception as exc:
            skip += 1
            print(f"[Skip] {poscar}: {exc}")

    print(f"Batch complete: succeeded={ok}, skipped={skip}")


if __name__ == "__main__":
    main()
