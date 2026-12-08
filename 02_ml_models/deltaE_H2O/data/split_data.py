from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

INPUT_CSV = "all_data.csv"

TRAIN_OUT_CSV = "train_80.csv"
VAL_OUT_CSV = "test_20.csv"
TRAIN_SIZE = 0.8
RANDOM_SEED = 42
SHUFFLE = True


def main() -> None:
    data_dir = Path(__file__).resolve().parent
    input_path = data_dir / INPUT_CSV
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    if not 0 < TRAIN_SIZE < 1:
        raise ValueError("TRAIN_SIZE must be between 0 and 1.")

    df = pd.read_csv(input_path)
    train_df, test_df = train_test_split(
        df,
        train_size=TRAIN_SIZE,
        random_state=RANDOM_SEED,
        shuffle=SHUFFLE,
    )

    train_out_path = data_dir / TRAIN_OUT_CSV
    val_out_path = data_dir / VAL_OUT_CSV

    train_df.to_csv(train_out_path, index=False)
    test_df.to_csv(val_out_path, index=False)

    print(f"Input shape: {df.shape}")
    print(f"Train shape: {train_df.shape} -> {train_out_path}")
    print(f"Validation shape: {test_df.shape} -> {val_out_path}")


if __name__ == "__main__":
    main()
