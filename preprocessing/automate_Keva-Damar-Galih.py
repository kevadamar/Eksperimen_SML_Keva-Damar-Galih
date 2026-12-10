"""Versi otomatis dari preprocessing di Eksperimen_Keva-Damar-Galih.ipynb."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

TARGET = "target"
# status_keuangan identik 1:1 dengan target, tingkat_tabungan konstan,
# pendidikan berisi nilai yang sama persis dengan pengeluaran_pendidikan.
DROP_COLS = ["id", "status_keuangan", "tingkat_tabungan", "pendidikan"]
CATEGORICAL = ["jenis_kelamin", "distrik", "sektor_pekerjaan"]

BASE = Path(__file__).resolve().parent
DEFAULT_INPUT = BASE.parent / "namadataset_raw" / "pendapatan_pengeluaran_tangerang.csv"
DEFAULT_OUTPUT = BASE / "namadataset_preprocessing"


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop(columns=DROP_COLS)
    numeric = df.select_dtypes("number").columns.drop(TARGET)
    df[numeric] = df[numeric].fillna(df[numeric].median())
    for col in CATEGORICAL:
        df[col] = df[col].fillna(df[col].mode()[0])
    df = df.drop_duplicates().reset_index(drop=True)

    q1, q3 = df[numeric].quantile(0.25), df[numeric].quantile(0.75)
    iqr = q3 - q1
    df[numeric] = df[numeric].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr, axis=1)

    # target asli bernilai 1 (Terbatas) / 2 (Cukup) -> 0 / 1
    df[TARGET] = (df[TARGET] == 2).astype(int)
    return pd.get_dummies(df, columns=CATEGORICAL, dtype=int)


def split_and_scale(df: pd.DataFrame, test_size=0.2, random_state=42):
    X, y = df.drop(columns=TARGET), df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    scaler = StandardScaler().fit(X_train)
    X_train = pd.DataFrame(scaler.transform(X_train), columns=X.columns)
    X_test = pd.DataFrame(scaler.transform(X_test), columns=X.columns)
    train = X_train.assign(**{TARGET: y_train.to_numpy()})
    test = X_test.assign(**{TARGET: y_test.to_numpy()})
    return train, test


def preprocess(input_path=DEFAULT_INPUT, output_dir=DEFAULT_OUTPUT):
    """Membaca data mentah dan mengembalikan (train, test) yang siap dilatih."""
    df = pd.read_csv(input_path)
    train, test = split_and_scale(clean(df))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(output_dir / "train.csv", index=False)
    test.to_csv(output_dir / "test.csv", index=False)
    print(f"raw {df.shape} -> train {train.shape}, test {test.shape} disimpan di {output_dir}")
    return train, test


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    preprocess(args.input, args.output)
