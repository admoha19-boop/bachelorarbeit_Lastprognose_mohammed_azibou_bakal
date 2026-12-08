from pathlib import Path
import pandas as pd



# 1. Projektpfade

PROJECT_ROOT = Path(__file__).resolve().parent

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "bochum_features.csv"
)

TRAIN_FILE = (
    PROJECT_ROOT
    / "data"
    / "bochum_train.csv"
)

TEST_FILE = (
    PROJECT_ROOT
    / "data"
    / "bochum_test.csv"
)

TARGET_COLUMN = "H0"

TRAIN_RATIO = 0.8


# ============================================================
# 2. Feature-Datensatz laden
# ============================================================

def load_dataset(file_path: Path) -> pd.DataFrame:

    print("\n==============================")
    print("FEATURE-DATENSATZ LADEN")
    print("==============================")

    if not file_path.exists():
        raise FileNotFoundError(
            f"Die Datei wurde nicht gefunden:\n"
            f"{file_path}\n\n"
            "Bitte zuerst 03_features_erzeugen.py ausführen."
        )

    df = pd.read_csv(file_path)

    df["Zeitstempel"] = pd.to_datetime(
        df["Zeitstempel"],
        errors="coerce"
    )

    print("Datensatz erfolgreich geladen.")
    print("Form:", df.shape)

    return df


# ============================================================
# 3. Datensatz chronologisch sortieren
# ============================================================

def sort_dataset(df: pd.DataFrame) -> pd.DataFrame:

    print("\n==============================")
    print("DATENSATZ SORTIEREN")
    print("==============================")

    df = df.copy()

    df = (
        df.sort_values("Zeitstempel")
        .reset_index(drop=True)
    )

    print("Erster Zeitstempel:")
    print(df["Zeitstempel"].iloc[0])

    print("\nLetzter Zeitstempel:")
    print(df["Zeitstempel"].iloc[-1])

    return df


# ============================================================
# 4. Trainings- und Testdaten aufteilen
# ============================================================

def split_train_test(df: pd.DataFrame):

    print("\n==============================")
    print("TRAININGS- UND TESTDATEN AUFTEILEN")
    print("==============================")

    split_index = int(
        len(df) * TRAIN_RATIO
    )

    train_df = (
        df.iloc[:split_index]
        .copy()
        .reset_index(drop=True)
    )

    test_df = (
        df.iloc[split_index:]
        .copy()
        .reset_index(drop=True)
    )

    print("Trainingsanteil:")
    print(f"{TRAIN_RATIO * 100:.0f} %")

    print("\nTestanteil:")
    print(f"{(1 - TRAIN_RATIO) * 100:.0f} %")

    print("\nAnzahl Trainingsdaten:")
    print(len(train_df))

    print("\nAnzahl Testdaten:")
    print(len(test_df))

    print("\nTrainingszeitraum:")
    print(
        train_df["Zeitstempel"].iloc[0],
        "bis",
        train_df["Zeitstempel"].iloc[-1]
    )

    print("\nTestzeitraum:")
    print(
        test_df["Zeitstempel"].iloc[0],
        "bis",
        test_df["Zeitstempel"].iloc[-1]
    )

    return train_df, test_df


# ============================================================
# 5. Zielvariable und Features prüfen
# ============================================================

def check_features(train_df, test_df):

    print("\n==============================")
    print("FEATURES UND ZIELVARIABLE")
    print("==============================")

    if TARGET_COLUMN not in train_df.columns:
        raise ValueError(
            f"Zielvariable '{TARGET_COLUMN}' "
            "wurde nicht gefunden."
        )

    feature_columns = [
        column
        for column in train_df.columns
        if column not in [
            "Zeitstempel",
            TARGET_COLUMN
        ]
    ]

    print("Zielvariable:")
    print(TARGET_COLUMN)

    print("\nAnzahl Features:")
    print(len(feature_columns))

    print("\nVerwendete Features:")

    for feature in feature_columns:
        print("-", feature)


# ============================================================
# 6. Trainings- und Testdaten speichern
# ============================================================

def save_datasets(
        train_df: pd.DataFrame,
        test_df: pd.DataFrame
):

    print("\n==============================")
    print("DATENSÄTZE SPEICHERN")
    print("==============================")

    train_df.to_csv(
        TRAIN_FILE,
        index=False
    )

    test_df.to_csv(
        TEST_FILE,
        index=False
    )

    print("Trainingsdaten gespeichert unter:")
    print(TRAIN_FILE)

    print("\nTestdaten gespeichert unter:")
    print(TEST_FILE)


# ============================================================
# 7. Hauptprogramm
# ============================================================

def main():

    print("\n====================================")
    print("SCHRITT 4")
    print("TRAIN-TEST-SPLIT")
    print("====================================")

    df = load_dataset(
        INPUT_FILE
    )

    df = sort_dataset(
        df
    )

    train_df, test_df = split_train_test(
        df
    )

    check_features(
        train_df,
        test_df
    )

    save_datasets(
        train_df,
        test_df
    )


# ============================================================
# Programm starten
# ============================================================

if __name__ == "__main__":
    main()