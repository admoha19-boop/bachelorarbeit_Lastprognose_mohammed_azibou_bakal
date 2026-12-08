from pathlib import Path
import pandas as pd



# 1. Projektpfad

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "bochum_lastprofile_clean.csv"
)

TARGET_COLUMN = "H0"


# 2. Bereinigten Datensatz laden

def load_clean_dataset(file_path: Path) -> pd.DataFrame:

    print("\n==============================")
    print("BEREINIGTEN DATENSATZ LADEN")
    print("==============================")

    if not file_path.exists():
        raise FileNotFoundError(
            f"Die Datei wurde nicht gefunden:\n{file_path}\n\n"
            "Bitte zuerst 01_datensatz_aufbereiten.py ausführen."
        )

    df = pd.read_csv(file_path)

    print("Datensatz erfolgreich geladen.")
    print("Form:", df.shape)

    return df

# 3. Datum und Uhrzeit vorbereiten

def prepare_datetime(df: pd.DataFrame) -> pd.DataFrame:

    print("\n==============================")
    print("DATUM UND UHRZEIT VORBEREITEN")
    print("==============================")

    df = df.copy()

    # Datum umwandeln
    df["Datum"] = pd.to_datetime(
        df["Datum"],
        errors="coerce"
    )

    # Datum und Uhrzeit verbinden
    df["Zeitstempel"] = pd.to_datetime(
        df["Datum"].dt.strftime("%Y-%m-%d")
        + " "
        + df["Uhrzeit"].astype(str),
        errors="coerce"
    )

    print("Startdatum:")
    print(df["Zeitstempel"].iloc[0])

    print("\nEnddatum:")
    print(df["Zeitstempel"].iloc[-1])

    print("\nAnzahl ungültiger Zeitstempel:")
    print(df["Zeitstempel"].isna().sum())

    return df



# 4. Zielvariable festlegen

def define_target(df: pd.DataFrame):

    print("\n==============================")
    print("ZIELVARIABLE")
    print("==============================")

    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Die Zielvariable "
            f"'{TARGET_COLUMN}' wurde nicht gefunden."
        )

    y = df[TARGET_COLUMN].copy()

    print("Gewählte Zielvariable:")
    print(TARGET_COLUMN)

    print("\nAnzahl Werte:")
    print(len(y))

    print("\nStatistische Beschreibung:")
    print(y.describe())

    return y


# 5. Ergebnis speichern

def save_dataset(df: pd.DataFrame):

    output_file = (
        PROJECT_ROOT
        / "data"
        / "bochum_lastprofile_datetime.csv"
    )

    df.to_csv(
        output_file,
        index=False
    )

    print("\n==============================")
    print("DATENSATZ SPEICHERN")
    print("==============================")

    print("Gespeichert unter:")
    print(output_file)



# 6. Hauptprogramm


def main():

    print("\n====================================")
    print("SCHRITT 2")
    print("DATUM, UHRZEIT UND ZIELVARIABLE")
    print("====================================")

    df = load_clean_dataset(
        DATA_FILE
    )

    df = prepare_datetime(
        df
    )

    y = define_target(
        df
    )

    save_dataset(
        df
    )



# Programm starten


if __name__ == "__main__":
    main()