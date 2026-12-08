from pathlib import Path
import pandas as pd



# 1. Projektpfad und Excel-Datei


PROJECT_ROOT = Path(__file__).resolve().parent
EXCEL_FILE = PROJECT_ROOT / "Analytische_Lastprofile.xlsx"

SHEET_NAME = "Analytische Lastprofile"



# 2. Datensatz laden und bereinigen


def load_dataset(file_path: Path) -> pd.DataFrame:

    print("\n==============================")
    print("DATENSATZ LADEN")
    print("==============================")

    if not file_path.exists():
        raise FileNotFoundError(
            f"Die Datei wurde nicht gefunden:\n{file_path}"
        )

    # Nur die tatsächlich benötigten Excel-Spalten laden
    df = pd.read_excel(
        file_path,
        sheet_name=SHEET_NAME,
        header=1,
        usecols="A,C,E,G,I,K,M,O,Q"
    )

    # Leerzeichen aus Spaltennamen entfernen
    df.columns = df.columns.str.strip()

    # Erste Zeile enthält nur die Jahresarbeit
    # und gehört nicht zu den Viertelstundenwerten
    df = df.iloc[1:].reset_index(drop=True)

    print("Datensatz erfolgreich geladen.")

    return df


# 3. Spalten umbenennen

def rename_columns(df: pd.DataFrame) -> pd.DataFrame:

    print("\n==============================")
    print("SPALTEN UMBENENNEN")
    print("==============================")

    df = df.rename(
        columns={
            "ALP Profil Bochum H0": "H0",
            "ALP Profil Bochum G0": "G0",
            "ALP Profil Bochum L0": "L0",
            "ALP Profil Bochum BP": "BP",
            "ALP Profil Bochum BEL": "BEL",
            "ALP Profil Bochum UVE": "UVE",
            "ALP Profil Bochum WP": "WP"
        }
    )

    return df


# 4. Datensatz prüfen

def check_dataset(df: pd.DataFrame):

    print("\n==============================")
    print("DATENÜBERSICHT")
    print("==============================")

    print("\nForm des Datensatzes:")
    print(df.shape)

    print("\nSpalten:")
    print(df.columns.tolist())

    print("\nErste 5 Zeilen:")
    print(df.head().to_string(index=False))

    print("\nDatentypen:")
    print(df.dtypes)

    print("\nFehlende Werte:")
    print(df.isna().sum())


# 5. Hauptprogramm

def main():

    print("\n====================================")
    print("BOCHUM LASTPROFILE")
    print("DATENSATZ AUFBEREITEN")
    print("====================================")

    df = load_dataset(EXCEL_FILE)

    df = rename_columns(df)

    check_dataset(df)
    # Ordner für aufbereitete Daten
    DATA_DIR = PROJECT_ROOT / "data"
    DATA_DIR.mkdir(exist_ok=True)

    # Bereinigten Datensatz speichern
    OUTPUT_FILE = DATA_DIR / "bochum_lastprofile_clean.csv"

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nBereinigter Datensatz gespeichert unter:")
    print(OUTPUT_FILE)

# Programm starten

if __name__ == "__main__":
    main()

