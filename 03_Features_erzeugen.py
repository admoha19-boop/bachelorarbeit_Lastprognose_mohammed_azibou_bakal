from pathlib import Path

import numpy as np
import pandas as pd



# 1. Projektpfade

PROJECT_ROOT = Path(__file__).resolve().parent

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "bochum_lastprofile_datetime.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "bochum_features.csv"
)

TARGET_COLUMN = "H0"


# 2. Datensatz laden

def load_dataset(file_path: Path) -> pd.DataFrame:

    print("\n==============================")
    print("DATENSATZ LADEN")
    print("==============================")

    if not file_path.exists():
        raise FileNotFoundError(
            f"Die Datei wurde nicht gefunden:\n"
            f"{file_path}\n\n"
            "Bitte zuerst 02_datetime_zielvariable.py ausführen."
        )

    df = pd.read_csv(file_path)

    # Zeitstempel wieder als Datum/Zeit einlesen
    df["Zeitstempel"] = pd.to_datetime(
        df["Zeitstempel"],
        errors="coerce"
    )

    print("Datensatz erfolgreich geladen.")
    print("Form:", df.shape)

    return df


# 3. Zeitmerkmale erzeugen

def create_time_features(df: pd.DataFrame) -> pd.DataFrame:

    print("\n==============================")
    print("ZEITMERKMALE ERZEUGEN")
    print("==============================")

    df = df.copy()

    # Grundlegende Zeitmerkmale
    df["Stunde"] = df["Zeitstempel"].dt.hour
    df["Minute"] = df["Zeitstempel"].dt.minute
    df["Wochentag"] = df["Zeitstempel"].dt.weekday
    df["Monat"] = df["Zeitstempel"].dt.month
    df["Tag_im_Jahr"] = df["Zeitstempel"].dt.dayofyear

    # Montag = 0
    # Sonntag = 6

    # Wochenende erkennen
    df["Wochenende"] = (
        df["Wochentag"] >= 5
    ).astype(int)

    # --------------------------------------------------------
    # Viertelstundenposition innerhalb eines Tages
    # --------------------------------------------------------

    # 00:00 = 0
    # 00:15 = 1
    # ...
    # 23:45 = 95

    df["Viertelstunde"] = (
        df["Stunde"] * 4
        + df["Minute"] // 15
    )

    # --------------------------------------------------------
    # Zyklische Tageszeit
    # --------------------------------------------------------

    df["Tageszeit_sin"] = np.sin(
        2 * np.pi
        * df["Viertelstunde"]
        / 96
    )

    df["Tageszeit_cos"] = np.cos(
        2 * np.pi
        * df["Viertelstunde"]
        / 96
    )

    # --------------------------------------------------------
    # Zyklischer Wochentag
    # --------------------------------------------------------

    df["Wochentag_sin"] = np.sin(
        2 * np.pi
        * df["Wochentag"]
        / 7
    )

    df["Wochentag_cos"] = np.cos(
        2 * np.pi
        * df["Wochentag"]
        / 7
    )

    # --------------------------------------------------------
    # Jahreszeitlicher Verlauf
    # --------------------------------------------------------

    df["Jahr_sin"] = np.sin(
        2 * np.pi
        * df["Tag_im_Jahr"]
        / 365
    )

    df["Jahr_cos"] = np.cos(
        2 * np.pi
        * df["Tag_im_Jahr"]
        / 365
    )

    print("Zeitmerkmale wurden erzeugt.")

    return df


# 4. Vergangene Lastwerte erzeugen

def create_lag_features(df: pd.DataFrame) -> pd.DataFrame:

    print("\n==============================")
    print("LAG-FEATURES ERZEUGEN")
    print("==============================")

    df = df.copy()

    # Bei Viertelstundenwerten:
    #
    # 1   = 15 Minuten vorher
    # 4   = 1 Stunde vorher
    # 8   = 2 Stunden vorher
    # 16  = 4 Stunden vorher
    # 96  = 24 Stunden vorher
    # 672 = 7 Tage vorher

    lag_values = [
        1,
        4,
        8,
        16,
        96,
        672
    ]

    for lag in lag_values:

        df[f"H0_lag_{lag}"] = (
            df[TARGET_COLUMN]
            .shift(lag)
        )

    print("Erzeugte Lag-Features:")

    for lag in lag_values:
        print(f"- H0_lag_{lag}")

    return df


# 5. Gleitende Mittelwerte erzeugen

def create_rolling_features(df: pd.DataFrame) -> pd.DataFrame:

    print("\n==============================")
    print("GLEITENDE MITTELWERTE")
    print("==============================")

    df = df.copy()

    # Nur vergangene Werte verwenden.
    # shift(1) verhindert, dass der aktuelle H0-Wert
    # in die Berechnung einfließt.

    rolling_windows = [
        4,      # letzte Stunde
        16,     # letzte 4 Stunden
        96,     # letzter Tag
        672     # letzte 7 Tage
    ]

    for window in rolling_windows:

        df[f"H0_mean_{window}"] = (
            df[TARGET_COLUMN]
            .shift(1)
            .rolling(window=window)
            .mean()
        )

    print("Gleitende Mittelwerte wurden erzeugt.")

    return df


# 6. Nicht benötigte Profile entfernen

def select_relevant_columns(df: pd.DataFrame) -> pd.DataFrame:

    print("\n==============================")
    print("VARIABLEN AUSWÄHLEN")
    print("==============================")

    df = df.copy()

    # Andere Lastprofile werden für die erste
    # H0-Prognose nicht verwendet.

    columns_to_drop = [
        "G0",
        "L0",
        "BP",
        "BEL",
        "UVE",
        "WP",
        "Datum",
        "Uhrzeit"
    ]

    columns_to_drop = [
        column
        for column in columns_to_drop
        if column in df.columns
    ]

    df = df.drop(
        columns=columns_to_drop
    )

    print("Nicht verwendete Spalten:")

    for column in columns_to_drop:
        print("-", column)

    return df


# 7. Fehlende Werte entfernen

def remove_missing_values(df: pd.DataFrame) -> pd.DataFrame:

    print("\n==============================")
    print("FEHLENDE WERTE BEREINIGEN")
    print("==============================")

    missing_before = (
        df.isna()
        .sum()
        .sum()
    )

    print(
        "Fehlende Werte vor Bereinigung:",
        missing_before
    )

    # Durch lag und rolling entstehen am Anfang
    # automatisch fehlende Werte.
    df = (
        df.dropna()
        .reset_index(drop=True)
    )

    missing_after = (
        df.isna()
        .sum()
        .sum()
    )

    print(
        "Fehlende Werte nach Bereinigung:",
        missing_after
    )

    print(
        "Neue Datensatzgröße:",
        df.shape
    )

    return df


# 8. Datensatz speichern

def save_dataset(df: pd.DataFrame):

    print("\n==============================")
    print("FEATURE-DATENSATZ SPEICHERN")
    print("==============================")

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("Gespeichert unter:")
    print(OUTPUT_FILE)


# 9. Übersicht anzeigen

def show_overview(df: pd.DataFrame):

    print("\n==============================")
    print("FEATURE-ÜBERSICHT")
    print("==============================")

    print("\nAnzahl Zeilen und Spalten:")
    print(df.shape)

    print("\nVerfügbare Spalten:")

    for column in df.columns:
        print("-", column)

    print("\nErste 5 Zeilen:")
    print(
        df.head().to_string(
            index=False
        )
    )


# 10. Hauptprogramm

def main():

    print("\n====================================")
    print("SCHRITT 3")
    print("FEATURES FÜR H0 ERZEUGEN")
    print("====================================")

    df = load_dataset(
        INPUT_FILE
    )

    df = create_time_features(
        df
    )

    df = create_lag_features(
        df
    )

    df = create_rolling_features(
        df
    )

    df = select_relevant_columns(
        df
    )

    df = remove_missing_values(
        df
    )

    show_overview(
        df
    )

    save_dataset(
        df
    )


# Programm starten

if __name__ == "__main__":
    main()