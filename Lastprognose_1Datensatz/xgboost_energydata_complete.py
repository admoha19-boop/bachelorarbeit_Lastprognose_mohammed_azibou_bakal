from pathlib import Path
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from xgboost import XGBRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ============================================================
# 1. Projektpfade und Grundeinstellungen
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

CSV_FILE = PROJECT_ROOT / "energydata_complete.csv"

DATE_COLUMN = "date"
TARGET_COLUMN = "Appliances"

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"


# ============================================================
# 2. Datensatz laden
# ============================================================

def load_dataset(file_path: Path) -> pd.DataFrame:

    print("\n==============================")
    print("DATENSATZ LADEN")
    print("==============================")

    print("CSV-Datei:")
    print(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"\nDie Datei wurde nicht gefunden:\n"
            f"{file_path}\n\n"
            "Bitte lege energydata_complete.csv "
            "in denselben Ordner wie dieses Python-Skript."
        )

    df = pd.read_csv(file_path)

    print("\nDatensatz erfolgreich geladen.")
    print("Anzahl Zeilen:", df.shape[0])
    print("Anzahl Spalten:", df.shape[1])

    return df


# ============================================================
# 3. Datensatz prüfen
# ============================================================

def check_dataset(df: pd.DataFrame):

    print("\n==============================")
    print("DATENSATZ PRÜFEN")
    print("==============================")

    print("Fehlende Werte insgesamt:")
    print(df.isna().sum().sum())

    print("\nDoppelte Zeilen:")
    print(df.duplicated().sum())

    print("\nZielvariable vorhanden:")

    if TARGET_COLUMN in df.columns:
        print("Ja:", TARGET_COLUMN)
    else:
        raise ValueError(
            f"Die Zielvariable '{TARGET_COLUMN}' wurde nicht gefunden."
        )


# ============================================================
# 4. Datumsspalte vorbereiten
# ============================================================

def prepare_date_column(df: pd.DataFrame) -> pd.DataFrame:

    print("\n==============================")
    print("DATUMSSPALTE VORBEREITEN")
    print("==============================")

    df = df.copy()

    if DATE_COLUMN not in df.columns:
        raise ValueError(
            f"Die Datumsspalte '{DATE_COLUMN}' wurde nicht gefunden."
        )

    df[DATE_COLUMN] = pd.to_datetime(
        df[DATE_COLUMN],
        errors="coerce"
    )

    invalid_dates = df[DATE_COLUMN].isna().sum()

    print("Ungültige Datumswerte:", invalid_dates)

    if invalid_dates > 0:
        df = df.dropna(
            subset=[DATE_COLUMN]
        )

    # Wichtig für eine Zeitreihe:
    # Daten chronologisch sortieren
    df = df.sort_values(
        by=DATE_COLUMN
    ).reset_index(drop=True)

    print("Startdatum:", df[DATE_COLUMN].min())
    print("Enddatum:", df[DATE_COLUMN].max())

    return df


# ============================================================
# 5. Zeitmerkmale erzeugen
# ============================================================

def create_time_features(df: pd.DataFrame) -> pd.DataFrame:

    print("\n==============================")
    print("ZEITMERKMALE ERZEUGEN")
    print("==============================")

    df = df.copy()

    # Normale Zeitmerkmale
    df["hour"] = df[DATE_COLUMN].dt.hour
    df["minute"] = df[DATE_COLUMN].dt.minute
    df["day"] = df[DATE_COLUMN].dt.day
    df["month"] = df[DATE_COLUMN].dt.month
    df["weekday"] = df[DATE_COLUMN].dt.weekday

    # Bei 10-Minuten-Messungen:
    # 24 Stunden * 6 Messungen = 144 Zeitpunkte pro Tag
    df["slot_10min"] = (
        df["hour"] * 6
        + df["minute"] // 10
    )

    # Tageszeit zyklisch darstellen
    df["time_sin"] = np.sin(
        2 * np.pi * df["slot_10min"] / 144
    )

    df["time_cos"] = np.cos(
        2 * np.pi * df["slot_10min"] / 144
    )

    # Wochentag zyklisch darstellen
    df["weekday_sin"] = np.sin(
        2 * np.pi * df["weekday"] / 7
    )

    df["weekday_cos"] = np.cos(
        2 * np.pi * df["weekday"] / 7
    )

    print("Folgende Zeitmerkmale wurden erzeugt:")

    time_features = [
        "hour",
        "minute",
        "day",
        "month",
        "weekday",
        "slot_10min",
        "time_sin",
        "time_cos",
        "weekday_sin",
        "weekday_cos"
    ]

    for feature in time_features:
        print("-", feature)

    return df


# ============================================================
# 6. Lag-Features erzeugen
# ============================================================

def create_lag_features(df: pd.DataFrame) -> pd.DataFrame:

    print("\n==============================")
    print("LAG-FEATURES ERZEUGEN")
    print("==============================")

    df = df.copy()

    # Der Datensatz enthält Messwerte alle 10 Minuten.
    #
    # lag_1   = 10 Minuten vorher
    # lag_2   = 20 Minuten vorher
    # lag_3   = 30 Minuten vorher
    # lag_6   = 1 Stunde vorher
    # lag_12  = 2 Stunden vorher
    # lag_18  = 3 Stunden vorher
    # lag_36  = 6 Stunden vorher
    # lag_72  = 12 Stunden vorher
    # lag_144 = 24 Stunden vorher

    lag_values = [
        1,
        2,
        3,
        6,
        12,
        18,
        36,
        72,
        144
    ]

    for lag in lag_values:

        column_name = f"Appliances_lag_{lag}"

        df[column_name] = (
            df[TARGET_COLUMN]
            .shift(lag)
        )

    # --------------------------------------------------------
    # Gleitende Mittelwerte
    # --------------------------------------------------------

    # Wichtig:
    # shift(1) verhindert, dass der aktuelle Zielwert
    # zur Berechnung verwendet wird.

    rolling_windows = [
        6,      # letzte Stunde
        12,     # letzte 2 Stunden
        36,     # letzte 6 Stunden
        144     # letzte 24 Stunden
    ]

    for window in rolling_windows:

        column_name = (
            f"Appliances_rolling_mean_{window}"
        )

        df[column_name] = (
            df[TARGET_COLUMN]
            .shift(1)
            .rolling(window=window)
            .mean()
        )

    # Durch shift() und rolling() entstehen am Anfang
    # fehlende Werte.
    missing_before = df.isna().sum().sum()

    df = df.dropna().reset_index(drop=True)

    missing_after = df.isna().sum().sum()

    print("Fehlende Werte vor Bereinigung:",
          missing_before)

    print("Fehlende Werte nach Bereinigung:",
          missing_after)

    print("Neue Datensatzgröße:",
          df.shape)

    return df


# ============================================================
# 7. Zielvariable und Eingangsvariablen definieren
# ============================================================

def define_features_and_target(df: pd.DataFrame):

    print("\n==============================")
    print("FEATURES UND ZIELVARIABLE")
    print("==============================")

    if TARGET_COLUMN not in df.columns:

        raise ValueError(
            f"Die Zielvariable "
            f"'{TARGET_COLUMN}' wurde nicht gefunden."
        )

    # Zielvariable
    y = df[TARGET_COLUMN].copy()

    # Datum separat speichern
    dates = df[DATE_COLUMN].copy()

    # Diese Variablen werden NICHT als Feature verwendet
    columns_to_drop = [
        DATE_COLUMN,
        TARGET_COLUMN,
        "rv1",
        "rv2"
    ]

    # Nur Spalten entfernen, die wirklich vorhanden sind
    columns_to_drop = [
        col
        for col in columns_to_drop
        if col in df.columns
    ]

    X = df.drop(
        columns=columns_to_drop
    )

    # Alle numerischen Datentypen verwenden.
    # Dadurch werden auch int32 usw. berücksichtigt.
    X = X.select_dtypes(
        include=[np.number]
    )

    print("Zielvariable:")
    print(TARGET_COLUMN)

    print("\nNicht verwendete Variablen:")

    for column in columns_to_drop:
        print("-", column)

    print("\nAnzahl verwendeter Features:")
    print(X.shape[1])

    print("\nFeature-Spalten:")

    for column in X.columns:
        print("-", column)

    print("\nForm von X:", X.shape)
    print("Form von y:", y.shape)

    return X, y, dates


# ============================================================
# 8. Trainings- und Testdaten chronologisch aufteilen
# ============================================================

def split_train_test(
        X,
        y,
        dates,
        train_ratio=0.8
):

    print("\n==============================")
    print("TRAININGS- UND TESTDATEN")
    print("==============================")

    split_index = int(
        len(X) * train_ratio
    )

    # KEIN zufälliges Mischen,
    # da es sich um zeitabhängige Daten handelt.

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    dates_train = dates.iloc[:split_index]
    dates_test = dates.iloc[split_index:]

    print(
        "Trainingsanteil:",
        train_ratio
    )

    print(
        "Anzahl Trainingsdaten:",
        len(X_train)
    )

    print(
        "Anzahl Testdaten:",
        len(X_test)
    )

    print("\nTrainingszeitraum:")
    print(
        dates_train.iloc[0],
        "bis",
        dates_train.iloc[-1]
    )

    print("\nTestzeitraum:")
    print(
        dates_test.iloc[0],
        "bis",
        dates_test.iloc[-1]
    )

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        dates_train,
        dates_test
    )


# ============================================================
# 9. XGBoost-Modell trainieren
# ============================================================

def train_xgboost(X_train, y_train):

    print("\n==============================")
    print("XGBOOST TRAINIEREN")
    print("==============================")

    # Modellkonfiguration: vorlaeufige Ausgangsparameter,
    # noch keine systematische Hyperparameteroptimierung.
    model = XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        tree_method="hist",
        random_state=42,
        n_jobs=-1
    )

    start_time = time.perf_counter()
    model.fit(X_train, y_train)
    training_time = time.perf_counter() - start_time

    print("XGBoost-Modell wurde trainiert.")
    print(f"Trainingszeit: {training_time:.4f} Sekunden")

    return model, training_time


# ============================================================
# ============================================================
# 10. Vorhersage durchführen
# ============================================================

def make_predictions(
        model,
        X_test
):

    print("\n==============================")
    print("VORHERSAGE DURCHFÜHREN")
    print("==============================")

    start_time = time.perf_counter()

    y_pred = model.predict(
        X_test
    )

    prediction_time = time.perf_counter() - start_time

    print(
        "Vorhersage wurde durchgeführt."
    )

    print(
        f"Vorhersagezeit: "
        f"{prediction_time:.4f} Sekunden"
    )

    return y_pred, prediction_time


# ============================================================
# 11. Modell bewerten
# ============================================================

def evaluate_model(
        y_test,
        y_pred,
        training_time,
        prediction_time
):

    print("\n==============================")
    print("MODELL BEWERTEN")
    print("==============================")

    # MAE
    mae = mean_absolute_error(
        y_test,
        y_pred
    )

    # RMSE
    mse = mean_squared_error(
        y_test,
        y_pred
    )

    rmse = np.sqrt(mse)

    # Bestimmtheitsmaß
    r2 = r2_score(
        y_test,
        y_pred
    )

    print(f"MAE  : {mae:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"R²   : {r2:.4f}")

    print(
        f"Trainingszeit  : "
        f"{training_time:.4f} Sekunden"
    )

    print(
        f"Vorhersagezeit : "
        f"{prediction_time:.4f} Sekunden"
    )

    results = {

        "Modell":
            "XGBoost Regressor",

        "MAE":
            mae,

        "RMSE":
            rmse,

        "R2":
            r2,

        "Trainingszeit_s":
            training_time,

        "Vorhersagezeit_s":
            prediction_time
    }

    return results


# ============================================================
# 12. Ergebnisordner erstellen
# ============================================================

def create_results_folders():

    TABLES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nErgebnisordner wurden erstellt.")

    print(
        "Tabellen:",
        TABLES_DIR
    )

    print(
        "Abbildungen:",
        FIGURES_DIR
    )


# ============================================================
# 13. Ergebnisse speichern
# ============================================================

def save_results(
        results,
        dates_test,
        y_test,
        y_pred
):

    print("\n==============================")
    print("ERGEBNISSE SPEICHERN")
    print("==============================")

    # Metriken
    results_df = pd.DataFrame(
        [results]
    )

    results_file = (
        TABLES_DIR /
        "xgboost_results.csv"
    )

    results_df.to_csv(
        results_file,
        index=False
    )

    # Vorhersagen
    predictions_df = pd.DataFrame({

        "date":
            dates_test.values,

        "y_true":
            y_test.values,

        "y_pred_xgboost":
            y_pred
    })

    predictions_file = (
        TABLES_DIR /
        "xgboost_predictions.csv"
    )

    predictions_df.to_csv(
        predictions_file,
        index=False
    )

    print(
        "Metriken gespeichert unter:"
    )

    print(results_file)

    print(
        "\nVorhersagen gespeichert unter:"
    )

    print(predictions_file)


# ============================================================
# 14. Feature Importance speichern
# ============================================================

def save_feature_importance(
        model,
        feature_names
):

    print("\n==============================")
    print("FEATURE IMPORTANCE")
    print("==============================")

    importance_df = pd.DataFrame({

        "Feature":
            feature_names,

        "Importance":
            model.feature_importances_
    })

    importance_df = (
        importance_df
        .sort_values(
            by="Importance",
            ascending=False
        )
        .reset_index(drop=True)
    )

    importance_file = (
        TABLES_DIR /
        "xgboost_feature_importance.csv"
    )

    importance_df.to_csv(
        importance_file,
        index=False
    )

    print(
        "Die 10 wichtigsten Features:"
    )

    print(
        importance_df.head(10)
    )

    print(
        "\nFeature Importance gespeichert unter:"
    )

    print(importance_file)


# ============================================================
# 15. Grafik erstellen
# ============================================================

def plot_predictions(
        dates_test,
        y_test,
        y_pred,
        number_of_points=300
):

    print("\n==============================")
    print("GRAFIK ERSTELLEN")
    print("==============================")

    number_of_points = min(
        number_of_points,
        len(y_test)
    )

    plt.figure(
        figsize=(12, 5)
    )

    plt.plot(
        dates_test.iloc[:number_of_points],
        y_test.iloc[:number_of_points],
        label="Tatsächlicher Stromverbrauch"
    )

    plt.plot(
        dates_test.iloc[:number_of_points],
        y_pred[:number_of_points],
        label="Prognose XGBoost"
    )

    plt.xlabel(
        "Zeit"
    )

    plt.ylabel(
        "Energieverbrauch [Wh]"
    )

    plt.title(
        "Tatsächlicher Energieverbrauch "
        "und XGBoost-Prognose"
    )

    plt.legend()

    plt.grid(True)

    plt.xticks(
        rotation=45
    )

    plt.tight_layout()

    figure_file = (
        FIGURES_DIR /
        "xgboost_prediction_plot.png"
    )

    plt.savefig(
        figure_file,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        "Grafik gespeichert unter:"
    )

    print(figure_file)


# ============================================================
# 16. Hauptprogramm
# ============================================================

def main():

    print("\n====================================")
    print("XGBOOST - LASTPROGNOSE")
    print("====================================")

    # --------------------------------------------------------
    # Datensatz laden
    # --------------------------------------------------------

    df = load_dataset(
        CSV_FILE
    )

    # --------------------------------------------------------
    # Datensatz prüfen
    # --------------------------------------------------------

    check_dataset(
        df
    )

    # --------------------------------------------------------
    # Datum vorbereiten
    # --------------------------------------------------------

    df = prepare_date_column(
        df
    )

    # --------------------------------------------------------
    # Zeitmerkmale erzeugen
    # --------------------------------------------------------

    df = create_time_features(
        df
    )

    # --------------------------------------------------------
    # Lag-Features erzeugen
    # --------------------------------------------------------

    df = create_lag_features(
        df
    )

    # --------------------------------------------------------
    # Features und Zielvariable
    # --------------------------------------------------------

    X, y, dates = (
        define_features_and_target(
            df
        )
    )

    # --------------------------------------------------------
    # Trainings- und Testdaten
    # --------------------------------------------------------

    (
        X_train,
        X_test,
        y_train,
        y_test,
        dates_train,
        dates_test

    ) = split_train_test(

        X,
        y,
        dates,
        train_ratio=0.8
    )

    # --------------------------------------------------------
    # XGBoost trainieren
    # --------------------------------------------------------

    (
        model_xgb,
        training_time

    ) = train_xgboost(

        X_train,
        y_train
    )

    # --------------------------------------------------------
    # Vorhersage
    # --------------------------------------------------------

    (
        y_pred,
        prediction_time

    ) = make_predictions(

        model_xgb,
        X_test
    )

    # --------------------------------------------------------
    # Modell bewerten
    # --------------------------------------------------------

    results = evaluate_model(

        y_test,
        y_pred,
        training_time,
        prediction_time
    )

    # --------------------------------------------------------
    # Übersicht ausgeben
    # --------------------------------------------------------

    print("\n==============================")
    print("ERGEBNISSE ALS ÜBERSICHT")
    print("==============================")

    results_df = pd.DataFrame(
        [results]
    )

    print(
        results_df.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Ordner erstellen
    # --------------------------------------------------------

    create_results_folders()

    # --------------------------------------------------------
    # Ergebnisse speichern
    # --------------------------------------------------------

    save_results(

        results,
        dates_test,
        y_test,
        y_pred
    )

    # --------------------------------------------------------
    # Feature Importance
    # --------------------------------------------------------

    save_feature_importance(

        model_xgb,
        X.columns
    )

    # --------------------------------------------------------
    # Grafik erstellen
    # --------------------------------------------------------

    plot_predictions(

        dates_test,
        y_test,
        y_pred,
        number_of_points=300
    )

    print("\n====================================")
    print("XGBOOST ABGESCHLOSSEN")
    print("====================================")

    print(
        "Das Modell wurde trainiert, "
        "bewertet und gespeichert."
    )

    print(
        "\nBitte notiere dir insbesondere:"
    )

    print("- MAE")
    print("- RMSE")
    print("- R²")
    print("- Trainingszeit")
    print("- Vorhersagezeit")


# ============================================================
# Programm starten
# ============================================================

if __name__ == "__main__":
    main()
