from pathlib import Path
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from visualisierung_bochum import plot_bochum_figures
# 1. Projektpfade

PROJECT_ROOT = Path(__file__).resolve().parent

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

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
)

TABLES_DIR = (
    RESULTS_DIR
    / "tables"
)

FIGURES_DIR = (
    RESULTS_DIR
    / "figures"
)

TARGET_COLUMN = "H0"


# 2. Trainings- und Testdaten laden

#=============================

import csv

def diagnose_csv(file_path):

    print("\n====================================")
    print("CSV-FEHLERANALYSE")
    print("====================================")

    print("Untersuchte Datei:", file_path)

    with open(file_path, "r", encoding="utf-8-sig", newline="") as file:

        reader = csv.reader(file, delimiter=",")

        for line_number, row in enumerate(reader, start=1):

            if line_number == 1:
                print("\nSpalten in der Kopfzeile:", len(row))

            if 6870 <= line_number <= 6874:
                print(f"\nZeile {line_number}")
                print("Anzahl der Felder:", len(row))
                print("Inhalt:", row)
def load_datasets():

    print("\n==============================")
    print("TRAININGS- UND TESTDATEN LADEN")
    print("==============================")

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(
            f"Trainingsdatei wurde nicht gefunden:\n"
            f"{TRAIN_FILE}\n\n"
            "Bitte zuerst 04_train_test_split.py ausführen."
        )

    if not TEST_FILE.exists():
        raise FileNotFoundError(
            f"Testdatei wurde nicht gefunden:\n"
            f"{TEST_FILE}\n\n"
            "Bitte zuerst 04_train_test_split.py ausführen."
        )

    train_df = pd.read_csv(
        TRAIN_FILE
    )

    test_df = pd.read_csv(
        TEST_FILE
    )

    # Zeitstempel wieder als Datum/Zeit einlesen
    train_df["Zeitstempel"] = pd.to_datetime(
        train_df["Zeitstempel"],
        errors="coerce"
    )

    test_df["Zeitstempel"] = pd.to_datetime(
        test_df["Zeitstempel"],
        errors="coerce"
    )

    print("Trainingsdaten:")
    print(train_df.shape)

    print("\nTestdaten:")
    print(test_df.shape)

    return train_df, test_df


# 3. Features und Zielvariable trennen

def prepare_features(
        train_df,
        test_df
):

    print("\n==============================")
    print("FEATURES UND ZIELVARIABLE")
    print("==============================")

    if TARGET_COLUMN not in train_df.columns:
        raise ValueError(
            f"Zielvariable '{TARGET_COLUMN}' "
            "wurde nicht gefunden."
        )

    # Zielvariable
    y_train = train_df[
        TARGET_COLUMN
    ].copy()

    y_test = test_df[
        TARGET_COLUMN
    ].copy()

    # Zeitstempel separat speichern
    dates_test = test_df[
        "Zeitstempel"
    ].copy()

    # Zeitstempel und Zielvariable
    # dürfen nicht direkt in X enthalten sein
    columns_to_drop = [
        "Zeitstempel",
        TARGET_COLUMN
    ]

    X_train = train_df.drop(
        columns=columns_to_drop
    )

    X_test = test_df.drop(
        columns=columns_to_drop
    )

    # Nur numerische Features verwenden
    X_train = X_train.select_dtypes(
        include=[np.number]
    )

    X_test = X_test[
        X_train.columns
    ]

    print("Anzahl Features:")
    print(X_train.shape[1])

    print("\nVerwendete Features:")

    for feature in X_train.columns:
        print("-", feature)

    print("\nX_train:")
    print(X_train.shape)

    print("X_test:")
    print(X_test.shape)

    print("y_train:")
    print(y_train.shape)

    print("y_test:")
    print(y_test.shape)

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        dates_test
    )


# 4. Random Forest trainieren

def train_random_forest(
        X_train,
        y_train
):

    print("RANDOM FOREST TRAINIEREN")


    model = RandomForestRegressor(

        # Anzahl der Entscheidungsbäume
        n_estimators=200,

        # Gleiche Ergebnisse bei jedem Durchlauf
        random_state=42,

        # Alle verfügbaren CPU-Kerne verwenden
        n_jobs=-1
    )

    start_time = time.time()

    model.fit(
        X_train,
        y_train
    )

    end_time = time.time()

    training_time = (
        end_time
        - start_time
    )

    print(
        "Random-Forest-Modell wurde trainiert."
    )

    print(
        f"Trainingszeit: "
        f"{training_time:.4f} Sekunden"
    )

    return model, training_time


# 5. Vorhersage durchführen

def make_predictions(
        model,
        X_test
):

    print("\n==============================")
    print("VORHERSAGE DURCHFÜHREN")
    print("==============================")

    start_time = time.time()

    y_pred = model.predict(
        X_test
    )

    end_time = time.time()

    prediction_time = (
        end_time
        - start_time
    )

    print(
        "Vorhersage wurde durchgeführt."
    )

    print(
        f"Vorhersagezeit: "
        f"{prediction_time:.4f} Sekunden"
    )

    return (
        y_pred,
        prediction_time
    )


# 6. Modell bewerten

def evaluate_model(
        y_test,
        y_pred,
        training_time,
        prediction_time
):

    print("\n==============================")
    print("MODELL BEWERTEN")
    print("==============================")


    # Mean Absolute Error
    mae = mean_absolute_error(
        y_test,
        y_pred
    )

    # Root Mean Squared Error
    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            y_pred
        )
    )

    # Bestimmtheitsmaß
    r2 = r2_score(
        y_test,
        y_pred
    )

    print(
        f"MAE  : {mae:.4f}"
    )

    print(
        f"RMSE : {rmse:.4f}"
    )

    print(
        f"R²   : {r2:.4f}"
    )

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
            "Random Forest",

        "Zielvariable":
            TARGET_COLUMN,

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


# 7. Ergebnisordner erstellen

def create_result_folders():

    TABLES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


# 8. Ergebnisse speichern


def save_results(
        results,
        dates_test,
        y_test,
        y_pred
):

    print("\n==============================")
    print("ERGEBNISSE SPEICHERN")
    print("==============================")

    # Kennzahlen speichern
    results_df = pd.DataFrame(
        [results]
    )

    results_file = (
        TABLES_DIR
        / "random_forest_results.csv"
    )

    results_df.to_csv(
        results_file,
        index=False
    )

    # Einzelne Vorhersagen speichern
    predictions_df = pd.DataFrame({
        "Zeitstempel":
            dates_test.values,

        "H0_tatsaechlich":
            y_test.values,

        "H0_random_forest":
            y_pred
    })

    predictions_file = (
        TABLES_DIR
        / "random_forest_predictions.csv"
    )

    predictions_df.to_csv(
        predictions_file,
        index=False
    )

    print("Kennzahlen gespeichert:")
    print(results_file)

    print("\nVorhersagen gespeichert:")
    print(predictions_file)


# 9. Feature Importance speichern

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

    print(
        "Die 10 wichtigsten Features:"
    )

    print(
        importance_df.head(10)
        .to_string(index=False)
    )

    importance_file = (
        TABLES_DIR
        / "random_forest_feature_importance.csv"
    )

    importance_df.to_csv(
        importance_file,
        index=False
    )


# 10. Prognosegrafik erstellen

def plot_predictions(
        dates_test,
        y_test,
        y_pred,
        number_of_points=672
):

    print("\n==============================")
    print("PROGNOSEGRAFIK ERSTELLEN")
    print("==============================")

    # 672 Viertelstunden entsprechen
    # ungefähr einer Woche

    number_of_points = min(
        number_of_points,
        len(y_test)
    )

    plt.figure(
        figsize=(13, 5)
    )

    plt.plot(
        dates_test.iloc[:number_of_points],
        y_test.iloc[:number_of_points],
        label="Tatsächlicher H0-Wert"
    )

    plt.plot(
        dates_test.iloc[:number_of_points],
        y_pred[:number_of_points],
        label="Random-Forest-Prognose"
    )

    plt.xlabel(
        "Zeit"
    )

    plt.ylabel(
        "Arbeit [kWh]"
    )

    plt.title(
        "H0-Lastprofil Bochum: "
        "Tatsächliche Werte und Random-Forest-Prognose"
    )

    plt.legend()

    plt.grid(True)

    plt.xticks(
        rotation=45
    )

    plt.tight_layout()

    figure_file = (
        FIGURES_DIR
        / "random_forest_h0_prediction.png"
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

    print(
        figure_file
    )


# 11. Hauptprogramm

def main():

    print("\n====================================")
    print("SCHRITT 5")
    print("RANDOM FOREST - BOCHUM H0")
    print("====================================")

    diagnose_csv(TEST_FILE)

    load_datasets()

    # Daten laden
    train_df, test_df = load_datasets()

    # Features und Zielvariable
    (
        X_train,
        X_test,
        y_train,
        y_test,
        dates_test

    ) = prepare_features(
        train_df,
        test_df
    )

    # Modell trainieren
    (
        model,
        training_time

    ) = train_random_forest(
        X_train,
        y_train
    )

    # Vorhersage
    (
        y_pred,
        prediction_time

    ) = make_predictions(
        model,
        X_test
    )

    # Bewertung
    results = evaluate_model(
        y_test,
        y_pred,
        training_time,
        prediction_time
    )

    from sklearn.metrics import (
        mean_absolute_error,
        mean_squared_error,
        r2_score
    )
    import numpy as np

    print("\nKONTROLLE VOR DER RF-GRAFIK")

    print("MAE:", mean_absolute_error(y_test, y_pred))
    print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
    print("R²:", r2_score(y_test, y_pred))


    plot_bochum_figures(
        TEST_FILE,
        y_test,
        y_pred,
        model_name="Random Forest"
    )
    # Ergebnisordner
    create_result_folders()

    # Ergebnisse speichern
    save_results(
        results,
        dates_test,
        y_test,
        y_pred
    )

    # Feature Importance
    save_feature_importance(
        model,
        X_train.columns
    )

    # Grafik
    plot_predictions(
        dates_test,
        y_test,
        y_pred
    )

    print("\n====================================")
    print("RANDOM FOREST ABGESCHLOSSEN")
    print("====================================")


# Programm starten

if __name__ == "__main__":
    main()