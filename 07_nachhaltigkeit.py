from pathlib import Path
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from codecarbon import OfflineEmissionsTracker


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

CODECARBON_DIR = (
    RESULTS_DIR
    / "codecarbon"
)

RESULT_FILE = (
    TABLES_DIR
    / "nachhaltigkeitsvergleich.csv"
)

TARGET_COLUMN = "H0"


# 2. Anzahl der Wiederholungen

# Training mehrfach durchführen,
# damit die Energiemessung stabiler wird
TRAIN_REPETITIONS = 5

# Die Vorhersage dauert nur wenige Millisekunden.
# Deshalb wird sie häufiger wiederholt.
PREDICTION_REPETITIONS = 500


# 3. Ergebnisordner erstellen

def create_folders():

    TABLES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    CODECARBON_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n==============================")
    print("ERGEBNISORDNER")
    print("==============================")

    print("Tabellen:")
    print(TABLES_DIR)

    print("\nGrafiken:")
    print(FIGURES_DIR)

    print("\nCodeCarbon:")
    print(CODECARBON_DIR)


# 4. Trainings- und Testdaten laden

def load_datasets():

    print("\n==============================")
    print("DATENSÄTZE LADEN")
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

    print("Trainingsdaten:")
    print(train_df.shape)

    print("\nTestdaten:")
    print(test_df.shape)

    return train_df, test_df


# 5. Features und Zielvariable vorbereiten

def prepare_features(
        train_df,
        test_df
):

    print("\n==============================")
    print("FEATURES VORBEREITEN")
    print("==============================")

    if TARGET_COLUMN not in train_df.columns:
        raise ValueError(
            f"Die Zielvariable '{TARGET_COLUMN}' "
            "wurde nicht gefunden."
        )

    # Zielvariable
    y_train = train_df[
        TARGET_COLUMN
    ].copy()

    y_test = test_df[
        TARGET_COLUMN
    ].copy()

    # Zeitstempel und Zielvariable
    # werden nicht als direkte Features verwendet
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

    # Nur numerische Variablen verwenden
    X_train = X_train.select_dtypes(
        include=[np.number]
    )

    # Sicherstellen, dass Testdaten
    # dieselben Features besitzen
    X_test = X_test[
        X_train.columns
    ]

    print("Anzahl verwendeter Features:")
    print(X_train.shape[1])

    print("\nTrainingsdaten:")
    print(X_train.shape)

    print("\nTestdaten:")
    print(X_test.shape)

    return (
        X_train,
        X_test,
        y_train,
        y_test
    )


# 6. Random-Forest-Modell erstellen

def create_random_forest():

    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    )

    return model


# 7. XGBoost-Modell erstellen

def create_xgboost():

    model = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    )

    return model


# 8. CodeCarbon Tracker erstellen

def create_tracker(project_name):

    tracker = OfflineEmissionsTracker(

        project_name=project_name,

        # Deutschland
        country_iso_code="DEU",

        # Messung jede Sekunde
        measure_power_secs=1,

        # Nur aktueller Python-Prozess
        tracking_mode="process",

        output_dir=str(
            CODECARBON_DIR
        ),

        output_file="emissions.csv",

        log_level="error"
    )

    return tracker


# 9. Training messen

def measure_training(
        model_name,
        model_function,
        X_train,
        y_train
):

    print("\n====================================")
    print(f"{model_name.upper()} - TRAINING")
    print("====================================")

    tracker = create_tracker(
        f"{model_name}_Training"
    )

    tracker.start()

    start_time = time.perf_counter()

    model = None

    for repetition in range(
        TRAIN_REPETITIONS
    ):

        print(
            f"Training "
            f"{repetition + 1}/"
            f"{TRAIN_REPETITIONS}"
        )

        # Für jede Wiederholung
        # neues Modell erzeugen
        model = model_function()

        model.fit(
            X_train,
            y_train
        )

    end_time = time.perf_counter()

    # CodeCarbon beenden
    tracker.stop()

    total_time = (
        end_time - start_time
    )

    # CodeCarbon Ergebnisse
    emission_data = (
        tracker.final_emissions_data
    )

    total_energy_kwh = (
        emission_data.energy_consumed
    )

    total_emissions_kg = (
        emission_data.emissions
    )

    # Durchschnitt pro Training
    average_time = (
        total_time
        / TRAIN_REPETITIONS
    )

    average_energy_kwh = (
        total_energy_kwh
        / TRAIN_REPETITIONS
    )

    average_emissions_kg = (
        total_emissions_kg
        / TRAIN_REPETITIONS
    )

    # Umrechnung für bessere Lesbarkeit
    average_energy_wh = (
        average_energy_kwh
        * 1000
    )

    average_emissions_g = (
        average_emissions_kg
        * 1000
    )

    print("\n------------------------------")
    print("DURCHSCHNITT PRO TRAINING")
    print("------------------------------")

    print(
        f"Rechenzeit:"
        f" {average_time:.4f} s"
    )

    print(
        f"Energieverbrauch:"
        f" {average_energy_kwh:.10f} kWh"
    )

    print(
        f"Energieverbrauch:"
        f" {average_energy_wh:.6f} Wh"
    )

    print(
        f"CO2-Emissionen:"
        f" {average_emissions_kg:.10f} kg CO2eq"
    )

    print(
        f"CO2-Emissionen:"
        f" {average_emissions_g:.6f} g CO2eq"
    )

    return (
        model,
        average_time,
        average_energy_kwh,
        average_emissions_kg
    )


# 10. Vorhersage messen

def measure_prediction(
        model_name,
        model,
        X_test
):

    print("\n====================================")
    print(f"{model_name.upper()} - VORHERSAGE")
    print("====================================")

    tracker = create_tracker(
        f"{model_name}_Prediction"
    )

    tracker.start()

    start_time = time.perf_counter()

    y_pred = None

    for repetition in range(
        PREDICTION_REPETITIONS
    ):

        y_pred = model.predict(
            X_test
        )

    end_time = time.perf_counter()

    tracker.stop()

    total_time = (
        end_time - start_time
    )

    emission_data = (
        tracker.final_emissions_data
    )

    total_energy_kwh = (
        emission_data.energy_consumed
    )

    total_emissions_kg = (
        emission_data.emissions
    )

    # Durchschnitt pro Vorhersage
    average_time = (
        total_time
        / PREDICTION_REPETITIONS
    )

    average_energy_kwh = (
        total_energy_kwh
        / PREDICTION_REPETITIONS
    )

    average_emissions_kg = (
        total_emissions_kg
        / PREDICTION_REPETITIONS
    )

    # Umrechnung
    average_energy_wh = (
        average_energy_kwh
        * 1000
    )

    average_emissions_g = (
        average_emissions_kg
        * 1000
    )

    print("\n------------------------------")
    print("DURCHSCHNITT PRO VORHERSAGE")
    print("------------------------------")

    print(
        f"Rechenzeit:"
        f" {average_time:.6f} s"
    )

    print(
        f"Energieverbrauch:"
        f" {average_energy_kwh:.12f} kWh"
    )

    print(
        f"Energieverbrauch:"
        f" {average_energy_wh:.8f} Wh"
    )

    print(
        f"CO2-Emissionen:"
        f" {average_emissions_kg:.12f} kg CO2eq"
    )

    print(
        f"CO2-Emissionen:"
        f" {average_emissions_g:.8f} g CO2eq"
    )

    return (
        y_pred,
        average_time,
        average_energy_kwh,
        average_emissions_kg
    )


# 11. Ergebnisse zusammenfassen

def create_result(
        model_name,
        training_time,
        training_energy,
        training_emissions,
        prediction_time,
        prediction_energy,
        prediction_emissions
):

    # Gesamter Energieverbrauch
    total_energy_kwh = (
        training_energy
        + prediction_energy
    )

    # Gesamte CO2-Emission
    total_emissions_kg = (
        training_emissions
        + prediction_emissions
    )

    # Umrechnung in Wh
    training_energy_wh = (
        training_energy
        * 1000
    )

    prediction_energy_wh = (
        prediction_energy
        * 1000
    )

    total_energy_wh = (
        total_energy_kwh
        * 1000
    )

    # Umrechnung in Gramm CO2eq
    training_emissions_g = (
        training_emissions
        * 1000
    )

    prediction_emissions_g = (
        prediction_emissions
        * 1000
    )

    total_emissions_g = (
        total_emissions_kg
        * 1000
    )

    result = {

        "Modell":
            model_name,

        "Trainingszeit_s":
            training_time,

        "Training_Energie_kWh":
            training_energy,

        "Training_Energie_Wh":
            training_energy_wh,

        "Training_CO2_kg":
            training_emissions,

        "Training_CO2_g":
            training_emissions_g,

        "Vorhersagezeit_s":
            prediction_time,

        "Vorhersage_Energie_kWh":
            prediction_energy,

        "Vorhersage_Energie_Wh":
            prediction_energy_wh,

        "Vorhersage_CO2_kg":
            prediction_emissions,

        "Vorhersage_CO2_g":
            prediction_emissions_g,

        "Gesamt_Energie_kWh":
            total_energy_kwh,

        "Gesamt_Energie_Wh":
            total_energy_wh,

        "Gesamt_CO2_kg":
            total_emissions_kg,

        "Gesamt_CO2_g":
            total_emissions_g
    }

    return result


# 12. Ergebnisse speichern

def save_results(results):

    print("\n==============================")
    print("ERGEBNISSE SPEICHERN")
    print("==============================")

    results_df = pd.DataFrame(
        results
    )

    results_df.to_csv(
        RESULT_FILE,
        index=False
    )

    print("\nNachhaltigkeitsvergleich:")

    display_columns = [
        "Modell",
        "Trainingszeit_s",
        "Training_Energie_Wh",
        "Training_CO2_g",
        "Vorhersagezeit_s",
        "Vorhersage_Energie_Wh",
        "Vorhersage_CO2_g",
        "Gesamt_Energie_Wh",
        "Gesamt_CO2_g"
    ]

    print(
        results_df[
            display_columns
        ].to_string(
            index=False
        )
    )

    print("\nErgebnisse gespeichert unter:")
    print(RESULT_FILE)


# 13. Grafik - Trainingszeit

def plot_training_time(results_df):

    plt.figure(
        figsize=(7, 5)
    )

    bars = plt.bar(
        results_df["Modell"],
        results_df["Trainingszeit_s"]
    )

    plt.xlabel(
        "Modell"
    )

    plt.ylabel(
        "Trainingszeit [s]"
    )

    plt.title(
        "Vergleich der Trainingszeit"
    )

    plt.grid(
        axis="y",
        alpha=0.3
    )

    # Zahlen über den Balken
    for bar in bars:

        value = bar.get_height()

        plt.text(
            bar.get_x()
            + bar.get_width() / 2,
            value,
            f"{value:.3f}",
            ha="center",
            va="bottom"
        )

    plt.tight_layout()

    output_file = (
        FIGURES_DIR
        / "vergleich_trainingszeit.png"
    )

    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        "Trainingszeit-Grafik gespeichert:"
    )

    print(output_file)


# 14. Grafik - Energieverbrauch

def plot_energy_consumption(results_df):

    plt.figure(
        figsize=(7, 5)
    )

    bars = plt.bar(
        results_df["Modell"],
        results_df["Gesamt_Energie_Wh"]
    )

    plt.xlabel(
        "Modell"
    )

    plt.ylabel(
        "Energieverbrauch [Wh]"
    )

    plt.title(
        "Vergleich des Energieverbrauchs"
    )

    plt.grid(
        axis="y",
        alpha=0.3
    )

    for bar in bars:

        value = bar.get_height()

        plt.text(
            bar.get_x()
            + bar.get_width() / 2,
            value,
            f"{value:.6f}",
            ha="center",
            va="bottom"
        )

    plt.tight_layout()

    output_file = (
        FIGURES_DIR
        / "vergleich_energieverbrauch.png"
    )

    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        "Energie-Grafik gespeichert:"
    )

    print(output_file)


# 15. Grafik - CO2-Emissionen

def plot_co2_emissions(results_df):

    plt.figure(
        figsize=(7, 5)
    )

    bars = plt.bar(
        results_df["Modell"],
        results_df["Gesamt_CO2_g"]
    )

    plt.xlabel(
        "Modell"
    )

    plt.ylabel(
        "CO$_2$-Emissionen [g CO$_2$eq]"
    )

    plt.title(
        "Vergleich der CO$_2$-Emissionen"
    )

    plt.grid(
        axis="y",
        alpha=0.3
    )

    for bar in bars:

        value = bar.get_height()

        plt.text(
            bar.get_x()
            + bar.get_width() / 2,
            value,
            f"{value:.6f}",
            ha="center",
            va="bottom"
        )

    plt.tight_layout()

    output_file = (
        FIGURES_DIR
        / "vergleich_co2_emissionen.png"
    )

    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        "CO2-Grafik gespeichert:"
    )

    print(output_file)


# 16. Alle Grafiken erstellen

def create_sustainability_plots(results):

    print("\n==============================")
    print("GRAFIKEN ERSTELLEN")
    print("==============================")

    results_df = pd.DataFrame(
        results
    )

    plot_training_time(
        results_df
    )

    plot_energy_consumption(
        results_df
    )

    plot_co2_emissions(
        results_df
    )


# 17. Hauptprogramm

def main():

    print("\n====================================")
    print("NACHHALTIGKEITSBEWERTUNG")
    print("RANDOM FOREST VS. XGBOOST")
    print("====================================")

    # --------------------------------------------------------
    # Ordner erstellen
    # --------------------------------------------------------

    create_folders()

    # --------------------------------------------------------
    # Daten laden
    # --------------------------------------------------------

    train_df, test_df = (
        load_datasets()
    )

    # --------------------------------------------------------
    # Features vorbereiten
    # --------------------------------------------------------

    (
        X_train,
        X_test,
        y_train,
        y_test

    ) = prepare_features(
        train_df,
        test_df
    )


    # RANDOM FOREST

    (
        rf_model,
        rf_training_time,
        rf_training_energy,
        rf_training_emissions

    ) = measure_training(

        "Random Forest",
        create_random_forest,
        X_train,
        y_train
    )


    (
        rf_pred,
        rf_prediction_time,
        rf_prediction_energy,
        rf_prediction_emissions

    ) = measure_prediction(

        "Random Forest",
        rf_model,
        X_test
    )


    rf_result = create_result(

        "Random Forest",

        rf_training_time,
        rf_training_energy,
        rf_training_emissions,

        rf_prediction_time,
        rf_prediction_energy,
        rf_prediction_emissions
    )


    # XGBOOST

    (
        xgb_model,
        xgb_training_time,
        xgb_training_energy,
        xgb_training_emissions

    ) = measure_training(

        "XGBoost",
        create_xgboost,
        X_train,
        y_train
    )


    (
        xgb_pred,
        xgb_prediction_time,
        xgb_prediction_energy,
        xgb_prediction_emissions

    ) = measure_prediction(

        "XGBoost",
        xgb_model,
        X_test
    )


    xgb_result = create_result(

        "XGBoost",

        xgb_training_time,
        xgb_training_energy,
        xgb_training_emissions,

        xgb_prediction_time,
        xgb_prediction_energy,
        xgb_prediction_emissions
    )


    # Ergebnisse zusammenfassen

    results = [
        rf_result,
        xgb_result
    ]



    # Ergebnisse speichern


    save_results(
        results
    )


    # Grafiken erstellen


    create_sustainability_plots(
        results
    )


    print("\n====================================")
    print("NACHHALTIGKEITSPRÜFUNG ABGESCHLOSSEN")
    print("====================================")


# Programm starten

if __name__ == "__main__":
    main()