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

def load_datasets():

    print("\n==============================")
    print("TRAININGS- UND TESTDATEN LADEN")
    print("==============================")

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(
            f"Trainingsdatei wurde nicht gefunden:\n"
            f"{TRAIN_FILE}"
        )

    if not TEST_FILE.exists():
        raise FileNotFoundError(
            f"Testdatei wurde nicht gefunden:\n"
            f"{TEST_FILE}"
        )

    train_df = pd.read_csv(TRAIN_FILE)
    test_df = pd.read_csv(TEST_FILE)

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


# 3. Features und Zielvariable vorbereiten

def prepare_features(
        train_df,
        test_df
):

    print("\n==============================")
    print("FEATURES UND ZIELVARIABLE")
    print("==============================")

    y_train = train_df[
        TARGET_COLUMN
    ].copy()

    y_test = test_df[
        TARGET_COLUMN
    ].copy()

    dates_test = test_df[
        "Zeitstempel"
    ].copy()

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

    X_train = X_train.select_dtypes(
        include=[np.number]
    )

    X_test = X_test[
        X_train.columns
    ]

    print("Anzahl Features:")
    print(X_train.shape[1])

    print("\nX_train:")
    print(X_train.shape)

    print("X_test:")
    print(X_test.shape)

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        dates_test
    )


# 4. XGBoost-Modell trainieren

def train_xgboost(
        X_train,
        y_train
):

    print("\n==============================")
    print("XGBOOST TRAINIEREN")
    print("==============================")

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

    start_time = time.time()

    model.fit(
        X_train,
        y_train
    )

    end_time = time.time()

    training_time = (
        end_time - start_time
    )

    print(
        "XGBoost-Modell wurde trainiert."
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
        end_time - start_time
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

    mae = mean_absolute_error(
        y_test,
        y_pred
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            y_pred
        )
    )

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
        "Modell": "XGBoost",
        "Zielvariable": TARGET_COLUMN,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Trainingszeit_s": training_time,
        "Vorhersagezeit_s": prediction_time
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

    results_df = pd.DataFrame(
        [results]
    )

    results_file = (
        TABLES_DIR
        / "xgboost_results.csv"
    )

    results_df.to_csv(
        results_file,
        index=False
    )

    predictions_df = pd.DataFrame({
        "Zeitstempel":
            dates_test.values,

        "H0_tatsaechlich":
            y_test.values,

        "H0_xgboost":
            y_pred
    })

    predictions_file = (
        TABLES_DIR
        / "xgboost_predictions.csv"
    )

    predictions_df.to_csv(
        predictions_file,
        index=False
    )

    print(
        "Kennzahlen gespeichert:"
    )

    print(results_file)

    print(
        "\nVorhersagen gespeichert:"
    )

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
        / "xgboost_feature_importance.csv"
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
        label="XGBoost-Prognose"
    )

    plt.xlabel(
        "Zeit"
    )

    plt.ylabel(
        "Arbeit [kWh]"
    )

    plt.title(
        "H0-Lastprofil Bochum: "
        "Tatsächliche Werte und XGBoost-Prognose"
    )

    plt.legend()

    plt.grid(True)

    plt.xticks(
        rotation=45
    )

    plt.tight_layout()

    figure_file = (
        FIGURES_DIR
        / "xgboost_h0_prediction.png"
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
    print("SCHRITT 6")
    print("XGBOOST - BOCHUM H0")
    print("====================================")

    train_df, test_df = (
        load_datasets()
    )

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

    (
        model,
        training_time

    ) = train_xgboost(
        X_train,
        y_train
    )

    (
        y_pred,
        prediction_time

    ) = make_predictions(
        model,
        X_test
    )

    results = evaluate_model(
        y_test,
        y_pred,
        training_time,
        prediction_time
    )

    # XGBOOST - KONTROLLE VOR DER GRAFIK

    from sklearn.metrics import (
        mean_absolute_error,
        mean_squared_error,
        r2_score
    )
    import numpy as np

    print("\n====================================")
    print("KONTROLLE XGBOOST - BOCHUM H0")
    print("====================================")

    mae_xgb = mean_absolute_error(y_test, y_pred)
    rmse_xgb = np.sqrt(mean_squared_error(y_test, y_pred))
    r2_xgb = r2_score(y_test, y_pred)

    print(f"MAE  : {mae_xgb:.4f}")
    print(f"RMSE : {rmse_xgb:.4f}")
    print(f"R²   : {r2_xgb:.4f}")

    # XGBoost-Grafiken erzeugen
    plot_bochum_figures(
        TEST_FILE,
        y_test,
        y_pred,
        model_name="XGBoost"
    )

    plot_bochum_figures(
        TEST_FILE,
        y_test,
        y_pred,
        model_name="XGBoost"
    )
    create_result_folders()

    save_results(
        results,
        dates_test,
        y_test,
        y_pred
    )

    save_feature_importance(
        model,
        X_train.columns
    )

    plot_predictions(
        dates_test,
        y_test,
        y_pred
    )

    print("\n====================================")
    print("XGBOOST ABGESCHLOSSEN")
    print("====================================")


# Programm starten

if __name__ == "__main__":
    main()