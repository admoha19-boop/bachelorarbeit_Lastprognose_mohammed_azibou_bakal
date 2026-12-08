"""Wissenschaftliche Grafiken für Bochumer H0-Lastprognose (15-Minuten-Daten).

Benötigt: pandas, numpy, matplotlib, scikit-learn.
Dieses Modul trainiert KEIN Modell und verändert keine Vorhersagewerte.

In 05_random_forest.py / 06_xgboost.py nach der Testvorhersage aufrufen:

    from visualisierung_bochum import plot_bochum_figures
    plot_bochum_figures(TEST_FILE, y_test, y_pred, model_name="Random Forest")

Nach beiden Modellläufen optional Vergleichsgrafik:

    from visualisierung_bochum import plot_bochum_comparison
    plot_bochum_comparison()

Die Eingabedatei bochum_test.csv und die Vorhersage-Vektoren müssen
unverändert dieselben Zeilen in derselben Reihenfolge repräsentieren.
"""

from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")  # PNG/PDF-Export ohne inkompatibles PyCharm-Fenster
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BLUE = "#225378"
ORANGE = "#D46A3B"
GREEN = "#2B8A72"
INK = "#263445"
GRID = "#E5EAF0"
GREY = "#66758A"


def _slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def _plot_style(ax):
    ax.set_facecolor("white")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for edge in ["top", "right"]:
        ax.spines[edge].set_visible(False)
    for edge in ["left", "bottom"]:
        ax.spines[edge].set_color("#C9D3DF")
    ax.tick_params(colors=INK, labelsize=9)


def _save(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ["png", "pdf"]:
        output = folder / f"{name}.{ext}"
        fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
        print("Gespeichert:", output)
    plt.close(fig)


def _extract_dates(test_file):
    test_file = Path(test_file)
    if not test_file.exists():
        raise FileNotFoundError(f"Testdatei nicht gefunden: {test_file}")
    df = pd.read_csv(test_file, encoding="utf-8-sig")
    candidate_names = [
        "date", "datetime", "timestamp", "datum", "zeitstempel",
        "datum_zeit", "date_time", "zeitpunkt", "time",
    ]
    mapping = {str(c).strip().lower(): c for c in df.columns}
    for name in candidate_names:
        if name in mapping:
            column = mapping[name]
            dates = pd.to_datetime(df[column].astype(str).str.strip(), errors="coerce")
            if dates.isna().any():
                raise ValueError(f"Zeitspalte '{column}' enthält ungültige Werte.")
            return pd.DatetimeIndex(dates), column

    # Falls die Spalte anders heißt, die zweite CSV-Spalte nur dann nutzen,
    # wenn sie eindeutig als ISO-Datum/Uhrzeit erkennbar ist.
    if df.shape[1] >= 2:
        candidate = df.iloc[:, 1].astype(str).str.strip()
        if candidate.str.match(r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}").all():
            dates = pd.to_datetime(candidate, errors="raise")
            return pd.DatetimeIndex(dates), df.columns[1]
    raise ValueError(
        f"Keine Datumsspalte gefunden. Verfügbare Spalten: {df.columns.tolist()}. "
        "Ergänze den Spaltennamen in _extract_dates() oder übergib den Zeitvektor direkt."
    )


def plot_bochum_figures(test_file, y_test, y_pred, *, model_name,
                        project_root=None, unit="H0-Lastwert"):
    """Erstellt vier Bochuм-H0-Diagramme, PNG+PDF, und Vorhersage-CSV.

    test_file: Pfad zur bochum_test.csv, die das Modell tatsächlich nutzte.
    y_test, y_pred: 1D-Werte in genau derselben Reihenfolge wie test_file.
    model_name: z.B. 'Random Forest' oder 'XGBoost'.
    unit: Achsentext, ggf. nach Prüfung des Datensatzes anpassen.
    """
    dates, date_column = _extract_dates(test_file)
    actual = np.asarray(y_test, dtype=float).reshape(-1)
    pred = np.asarray(y_pred, dtype=float).reshape(-1)

    if not (len(dates) == len(actual) == len(pred)):
        raise ValueError(
            f"Längen stimmen nicht überein: CSV={len(dates)}, "
            f"y_test={len(actual)}, y_pred={len(pred)}. "
            "Zeilen wurden vermutlich vor der Vorhersage gefiltert. "
            "Verwende die exakt zu y_test gehörenden Zeitstempel."
        )
    if len(actual) < 2:
        raise ValueError("Mindestens zwei Messpunkte erforderlich.")
    if not (np.isfinite(actual).all() and np.isfinite(pred).all()):
        raise ValueError("Ist-/Prognosewerte enthalten NaN oder Inf.")
    if dates.isna().any() or not dates.is_monotonic_increasing:
        raise ValueError("Datumsspalte enthält fehlende oder unsortierte Zeitstempel.")

    base = (Path(project_root) if project_root else Path(test_file).resolve().parent.parent)
    figure_dir = base / "results" / "bochum" / "figures"
    table_dir = base / "results" / "bochum" / "tables"
    figure_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    slug = _slug(model_name) + "_h0"
    mae = float(mean_absolute_error(actual, pred))
    rmse = float(np.sqrt(mean_squared_error(actual, pred)))
    r2 = float(r2_score(actual, pred))
    residuals = actual - pred  # positives Residuum: Unterschätzung

    predictions = pd.DataFrame({
        "date": dates, "y_true": actual, "y_pred": pred,
        "residual_ist_minus_prognose": residuals,
    })
    predictions.to_csv(table_dir / f"{slug}_predictions.csv", index=False)
    pd.DataFrame([{
        "Modell": model_name, "Datensatz": "Bochum H0",
        "Anzahl_Testpunkte": len(actual), "MAE": mae, "RMSE": rmse, "R2": r2
    }]).to_csv(table_dir / f"{slug}_metrics.csv", index=False)

    # 24-Stunden-Detail und 7-Tage-Verlauf: echte Zeitachse statt Zeilenindex.
    for duration, suffix, description in [
        (pd.Timedelta(days=1), "detail_24h", "24-Stunden-Detail"),
        (pd.Timedelta(days=7), "verlauf_7tage", "7-Tage-Verlauf"),
    ]:
        mask = dates < dates[0] + duration
        fig, ax = plt.subplots(figsize=(12.4, 4.9), facecolor="white")
        ax.plot(dates[mask], actual[mask], label="Tatsächlicher H0-Lastwert",
                color=BLUE, lw=1.6)
        ax.plot(dates[mask], pred[mask], label=f"Prognose {model_name}",
                color=ORANGE, lw=1.4, alpha=0.95)
        ax.set_title(f"Bochumer H0-Lastprofil – {description} | {model_name}",
                     loc="left", color=INK, fontweight="bold", fontsize=13, pad=14)
        ax.set_xlabel("Zeitpunkt")
        ax.set_ylabel(unit)
        ax.legend(loc="upper right", frameon=False, fontsize=9)
        if suffix == "detail_24h":
            ax.xaxis.set_major_locator(mdates.HourLocator(interval=3))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m. %H:%M"))
        else:
            ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m."))
        _plot_style(ax)
        fig.autofmt_xdate(rotation=25, ha="right")
        fig.text(0.12, .015,
                 f"{int(mask.sum())} Messpunkte · Viertelstundenwerte · Originaldaten (nicht geglättet)",
                 fontsize=8.5, color=GREY)
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        _save(fig, figure_dir, f"{slug}_{suffix}")

    # Ist-Soll-Plot mit vollständigem Testdatensatz.
    fig, ax = plt.subplots(figsize=(7.6, 6.4), facecolor="white")
    ax.scatter(actual, pred, s=12, alpha=0.22, color=BLUE,
               edgecolors="none", rasterized=True)
    smallest = float(min(actual.min(), pred.min()))
    largest = float(max(actual.max(), pred.max()))
    margin = max((largest - smallest) * 0.05, 0.01)
    ax.plot([smallest - margin, largest + margin],
            [smallest - margin, largest + margin],
            "--", color=ORANGE, lw=1.3, label="Ideale Prognose")
    ax.set_xlim(smallest - margin, largest + margin)
    ax.set_ylim(smallest - margin, largest + margin)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"Tatsächlicher Wert ({unit})")
    ax.set_ylabel(f"Prognostizierter Wert ({unit})")
    ax.set_title(f"Ist-Soll-Vergleich – Bochum H0 | {model_name}",
                 loc="left", color=INK, fontweight="bold", fontsize=13, pad=14)
    ax.text(.04, .96, f"MAE = {mae:.3f}\nRMSE = {rmse:.3f}\nR² = {r2:.4f}",
            va="top", transform=ax.transAxes, fontsize=10,
            bbox={"facecolor": "white", "edgecolor": GRID, "boxstyle": "round,pad=.5"})
    ax.legend(loc="lower right", frameon=False)
    _plot_style(ax)
    fig.tight_layout()
    _save(fig, figure_dir, f"{slug}_ist_soll")

    # Fehlerverteilung, auf der gesamte Testsatz basiert.
    fig, ax = plt.subplots(figsize=(10, 5), facecolor="white")
    ax.hist(residuals, bins=45, color=BLUE, alpha=.84,
            edgecolor="white", linewidth=.4)
    ax.axvline(0, color=ORANGE, linestyle="--", lw=1.5, label="Fehler = 0")
    ax.axvline(float(residuals.mean()), color=GREEN, lw=1.4,
               label=f"Mittlerer Fehler = {residuals.mean():.3f}")
    ax.set_xlabel(f"Residuum (Ist − Prognose), {unit}")
    ax.set_ylabel("Anzahl Testzeitpunkte")
    ax.set_title(f"Verteilung der Prognosefehler – Bochum H0 | {model_name}",
                 loc="left", color=INK, fontweight="bold", fontsize=13, pad=14)
    ax.legend(frameon=False)
    _plot_style(ax)
    fig.tight_layout()
    _save(fig, figure_dir, f"{slug}_fehlerverteilung")

    print(f"{model_name} | Bochum H0 | MAE={mae:.4f}, RMSE={rmse:.4f}, R²={r2:.4f}")
    print("Test-Zeitstempelspalte:", date_column)
    print("Grafikordner:", figure_dir)
    return predictions


def plot_bochum_comparison(project_root=None, unit="H0-Lastwert"):
    """Optionale zusätzliche Grafik: Beide Modelle vs. Ist auf derselben Zeitachse.

    Erst nach plot_bochum_figures() in BEIDEN Modellen ausführen.
    """
    base = Path(project_root) if project_root else Path(__file__).resolve().parent
    table_dir = base / "results" / "bochum" / "tables"
    figure_dir = base / "results" / "bochum" / "figures"
    rf_file = table_dir / "random_forest_h0_predictions.csv"
    xgb_file = table_dir / "xgboost_h0_predictions.csv"
    if not rf_file.exists() or not xgb_file.exists():
        raise FileNotFoundError(
            "Bitte zuerst beide Modelle mit plot_bochum_figures() ausführen. "
            f"Fehlende Datei: {[str(p) for p in [rf_file, xgb_file] if not p.exists()]}"
        )
    rf = pd.read_csv(rf_file)
    xgb = pd.read_csv(xgb_file)
    if len(rf) != len(xgb) or not rf["date"].equals(xgb["date"]):
        raise ValueError("RF und XGBoost verwenden unterschiedliche Testzeitpunkte: kein fairer Vergleich.")
    if not np.allclose(rf["y_true"].to_numpy(), xgb["y_true"].to_numpy(), rtol=0, atol=1e-9):
        raise ValueError("RF und XGBoost haben abweichende Zielwerte: Datenbasis prüfen.")
    dates = pd.DatetimeIndex(pd.to_datetime(rf["date"]))
    mask = dates < dates[0] + pd.Timedelta(days=1)
    fig, ax = plt.subplots(figsize=(12.6, 5), facecolor="white")
    ax.plot(dates[mask], rf.loc[mask, "y_true"], label="Tatsächlicher H0-Wert", color=BLUE, lw=1.75)
    ax.plot(dates[mask], rf.loc[mask, "y_pred"], label="Random Forest", color=ORANGE, lw=1.5)
    ax.plot(dates[mask], xgb.loc[mask, "y_pred"], label="XGBoost", color=GREEN, lw=1.4)
    ax.set_title("Bochum H0 – Modellvergleich über 24 Stunden", loc="left",
                 fontweight="bold", color=INK, fontsize=13, pad=14)
    ax.set_xlabel("Zeitpunkt")
    ax.set_ylabel(unit)
    ax.legend(frameon=False)
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m. %H:%M"))
    _plot_style(ax)
    fig.autofmt_xdate(rotation=25, ha="right")
    fig.tight_layout()
    _save(fig, figure_dir, "bochum_h0_random_forest_vs_xgboost_24h")
    print("Modellvergleich erfolgreich erstellt.")


if __name__ == "__main__":
    # Kann nach zwei vollständigen Modellläufen auch allein gestartet werden.
    plot_bochum_comparison()
