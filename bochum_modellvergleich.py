"""Nach Random Forest und XGBoost ausführen, um die Bochum-H0-Vergleichsgrafik zu erstellen."""
from pathlib import Path
from visualisierung_bochum import plot_bochum_comparison

if __name__ == "__main__":
    plot_bochum_comparison(project_root=Path(__file__).resolve().parent)
