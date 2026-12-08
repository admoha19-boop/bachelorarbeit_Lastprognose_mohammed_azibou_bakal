from pathlib import Path
import pandas as pd
import csv
import shutil


# 1. Dateipfade


PROJECT_ROOT = Path(__file__).resolve().parent

TEST_FILE = PROJECT_ROOT / "data" / "bochum_test.csv"

SOURCE_FILE = PROJECT_ROOT / "data" / "bochum_lastprofile_clean.csv"


# 2. Korrekten H0-Wert ermitteln


source_df = pd.read_csv(SOURCE_FILE)

correct_h0 = pd.to_numeric(
    source_df["H0"], errors="raise"
).iloc[-1]

print("Korrekter H0-Wert:", correct_h0)


# 3. Testdatei einlesen

with open(TEST_FILE, "r", encoding="utf-8-sig", newline="") as file:
    rows = list(csv.reader(file))

header = rows[0]

print("Erwartete Spalten:", len(header))


# 4. Fehlerhafte Zeile finden und korrigieren

matches = [
    i for i, row in enumerate(rows)
    if (
        len(row) == 24
        and row[0].strip() == "23:45:00"
        and row[1].strip() == "23"
        and row[2].strip() == "45"
    )
]

if len(matches) != 1:
    raise ValueError(
        f"Erwartet wurde genau eine fehlerhafte Zeile, "
        f"gefunden: {len(matches)}"
    )

index = matches[0]
row = rows[index]

print("\nVorher:")
print("Anzahl Felder:", len(row))
print("Erste Werte:", row[:5])

# Fehlenden H0-Wert ergänzen
# Unvollständiges Datum ersetzen
corrected_row = [
    str(correct_h0),
    "2025-12-31 23:45:00"
] + row[1:]

if len(corrected_row) != len(header):
    raise ValueError("Spaltenanzahl nach Korrektur stimmt nicht.")

rows[index] = corrected_row

print("\nNachher:")
print("Anzahl Felder:", len(corrected_row))
print("Erste Werte:", corrected_row[:5])


# 5. Gesamte CSV-Struktur prüfen

invalid_rows = [
    i + 1
    for i, row in enumerate(rows)
    if len(row) != len(header)
]

if invalid_rows:
    raise ValueError(
        f"Weitere fehlerhafte CSV-Zeilen: {invalid_rows[:10]}"
    )


# 6. Sicherung und Speicherung

BACKUP_FILE = TEST_FILE.with_name(
    "bochum_test_backup_vor_korrektur.csv"
)

if not BACKUP_FILE.exists():
    shutil.copy2(TEST_FILE, BACKUP_FILE)

with open(TEST_FILE, "w", encoding="utf-8-sig", newline="") as file:
    writer = csv.writer(file)
    writer.writerows(rows)

print("\nCSV-Datei erfolgreich korrigiert.")


# 7. Abschließende Kontrolle

df = pd.read_csv(TEST_FILE)

pd.to_numeric(df["H0"], errors="raise")

print("\n====================================")
print("VALIDIERUNG")
print("====================================")

print("Anzahl Zeilen:", len(df))
print("Anzahl Spalten:", len(df.columns))
print("Alle H0-Werte sind numerisch.")

print("\nLetzter Datensatz:")
print(df.tail(1).to_string(index=False))

print("\nKorrektur erfolgreich abgeschlossen.")