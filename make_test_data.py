"""Régénère les fichiers de test (données SIMULÉES). Created by Sabir Mgalles."""
import csv
from pathlib import Path

import numpy as np

from config import COPPER_CLASSES, FIBER_CLASSES, RADIO_CLASSES
from core import radio_trend
from core.features import COPPER_BASE
from data_generator import (simulate_copper_line, simulate_fiber_link, simulate_history, simulate_radio_kpi,
                            simulate_rx_history)

OUT = Path(__file__).parent / "test_data"
j = lambda a: " ".join(f"{v:.3f}" for v in a)


def write(name, rows):
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(2026)
    copper, fiber, radio = [], [], []
    for i, lab in enumerate(COPPER_CLASSES * 2):
        rec, tr = simulate_copper_line(lab, rng)
        h = simulate_history("degrading" if lab in ("oxidation", "bad_splice") else "stable", rng)
        copper.append({"id": f"CU-T{i + 1:02d}", **{k: round(float(rec[k]), 4) for k in COPPER_BASE}, "tdr": j(tr),
                       "historique_snr": j(h["snr_db"]), "historique_att": j(h["attenuation_db"]),
                       "historique_crc": j(h["crc_errors_per_min"]), "verite": lab})
    for i, lab in enumerate(FIBER_CLASSES * 2):
        rec, tr = simulate_fiber_link(lab, rng)
        h = simulate_rx_history("degrading" if lab in ("macrobend", "dirty_connector") else "stable", rng)
        fiber.append({"id": f"FO-T{i + 1:02d}",
                      **{k: round(float(rec[k]), 4) for k in ("expected_length_m", "fiber_att_db_km", "lambda_ratio",
                                                             "rx_power_dbm", "tx_power_dbm")},
                      "otdr": j(tr), "historique_rx": j(h["rx_dbm"]), "verite": lab})
    for i, lab in enumerate(RADIO_CLASSES * 2):
        kpi = simulate_radio_kpi(lab, i % 3, rng)
        hist = radio_trend.simulate("degrading" if lab == "interference" else "stable", rng)
        hist += kpi["sinr_db"] - hist[-5:].mean()
        radio.append({"id": f"RAN-T{i + 1:02d}", **{k: round(float(v), 3) for k, v in kpi.items() if k != "label"},
                      "historique_sinr": j(hist), "verite": lab})
    write("cuivre.csv", copper)
    write("fibre.csv", fiber)
    write("radio.csv", radio)
    write("erreur_volontaire.csv", [{**radio[0], "sinr_db": "abc"}])


if __name__ == "__main__":
    main()
