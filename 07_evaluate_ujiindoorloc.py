"""STEP 7: evaluate the same k-NN locator on the public UJIIndoorLoc dataset.
Download from the UCI Machine Learning Repository (search: UJIIndoorLoc), then:
    python 07_evaluate_ujiindoorloc.py --train trainingData.csv --test validationData.csv
    python 07_evaluate_ujiindoorloc.py --selftest      (checks the code on FAKE data in the same format)
Also check the dataset page for its licence and the citation it asks for."""
import argparse
import numpy as np
import pandas as pd
from locator import KNNLocator, error_stats
from ujiindoorloc import load_ujiindoorloc

ap = argparse.ArgumentParser()
ap.add_argument("--train"); ap.add_argument("--test"); ap.add_argument("--selftest", action="store_true")
a = ap.parse_args()

if a.selftest:    # FAKE data in UJIIndoorLoc layout, made from our simulation. Only proves the code runs.
    rm, te = pd.read_csv("data/radio_map.csv"), pd.read_csv("data/test_set.csv")
    cols = [c for c in rm.columns if c.startswith("AP")]
    for name, d in (("results/_fake_train.csv", rm), ("results/_fake_test.csv", te)):
        f = d[cols].replace(-105.0, 100).rename(columns={c: f"WAP{c[2:]}" for c in cols})
        f["LONGITUDE"], f["LATITUDE"], f["FLOOR"], f["BUILDINGID"] = d.x_m, d.y_m, 0, 0
        f.to_csv(name, index=False)
    a.train, a.test = "results/_fake_train.csv", "results/_fake_test.csv"
    print("SELF-TEST on FAKE data (simulated, in UJIIndoorLoc format). Do not report these numbers.\n")
if not (a.train and a.test):
    raise SystemExit("Give --train and --test files (see the note at the top of this file) or use --selftest.")

Xtr, xytr, btr, ftr = load_ujiindoorloc(a.train); Xte, xyte, bte, fte = load_ujiindoorloc(a.test)
print(f"Train {Xtr.shape[0]} scans x {Xtr.shape[1]} access points | test {Xte.shape[0]} scans | "
      f"buildings {sorted(set(btr))} | floors {sorted(set(ftr))}")
zr, zt = btr * 10 + ftr, bte * 10 + fte
rows = []
for k in (1, 3, 5):
    pos, zone = KNNLocator(k).fit(Xtr, xytr, zr).predict(Xte)
    err = np.linalg.norm(pos - xyte, axis=1)
    rows.append({"k": k, **error_stats(err), "building_acc_pct": 100 * float(((zone // 10) == bte).mean()),
                 "floor_acc_pct": 100 * float((zone == zt).mean())})
res = pd.DataFrame(rows).round(2); print(res.to_string(index=False))
if not a.selftest: res.to_csv("results/ujiindoorloc_results.csv", index=False)
