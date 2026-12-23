# Software and datasets part: Floor 3 indoor navigation (Review 2)

Everything here runs on YOUR graph (indoor_graph.py / indoor_graph.json, Floor 3, 106 nodes, 109 edges).
All Wi-Fi and walking data is SIMULATED. Label it that way on slides.

## Run order (each step is one script)
    pip install -r requirements.txt
    python check_everything.py              # 9 self-tests; all should say PASS
    python 01_test_routing.py               # graph health + 14 routes, A* vs Dijkstra, sample directions
    python 02_generate_data.py              # radio map, test set, walking traces, floor map picture
    python 03_evaluate_localisation.py      # k-NN error in metres per phone
    python 04_experiments.py                # change one setting at a time (about 10 seconds)
    python 05_evaluate_fusion.py            # Wi-Fi only vs motion only vs Kalman fusion
    python 06_demo.py --at 305 --to 324 --phone B     # end-to-end demo
    python 07_evaluate_ujiindoorloc.py --train trainingData.csv --test validationData.csv

## Which review-guide task each step covers
| Guide task | Script / file |
|---|---|
| SW2 Building graph, SW3 routing | graph_tools.py, 01_test_routing.py |
| SW4 Radio map / data | wifi_sim.py, 02_generate_data.py (simulated), ujiindoorloc.py + 07 (public) |
| SW5 Localisation and evaluation | locator.py, 03_evaluate_localisation.py |
| Experiments (paper material) | 04_experiments.py |
| SW7 Step detection and Kalman | fusion.py, 05_evaluate_fusion.py |
| SW6 End-to-end demo | 06_demo.py |

## The code is meant to be read
k-NN (locator.py), step detection and the Kalman filter (fusion.py) are written in plain NumPy and checked
against scikit-learn and SciPy in check_everything.py. config.py holds every setting.

## Important notes
1. **UJIIndoorLoc could not be downloaded here** (no access to the UCI site from this environment). Download
   trainingData.csv and validationData.csv yourselves from the UCI Machine Learning Repository, check the licence and the
   requested citation, and run script 07. It was tested only on FAKE data in the same format (--selftest), so its
   numbers on the real dataset are not known yet.
2. **Assumptions you must fix:** SCALE = 0.05 m per drawing unit (measure a real corridor); access point positions
   (config.py AP_NODES); noise, drift and phone offsets. Change them in config.py and re-run.
3. **One floor only:** nodes have no floor number, so multi-floor routing and the floor classifier are not exercised
   on Floor 3. The stairs-free option runs but has no effect, because stairs are dead ends here.
4. **A* vs Dijkstra:** they give identical routes and expand the same number of nodes, because the floor has only 4 loops
   (almost a single corridor). Do not claim A* is faster on this graph.
5. **Reference spacing experiment:** spacing of 3, 5 and 8 m gives identical results because most graph edges are shorter
   than 3 m, so the reference points are just the graph nodes.
6. **Room 321 / 321b:** both nodes are kept until the label is confirmed.
7. Routing check: A* matches your own astar() in indoor_graph.py on every route tested.

## Results of the included run (seed 42, simulated)
Localisation (k = 7): mean 2.60 m, median 2.07 m, 90th percentile 5.24 m, 89% within 5 m.
Strongest effects in the experiments: number of access points (3 APs: 7.7 m, 15 APs: 2.0 m), phone offset (-8 dB: 5.3 m),
scan noise and stale-map drift. Fusion beats Wi-Fi only on the 102 m and 64 m routes, not on the two short routes.
These show how the method behaves in a model, not how the real building behaves.

## Using real measurements later
Keep the same CSV columns (radio_map.csv: point_id, x_m, y_m, nearest_node, scan_no, AP01..APn; test_set.csv: test_id, device,
x_m, y_m, nearest_node, AP01..APn) and scripts 03 to 06 run unchanged on real data.
