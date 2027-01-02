# Development of AI-Powered Indoor Navigation System for Academic Buildings

## Software and Datasets – Review 2

Target building: Pearl Research Park (PRP), VIT Vellore.
Scope: Floor 3 only (106 nodes, 109 edges).

All PRP Wi-Fi and walking data are simulated.
Public dataset evaluation is performed separately.

## Run Order

    pip install -r requirements.txt
    python check_everything.py
    python 01_test_routing.py
    python 02_generate_data.py
    python 03_evaluate_localisation.py
    python 04_experiments.py
    python 05_evaluate_fusion.py
    python 06_demo.py --at 305 --to 324 --phone B
    python 07_evaluate_ujiindoorloc.py --train trainingData.csv --test validationData.csv --building 2 --floor 3

## Software Components

| Task | Script / File |
|---|---|
| SW1 – System checks | check_everything.py |
| SW2 – Building graph | indoor_graph.py, graph_tools.py |
| SW3 – Routing | 01_test_routing.py |
| SW4 – Simulated and public datasets | wifi_sim.py, 02_generate_data.py, ujiindoorloc.py, 07_evaluate_ujiindoorloc.py |
| SW5 – Localisation and experiments | locator.py, 03_evaluate_localisation.py, 04_experiments.py |
| SW6 – End-to-end demo | 06_demo.py |
| SW7 – Sensor fusion | fusion.py, 05_evaluate_fusion.py |
| SW8 – Application mock-up | app_mockup/ |

## Scale Estimation

The initial SCALE of 0.05 was revised to 0.095 metres per drawing unit using approximate satellite-based measurements.
Physical calibration is pending.

## Simulated Results

- System checks: 9/9 passed.
- Routing: A* and Dijkstra matched on all 14 tested routes.
- Radio map: 261 reference points, 1,305 scans.
- Test dataset: 300 scans.
- Best tested k in primary localisation evaluation: 9.
- Mean localisation error: 5.27 m.
- Median error: 3.95 m.
- 90th percentile error: 10.51 m.
- Within 5 m: 55.67%.
- Access point experiment: 3 APs (17.99 m), 15 APs (4.04 m).
- Average route-level RMSE: Wi-Fi 6.45 m, motion 9.14 m, fusion 4.47 m.
- End-to-end demo: routes generated successfully in all three tests.

## Public Dataset – UJIIndoorLoc

- Selected building: Building 2, Floor 3.
- Training scans: 2,709.
- Official validation scans: 40.
- Access point columns: 520.
- Access points heard: 178.
- Best tested k: 5.
- Mean localisation error: 10.74 m.

The public dataset evaluation is independent of the PRP simulation SCALE and K.

Citation: Torres-Sospedra et al. (2014), UJIIndoorLoc,
UCI Machine Learning Repository.
https://doi.org/10.24432/C5MS59

## Important Notes and Limitations

- The floor plan and satellite-based scale are approximate.
- Access point positions, RSSI and walking data are simulated.
- A* and Dijkstra expand the same number of nodes in the tested graph.
- Multi-floor navigation is outside the current scope.
- Sensor fusion does not outperform both individual methods on every route.
- Localisation uncertainty can cause incorrect graph node snapping.
- The application mock-up is not connected to the Python backend.
- Room 321B uses graph node ID 321b.
- Public dataset results are not measurements collected inside PRP.

## Project Status

SW1–SW8 software implementation and public dataset evaluation are completed.

Physical calibration, real Wi-Fi measurements, real walking experiments and real-world validation are pending.

Results: results/
Screenshots: docs/Screenshots/
Demo video: docs/Videos/end_to_end_demo.mp4