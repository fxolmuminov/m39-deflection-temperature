# Temperature correction of lever-arm deflections (road M-39) and type A/B asphalt mixtures

Data and code for the paper

> B. Qurbonov, F. Xolmuminov, S. Tilakov, D. Tashev, M. Xudayberdiev,
> "Statistical Modelling and Cross-Validation of the Temperature Dependence of Asphalt Pavement Deflection in a Hot Climate."

## Contents

| File | Description |
|---|---|
| `data/field_deflections_M39.csv` | 17 lever-arm (TsNIL MADI) deflections, road M-39, km 830–840, 8 and 10 July 2018: surface temperature, dial readings l1 and l2, deflection, modulus as recorded |
| `data/lab_mixtures_A_B.csv` | Properties of grade I fine-grained dense hot asphalt concrete, types A and B (GOST 12801-98 tests, GOST 9128-2013 requirements) |
| `data/cost_inputs.csv` | Prices and layer dimensions for the cost comparison (1 km × 9 m × 5 cm layer; masses from the densities in `lab_mixtures_A_B.csv`) |
| `deflection_analysis.py` | Full computational procedure |

## Procedure

1. Input checks: l1 − l2 against the recorded deflection; modulus recomputed as E = pD(1 − μ²)/l (p = 0.6 MPa, D = 360 mm, μ = 0.3).
2. Models M1 (ln l = a + βT), M2 (+ series level), M3 (+ series × temperature interaction) and their linear counterparts M2L and M3L fitted by least squares.
3. Model comparison on the deflection scale: R², AIC (with the Jacobian term for log models), RMSE and leave-one-out RMSE (mm).
4. 95 % intervals of β from Student's t and from 10 000 bootstrap resamples within series (fixed seed); bootstrap intervals for the corrected modulus and for the temperature at which 0.69 mm is reached; number of readings needed for ±20 % and ±10 % precision of β.
5. Correction to 20 °C, K_T = exp[−β(T − 20)], corrected deflection and modulus, temperature at which the allowable deflection is reached (within the measured range only).
6. Sensitivity to the doubtful record (point 17) and comparison with the LTPP wheel-path correction for asphalt thicknesses of 8–18 cm.
7. Laboratory ratios R20/R50, R0/R50 and cost comparison.

## Running

```bash
pip install -r requirements.txt
python deflection_analysis.py
```

The script writes `results/` (tables as CSV and `summary.json`) and `figures/` (400 dpi PNG).

## Licence

Code: MIT. Data: CC BY 4.0. Please cite the paper and this archive (see `CITATION.cff`).
