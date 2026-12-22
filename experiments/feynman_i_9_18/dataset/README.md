# Dataset: Feynman I.9.18 (Newtonian gravity)

Build it (streams the 2 GB public archive, keeps one 19 MB member):

```bash
python3 tools/fetch_dataset.py
```

- File: `dataset/feynman_i_9_18.csv`, 100,000 rows, header `x0..x8,y`.
- SHA-256: `f7177308f302b58b3ea8cef1ec89fd61a471f8c17c1d7d19d12b1697981ec944`.
- Source: <https://zenodo.org/records/21390410> (CC-BY-4.0), member
  `noise_0.000/pb004_I_9_18_data.csv`; underlying problem from Udrescu &
  Tegmark, *AI Feynman*, Sci. Adv. 6 (2020).
- Formula: `y = G*m1*m2 / ((x2-x1)^2 + (y2-y1)^2 + (z2-z1)^2)`.

| Column | Meaning | Range |
|---|---|---|
| x0, x1, x2 | m1, m2, G | 1 to 2 |
| x3, x5, x7 | x1, y1, z1 | 3 to 4 |
| x4, x6, x8 | x2, y2, z2 | 1 to 2 |
| y | force, dimensionless | 0.057 to 1.901 |

Checked: the formula reproduces `y` to a relative error of 4e-16, every `y` is
positive, and the mean-predictor MAE is 0.0945.
