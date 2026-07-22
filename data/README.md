# Data layout

The spectra are not distributed with this repository.

Place the five CSV files under `data/` using either of these layouts:

```text
data/
|-- source1/S2_05.csv
|-- source2/S2_10.csv
|-- source3/S2_15.csv
|-- target1/S2_20.csv
`-- target2/S2_25.csv
```

or:

```text
data/
|-- 5mm.csv
|-- 10mm.csv
|-- 15mm.csv
|-- 20mm.csv
`-- 25mm.csv
```

Each file must contain the same unique sample IDs and these columns:

- `number`: sample ID used to align measurements across distances.
- `distance`: sensor-sample distance in millimetres.
- `Al2O3/%`: regression target.
- 125 spectral channels in the columns following the 14 metadata columns.

The loader checks sample-ID alignment before training. CSV and spreadsheet files
under `data/` are excluded by `.gitignore`.

