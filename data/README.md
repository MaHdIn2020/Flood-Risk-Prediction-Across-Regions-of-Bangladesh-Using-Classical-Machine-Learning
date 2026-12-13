# Dataset Instructions (`data/`)

This project uses the public station-level Bangladesh meteorological flood dataset released by **Gauhar, Das, and Moury (2021)**:

- **Source Repository:** [github.com/n-gauhar/Flood-prediction](https://github.com/n-gauhar/Flood-prediction)
- **Expected Raw File:** `data/FloodPrediction.csv` (not redistributed here; download directly from the upstream repository)
- **Included Metadata:** [`station_division_mapping.csv`](station_division_mapping.csv) — verified mapping of all `33` Bangladesh Meteorological Department (BMD) stations to the `8` administrative divisions, coastal flags, record counts, and flood prevalence (`20,544` station-month rows, `1948–2013`).

## Expected Raw CSV Schema (`19` Columns)

| Column | Description |
| :--- | :--- |
| `Sl` | Row index |
| `Station_Names` | BMD weather station name (`33` unique stations) |
| `Year`, `Month` | Observation year (`1948–2013`) and calendar month (`1–12`) |
| `Max_Temp`, `Min_Temp` | Monthly maximum and minimum temperature (°C) |
| `Rainfall` | Monthly total rainfall (mm) |
| `Relative_Humidity` | Monthly mean relative humidity (%) |
| `Wind_Speed` | Monthly mean wind speed |
| `Cloud_Coverage` | Monthly mean cloud coverage |
| `Bright_Sunshine` | Monthly mean bright sunshine hours |
| `Station_Number` | BMD numeric station ID |
| `X_COR`, `Y_COR` | Projected station coordinates |
| `LATITUDE`, `LONGITUDE`, `ALT` | Geographic latitude, longitude, and station altitude |
| `Period` | Combined `Year.Month` identifier |
| `Flood?` | Binary flood indicator (`1` = flood; blank/`NaN` = no flood, mapped to `0` during preparation) |
