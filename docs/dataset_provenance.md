# RoadSafe Highway Microdata Provenance & Geographic Audit

## 1. Verified Source Attribution

- **Primary Publication:** Humera Khanum, Rajiv Garg, and Mohammad Faheem (2023). *Data for Accident Severity Prediction Modelling for Indian Highways Case Study*. F1000Research, 12:494.
- **Data Repository:** Zenodo Digital Object Identifier: [`10.5281/zenodo.7773156`](https://doi.org/10.5281/zenodo.7773156).
- **Raw File Name:** `Accdataset_hk_PS_BAEL_Combined.csv` ($N = 3,253$ rows, SHA-256 `96cb0e5d66b5b3064ce46871346426a0d285f03a99cea5d8654fb1306121a675`).

### Disproven Legacy Attribution
The legacy attribution in earlier drafts of this repository to 'IIT Roorkee / Parida' is **empirically disproved and incorrect**. The published research microdata was curated and published by Khanum, Garg, and Faheem (2023).

## 2. Highway Corridor Provenance by Chainage

The incident microdata indexes collision locations solely by linear highway milestone chainage markers (in kilometres), not by surveyed GPS latitude and longitude.

| Highway Road Identifier | Concessionaire Section | National Highway | Geographic Corridor | Verified Chainage Range | Incident Records |
| :---: | :--- | :---: | :--- | :---: | :---: |
| **PS** | Pune-Solapur Road Development Co. Ltd. (PSRDCL) | **NH-9** | Maharashtra (Pune to Solapur) | Km 144.40 to Km 249.00 | 1396 |
| **BAEL** | Barwa Adda Expressway Limited (BAEL) | **NH-2** | Jharkhand / West Bengal (Barwa Adda to Panagarh) | Km 398.24 to Km 521.12 | 1854 |
| **Unassigned** | Code 2 incidents outside validated concession limits | — | Outside concession chainage bounds | Outside PS/BAEL bounds | 0 |
| **Corrupt Chainage** | Non-numeric entries or milestone entries > 1,000 km | — | Unusable milestone entry | — | 0 |
| **Total** | All rows in Zenodo raw release | — | Both corridors combined | — | 3253 |

## 3. Absence of Surveyed Road Geometry & Map Rendering Prohibition

1. **No Geographic Coordinates in Dataset:** Neither PS nor BAEL incident rows contain latitude and longitude coordinates.
2. **Disproven Linear Splining:** Proportional coordinate interpolation between arbitrary cities generates fabricated road vectors and is scientifically invalid.
3. **Map Rendering Policy:** Incident records from PS and BAEL are strictly **prohibited from being drawn on geographic maps**. Only administrative RTI black spots with verified police GPS coordinates (NH-52) and benchmark US hotspot cells are rendered.
4. **Route Prediction Status:** Indian route-level predictive ML inference is explicitly disabled (`prediction_status: 'unsupported'`, `risk_score: null`) until official National Highways Authority of India (NHAI) Linear Reference System (LRS) road centreline vectors are acquired.
