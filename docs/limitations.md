# RoadSafe System Limitations & Threats to Validity

## 1. Overview
RoadSafe is an academic research prototype developed to demonstrate explainable, spatial-temporal highway safety assessment. It is **not** an operational turn-by-turn navigation engine or emergency routing system. This document outlines the fundamental theoretical, methodological, and data limitations of the platform to prevent misinterpretation of its outputs.

---

## 2. Fundamental Epidemiological Limitations

### 2.1 Absence of Traffic Exposure Denominators (The Denominator Problem)
- **The Issue:** The incident datasets utilized by RoadSafe (Kaggle US Accidents, MoRTH/Zenodo Indian microdata, and Maharashtra Police RTI black spots) are **crash-only positive records**. They contain no continuous exposure data regarding vehicular traffic volume (Annual Average Daily Traffic / AADT, or Vehicle-Kilometers Traveled / VKT).
- **Consequence:** A highway segment or intersection with 100 recorded crashes and 1,000,000 daily vehicles has an individual crash rate of $10^{-4}$. Conversely, a rural junction with 10 crashes and 1,000 daily vehicles has an individual crash rate of $10^{-2}$ (100 times higher). Without traffic volume exposure, raw crash counts reflect traffic density rather than intrinsic geometric hazard.
- **System Safeguard:** RoadSafe explicitly labels spatial concentrations as `Empirical Crash Concentration`, never as per-vehicle crash probability.

### 2.2 Conditional Severity vs. Trip Collision Probability
- **The Issue:** RoadSafe's machine learning classifiers estimate the **conditional probability of severe impact delay given that a collision has occurred** ($P(\text{Severe} \mid \text{Crash})$).
- **Consequence:** Conflating $P(\text{Severe} \mid \text{Crash})$ with $P(\text{Crash} \mid \text{Trip})$ is a serious specification error in traffic safety epidemiology (Hauer 1997, Lord & Mannering 2010). A quiet, foggy country road might have a low collision rate but high conditional severity if a crash occurs.
- **System Safeguard:** The user interface explicitly clarifies that risk scores denote relative severity conditional on an incident, not the likelihood of getting into an accident.

---

## 3. Geographic Boundaries & Fail-Closed Domain Policy

### 3.1 Continental US Benchmark Boundary
- The calibrated machine learning model is trained strictly on Continental US interstate and state highway data where continuous GPS coordinates and standardized environmental features are available.
- **Support Surface Boundary:** Inference is strictly restricted to route segments that fall within **15.0 km of an empirical crash concentration cell** ($n \ge 30$).
- If a route's supported distance drops below 80%, the system flags it as partially supported or unsupported, returning null risk scores and clear warnings.

### 3.2 Indian Highway Fail-Closed Policy
- The Indian concessionaire microdata (Zenodo `10.5281/zenodo.7773156`) indexes accidents by linear concessionaire chainage markers (km markers on NH-9 and NH-2), **not surveyed geographic GPS coordinates**.
- Generating artificial GPS coordinates by linearly interpolating between arbitrary cities manufactures fictitious road vectors.
- Furthermore, our cross-corridor generalization experiments proved that models trained on one Indian highway collapse to near-random guessing on other highways (ROC-AUC 0.50–0.54).
- **System Safeguard:** Indian route-level predictions strictly fail closed (`status: "unsupported"`, `risk_score: null`). Indian highway data is used exclusively for offline academic research and administrative RTI tracking.

---

## 4. Data Quality & Collection Drift

### 4.1 Temporal and Reporting Shifts Across US States
- In our temporal audit of the US dataset (2016–2023), **27 out of 49 states** exhibited significant temporal shifts in annual incident volumes (e.g. annual volume dropping below 30% of the state median or shifting by more than 3x between adjacent years).
- These shifts typically stem from changes in Department of Transportation sensor telemetry feeds, API integrations, or police reporting criteria rather than sudden physical changes in driving safety.
- While spatial rank stability across unflagged states remains high ($\rho = 0.8733$), users must understand that historical counts are subject to state-level collection artifacts.

### 4.2 Linear Concessionaire Chainage Inconsistencies
- Concessionaire records occasionally contain data entry errors. As documented in our audited `data/exclusion_ledger.csv`, 3 records had to be quarantined due to invalid years (year 2103) or out-of-bounds chainage markers exceeding the physical highway length.

---

## 5. Statistical & Surveillance Limitations

### 5.1 Regression to the Mean (RTM)
- Black spots on NH-52 were designated by highway authorities specifically because they exhibited abnormally high accident numbers in earlier years.
- Statistically, extreme observations naturally tend to drift closer to the long-term average in subsequent observation periods without any real infrastructure improvement.
- Observed declines in 3-year fatality counts cannot be uncritically attributed to administrative safety interventions.

### 5.2 Small Sample Power in Exact Hypothesis Tests
- Multi-year trend testing at individual black spots is severely constrained by small sample sizes ($N < 10$ events over 3 years).
- Under rigorous multiple testing control (Benjamini-Hochberg FDR $q = 0.10$), none of the 42 testable black spots achieve statistical significance. Lack of statistical significance does not imply an absence of danger; rather, it reflects insufficient statistical power to detect subtle trends over a 3-year window.

### 5.3 Static Historical Snapshots
- RoadSafe operates on offline historical datasets. It does **not** ingest live real-time traffic sensor feeds, active Doppler radar weather, or real-time road construction closures.
- Weather inputs represent user-selected scenarios (e.g., traveling under rain or snow) rather than live meteorological radar telemetry.

---

## 6. Summary of Safeguards
| Limitation | Threat to Validity | RoadSafe Technical Safeguard |
| :--- | :--- | :--- |
| **No AADT Traffic Volume** | Conflates traffic density with physical road danger | Labeled as `Empirical Concentration`, not trip probability |
| **Crash-Only Dataset** | Conflates conditional severity with accident likelihood | Explicit UI disclosure: severity given an incident |
| **Unverified Indian GPS** | Fabricates false spatial coordinates on Indian routes | Fail-closed policy: `status: "unsupported"`, `risk_score: null` |
| **US Domain Boundaries** | Inaccurate extrapolation to unmonitored geographic areas | 3D KDTree 15 km support check; $<80\%$ support degrades/rejects |
| **State Collection Drift** | Historical sensor feed fluctuations across US states | Verified rank stability on stable states ($\rho = 0.8733$) |
| **Regression to the Mean** | False claims of black spot safety improvements | Formal RTM warnings; provisional status on RTI surveillance |
