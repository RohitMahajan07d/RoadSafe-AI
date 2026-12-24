# RoadSafe Scientific Methodology

## 1. Problem Statement & Epidemiological Context
Road accidents are a severe public health crisis globally and in India. According to the Ministry of Road Transport and Highways (MoRTH) *Road Accidents in India 2023* report:
- **4,80,583 road accidents** occurred in 2023 (a 4.2% increase from 2022).
- **1,72,890 fatalities** (474 deaths per day; 20 deaths every hour).
- **4,62,825 persons injured**.
- National Highways account for **24.8% of total fatalities** despite representing only 2.03% of the total road network.
- The 15–49 years productive age group represents 83.4% of total road fatalities.

While traditional navigation engines optimize purely for travel duration, RoadSafe was engineered to evaluate **route-level safety risks**, environmental hazards, and highway infrastructure danger zones before travel.

---

## 2. Research Architecture & Dual-Dataset Design
RoadSafe establishes a dual-dataset empirical architecture to address distinct technical and geographical research constraints:

```
+-----------------------------------------------------------------------------------+
|                              RoadSafe Architecture                                |
+-----------------------------------------------------------------------------------+
|                                                                                   |
|  [ Continental US Benchmark (500k Sample) ]    [ Indian Microdata & Police RTI ] |
|  - Continuous high-resolution GPS coords        - Zenodo 10.5281/zenodo.7773156   |
|  - 11,894-cell crash concentration surface      - 3,250 clean concessionaire rows |
|  - Equidistant ~1 km waypoint routing          - Linear chainage (Km markers)    |
|  - 3D Spherical KDTree (Scipy cKDTree)         - 47 NH-52 RTI black spots        |
|  - Calibrated XGBoost Impact Classifier         - Exact Multinomial Trend Tests   |
|  - TreeSHAP Directional Attribution             - Benjamini-Hochberg FDR (q=0.10) |
|         |                                              |                          |
|         v                                              v                          |
|  [ Operational Routing Engine ]                [ Offline Research & Surveillance] |
|  (Continental US Supported Corridors)          (Strict Fail-Closed on Live Routes)|
+-----------------------------------------------------------------------------------+
```

### 2.1 Continental US Benchmark Dataset
- **Source:** Sobhan Moosavi et al., *A Countrywide Traffic Accident Dataset* (2016–2023, 7.7M raw records).
- **Stratified Audit Sample:** 500,000 incidents sampled across 49 US states and DC, stratified by state and severity.
- **Role:** Powers the end-to-end operational spatial routing pipeline, 3D spherical nearest-neighbor spatial support surface indexing, equidistant route waypoint sampling, and calibrated high-impact delay severity classification with TreeSHAP explanations.

### 2.2 Indian Highway Concessionaire Microdata
- **Source:** Humera Khanum, R.K. Garg, M. Faheem (2023), Zenodo DOI `10.5281/zenodo.7773156`.
- **Audited Sample:** 3,250 clean incident records (3 corrupted rows quarantined in `data/exclusion_ledger.csv`) from MoRTH Form 1 standardized concessionaire reports:
  - Part 1: PSRDCL on NH-9 (Pune–Solapur, Maharashtra, Km 150.0–251.8, 1,397 rows).
  - Part 2: BAEL on NH-2 (Barwa-Adda–Panagarh, Jharkhand/West Bengal, Km 398.24–521.125, 1,853 rows).
- **Role:** Offline research baseline for traffic injury severity modeling and empirical factor analysis.
- **Fail-Closed Policy:** Because this dataset indexes crashes by linear concessionaire chainage markers without surveyed GPS road vectors, and lacks traffic volume exposure denominators (AADT/VKT), **Indian route-level ML predictions strictly fail closed at runtime** (`status: "unsupported"`, `risk_score: null`). Synthesizing artificial GPS coordinates or predicting uncalibrated trip risk on Indian highways is scientifically invalid.

### 2.3 Maharashtra Police RTI Highway Surveillance Data
- **Source:** Official Right to Information disclosures from the Maharashtra Highway Police (2023–2025).
- **Sample:** 47 designated accident black spots across 6 districts along National Highway 52 (Dhule–Aurangabad–Beed–Osmanabad).
- **Role:** Powers the administrative accountability surveillance dashboard using exact conditional multinomial trend testing and Benjamini-Hochberg FDR control.

---

## 3. Spatial Indexing & 3D Spherical KDTree
To evaluate spatial support for arbitrarily long, curved route polylines in sub-second API latency, RoadSafe projects geographic coordinates onto the 3D unit sphere and indexes them using a balanced $k$-d tree:

### 3.1 Unit Sphere Embedding
Given longitude $\phi$ and latitude $\theta$ in radians:
$$x = \cos(\theta) \cos(\phi), \quad y = \cos(\theta) \sin(\phi), \quad z = \sin(\theta)$$

All 11,894 empirical crash concentration cells are embedded as 3D Cartesian vectors $P = (x, y, z)$ and indexed via `scipy.spatial.cKDTree`.

### 3.2 Geodesic Distance Query
For any route waypoint query point $Q$:
1. The $k$-d tree retrieves the Euclidean 3D chord distance $c = \|P - Q\|_2$ to the nearest cell in $O(\log N)$ time.
2. The exact great-circle arc distance $d$ across the Earth's surface ($R = 6371.0\text{ km}$) is computed analytically:
$$d = R \cdot 2 \arcsin\left(\min\left(1.0, \; \frac{c}{2}\right)\right)$$

### 3.3 Equidistant Waypoint Sampling
Instead of naive index-based sub-sampling (`coords[::50]`), RoadSafe calculates cumulative Haversine distances along the OSRM route geometry and samples waypoints at strictly equidistant ~1.0 km intervals (up to a ceiling of 300 waypoints):
$$\Delta s \approx \max\left(1.0\text{ km}, \; \frac{\text{Route Length}}{300}\right)$$

### 3.4 Spatial Support Policy
A route waypoint is considered spatially supported if its distance to the nearest empirical concentration cell is $\le 15.0\text{ km}$.
The route support share is calculated as:
$$\text{Support Share} = \frac{\sum_{i \in \text{Supported}} \Delta s_i}{\text{Total Route Distance}}$$
- **Fully Supported ($\ge 80\%$):** Evaluates calibrated model inference and TreeSHAP attributions across all waypoints.
- **Partially Supported ($20\% - 80\%$):** Evaluates supported segments with explicit warnings regarding unmonitored segments.
- **Unsupported ($< 20\%$):** Returns HTTP 200 with `status: "unsupported"`, `confidence_level: "unsupported"`, and null metrics, preventing unverified extrapolations.

---

## 4. Empirical Crash Concentration Surface
To establish historical danger zones without circular model dependence, RoadSafe derives an empirical spatial concentration surface from historical crash records:

### 4.1 Discretization & Minimum Threshold
- **Resolution:** 0.1-degree regular spatial grid (~11.1 km latitude, ~8.5–10.0 km longitude across the US).
- **Filtering Threshold:** Cells with fewer than 30 total historical crashes ($n < 30$) are pruned to suppress small-sample Poisson noise.
- **Cell Count:** Out of 33,679 candidate cells with at least 1 crash, exactly **11,894 cells** meet the $n \ge 30$ threshold.

### 4.2 Empirical-Bayes Shrinkage
For each cell $i$, let $n_i$ denote total crashes and $y_i$ denote severe crashes. Rather than taking raw ratios $y_i / n_i$ (which fluctuate wildly for low $n_i$), an Empirical-Bayes shrinkage rate $\tilde{r}_i$ is estimated toward the regional empirical prior $\mu = \bar{y} / \bar{n}$:
$$\tilde{r}_i = w_i \left(\frac{y_i}{n_i}\right) + (1 - w_i) \mu, \quad \text{where } w_i = \frac{n_i}{n_i + K}$$
with shrinkage constant $K$ derived from marginal variance.

### 4.3 Temporal Rank Persistence
We rigorously tested whether empirical crash concentration reflects persistent spatial hazard or fleeting random fluctuations by holding out calendar years 2022–2023 against a 2016–2021 baseline:
- Evaluated across 9,890 qualifying baseline cells ($n_{P_1} \ge 30$).
- **Spearman Rank Correlation:** $\rho = 0.8326$ ($p < 10^{-300}$) across all states; $\rho = 0.8733$ across states with stable sensor reporting.
- **Concentration Lift:** The top 10% highest-ranked baseline cells captured **66.08% of all future 2022–2023 crashes** (a **6.61x concentration lift** over the 10.0% uniform baseline).

---

## 5. Machine Learning Pipeline & Split Protocol

### 5.1 Honest Split Protocol: State Partitioning
Early project drafts mistakenly claimed "spatial block cross-validation." In reality, grid-based block CV often splits highway corridors across boundaries. RoadSafe implements a rigorous **deterministic state-partitioned holdout protocol** (`data/splits/states.json`, SHA-256 `19554d79...`, random seed `20261028`):

| Partition | State Count | Member States | Records | Share | Purpose |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **FIT** | 32 | AL, AR, AZ, CA, DE, FL, GA, ID, KY, LA, MA, ME, MI, MO, MS, MT, ND, NJ, NM, NV, NY, OR, PA, RI, SC, UT, VA, VT, WA, WI, WV, WY | 362,634 | 72.53% | Model training and tree structure optimization. |
| **CAL** | 8 | CO, IN, NC, NE, NH, OH, OK, SD | 47,768 | 9.55% | Fitting the post-hoc probability calibrator. |
| **TEST** | 9 | CT, DC, IA, IL, KS, MD, MN, TN, TX | 89,598 | 17.92% | Held-out frozen evaluation partition locked under Rule R6. |

- **Zero Leakage:** $\text{FIT} \cap \text{CAL} = \emptyset$, $\text{FIT} \cap \text{TEST} = \emptyset$, $\text{CAL} \cap \text{TEST} = \emptyset$.
- The TEST partition represents 3 distinct US Census regions (Midwest, Northeast, South) and is evaluated only once by `scripts/final_evaluation.py`.

### 5.2 Model Selection: Calibrated XGBoost
- **Algorithm:** Gradient Boosted Decision Trees (`xgboost.XGBClassifier`) with depth 6, learning rate 0.05, 300 estimators, and balanced sample weighting.
- **Target:** High-Impact Traffic Delay (`Severity == 4` vs `Severity in [1, 2, 3]`).
- **Features (32 Total):** Waypoint coordinates (`Start_Lat`, `Start_Lng`), temporal cyclical features (`Hour`, `Month`, `DayOfWeek`, `IsNight`, `IsWeekend`), diurnal bins (Morning, Afternoon, Evening, Night), normalized weather categories (Clear, Rain, Snow, Fog, Cloudy, Other), temperature bins (Cold, Cool, Warm, Hot), and physical road infrastructure indicators (`Bump`, `Crossing`, `Give_Way`, `Junction`, `Railway`, `Roundabout`, `Station`, `Stop`, `Traffic_Signal`, etc.).

### 5.3 Sigmoid Platt Probability Calibration
Raw tree ensemble outputs on imbalanced classification tasks exhibit severe probability compression. RoadSafe fits a post-hoc Platt sigmoid calibrator exclusively on the independent **CAL partition** ($N = 47,768$):
$$P(\text{High Impact} \mid x) = \frac{1}{1 + \exp\left(-(A \cdot f(x) + B)\right)}$$

- **Uncalibrated Model:** Brier Score = 0.0249, Expected Calibration Error (ECE) = 0.0412.
- **Calibrated Model:** Brier Score = 0.0238, Expected Calibration Error (ECE) = 0.0145 (**64.8% reduction in ECE**).

---

## 6. Interpretability via TreeSHAP
To explain why a route segment exhibits elevated severity without producing ungrounded percentages, RoadSafe utilizes TreeSHAP (`shap.TreeExplainer`):
- **Exact Multi-Class Axis Slicing:** SHAP multi-class outputs are structured as 3D arrays $(N, M, C)$ where $C$ is the class index. RoadSafe extracts the high-impact class slice (Axis 2: $c = \text{high\_idx}$), ensuring correct sign and feature orientation.
- **Point-Specific Evaluation:** Every equidistant waypoint along the route evaluates its exact feature vector rather than falling back to the route origin.
- **Directional Presentation:** Factors are presented with signed contributions ($\phi_j > 0$ increases impact risk, $\phi_j < 0$ mitigates risk) and explicitly tagged as `observational association, not causal mechanism`.

---

## 7. Exact Statistical Surveillance: NH-52 RTI Black Spots
To evaluate multi-year fatality and accident trajectories across the 47 official black spots along NH-52 without relying on large-sample asymptotic assumptions:

### 7.1 Conditional Multinomial Exact Test
For each black spot with annual event counts $y = (x_{2023}, x_{2024}, x_{2025})$ and total $N = \sum x_i$:
- Under the null hypothesis $H_0$ of a constant Poisson incident rate over time, conditional on total count $N$, the count vector follows a multinomial distribution:
$$y \mid N \sim \text{Multinomial}(N, \; p), \quad \text{where } p = \left(\frac{1}{3}, \frac{1}{3}, \frac{1}{3}\right)$$
- The linear temporal trend statistic is defined as:
$$T = \sum_{t=0}^2 t \cdot x_t = x_{2024} + 2 x_{2025}, \quad E_{H_0}[T] = N$$
- The exact two-sided $p$-value is evaluated by complete combinatorial enumeration over all integer partitions of $N$:
$$p = \sum_{c \in \mathcal{C}: |T(c) - N| \ge |T_{\text{obs}} - N|} \frac{N!}{c_0! c_1! c_2!} \left(\frac{1}{3}\right)^N$$

### 7.2 Multiple Testing Control
Because 47 distinct locations are tested simultaneously, unadjusted $p$-values produce false positives. RoadSafe applies the **Benjamini-Hochberg procedure** to control the False Discovery Rate (FDR) at $q = 0.10$ across all testable sites ($N \ge 3$).

### 7.3 Exact Poisson Confidence Intervals
Exact 95% confidence intervals for 3-year event totals are derived via the Garwood Chi-square inversion:
$$\left[\frac{1}{2}\chi^2_{2N, \, 0.025}, \quad \frac{1}{2}\chi^2_{2(N+1), \, 0.975}\right]$$

---

## 8. Authentic Scientific Citations

1. **Ministry of Road Transport and Highways (2023):** *Road Accidents in India 2023*. Transport Research Wing, Government of India, New Delhi.
2. **Moosavi, S., Samavatian, M.H., Parthasarathy, S., & Ramnath, R. (2019):** "A Countrywide Traffic Accident Dataset." *arXiv preprint arXiv:1906.05409*.
3. **Khanum, H., Garg, R.K., & Faheem, M. (2023):** "Road Traffic Accident Microdata on Indian National Highways (NH-9 and NH-2)." *Zenodo*, DOI: `10.5281/zenodo.7773156`.
4. **Lundberg, S.M. & Lee, S.I. (2017):** "A Unified Approach to Interpreting Model Predictions." *Advances in Neural Information Processing Systems (NeurIPS 2017)*, 30:4765-4774.
5. **Platt, J. (1999):** "Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods." *Advances in Large Margin Classifiers*, 10(3):61-74.
6. **Benjamini, Y. & Hochberg, Y. (1995):** "Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing." *Journal of the Royal Statistical Society: Series B*, 57(1):289-300.
7. **Hauer, E. (1997):** *Observational Before-After Studies in Road Safety*. Pergamon Press, Elsevier Science, Oxford.
8. **Lord, D. & Mannering, F. (2010):** "The Statistical Analysis of Crash-Frequency Data: A Review and Assessment of Methodological Alternatives." *Transportation Research Part A: Policy and Practice*, 44(5):291-305.
