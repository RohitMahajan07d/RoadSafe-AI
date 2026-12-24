# RoadSafe — Error Analysis

Based on the final evaluation on the 651-sample holdout test set (2026-09-11).

## Overall Performance

- **Total test samples:** 651
- **Correct predictions:** 302 (46.4%)
- **Errors:** 349 (53.6%)

While the overall accuracy is low (46.4%), it is substantially higher than the stratified random baseline (30.3%), indicating the model has learned genuine signal. However, predicting accident severity from environmental/road features without leaking post-accident outcomes is inherently challenging.

---

## Top Misclassification Pairs

| Actual Severity | Predicted Severity | Error Count |
|---|---|---|
| Minor Injury | Grievous Injury | 68 |
| Grievous Injury | Minor Injury | 64 |
| No Injury | Minor Injury | 47 |
| Minor Injury | No Injury | 38 |
| Grievous Injury | No Injury | 30 |
| Fatal | Grievous Injury | 25 |
| No Injury | Grievous Injury | 23 |
| Fatal | Minor Injury | 14 |

---

## Observations & Interpretations

### 1. The Grievous / Minor Overlap (132 errors)
The largest source of error is confusing Grievous Injury with Minor Injury (and vice-versa).
- **Why:** These two classes dominate the dataset (~75% combined). Physically, the difference between a minor and grievous injury is highly dependent on factors not present in the dataset (seatbelt usage, vehicle crash rating, exact angle of impact, occupant age/health). Given similar road and weather conditions, the model struggles to differentiate them.

### 2. The Fatal Class Problem (39 errors on 55 samples)
The model only correctly predicted 2 Fatal accidents out of 55 (Recall = 3.6%).
- 25 were predicted as Grievous Injury.
- 14 were predicted as Minor Injury.
- **Why:** The Fatal class is severely underrepresented (8.4%). Because the features (weather, time, road type) for fatal accidents overlap heavily with non-fatal accidents, the model conservatively predicts the majority classes (Grievous/Minor) to minimize overall error. A fatal outcome often depends on extreme specifics (speed, collision physics) that aren't captured in basic highway attributes.

### 3. The "No Injury" Misclassification
- 47 "No Injury" accidents were predicted as "Minor Injury".
- 30 "Grievous Injury" accidents were predicted as "No Injury".
- **Why:** "No Injury" accidents often involve property damage. The features that cause property damage (high traffic, intersection type) are similar to those that cause minor injuries. The boundary is noisy.

---

## Technical Conclusion

The analysis suggests a strong association between the input features and *general accident occurrence/type*, but the **exact human outcome (severity)** is heavily influenced by missing variables (speed, vehicle safety, driver behavior).

The model's conservative bias toward the middle classes (Grievous/Minor) is a mathematical consequence of the class imbalance and the overlap in feature distributions.

*Note: Artificially improving this accuracy would require introducing data leakage (e.g., using "Number of Casualties"), which the RoadSafe project explicitly strictly prohibits to maintain scientific honesty.*
