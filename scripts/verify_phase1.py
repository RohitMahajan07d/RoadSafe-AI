import json
import pandas as pd

# Load files
with open("data/india_black_spots.json", "r") as f:
    spots = json.load(f)

df = pd.read_csv("data/india_chainage_clean.csv")

print("=== VERIFY PHASE 1 ===")

# Check 1: NH-65 total accidents
nh65_df = df[df['corridor'] == 'NH-65 (Solapur-Sangareddy)']
nh65_spots = [s for s in spots if s['corridor'] == 'NH-65 (Solapur-Sangareddy)']
nh65_spot_acc = sum([s['total_accidents_all_years'] for s in nh65_spots])
print(f"NH-65: Cleaned Records={len(nh65_df)}, Segments Accident Sum={nh65_spot_acc}")

# Check 2: BAEL total accidents
bael_df = df[df['corridor'] == 'BAEL (Baramati-Akluj Expressway Link)']
bael_spots = [s for s in spots if s['corridor'] == 'BAEL (Baramati-Akluj Expressway Link)']
bael_spot_acc = sum([s['total_accidents_all_years'] for s in bael_spots])
print(f"BAEL: Cleaned Records={len(bael_df)}, Segments Accident Sum={bael_spot_acc}")

# Check 3: Print 3 sample entries (Black Spot, Caution Zone, Normal)
print("\n--- SAMPLE ENTRIES ---")
sample_bs = next((s for s in spots if s['classification'] == 'Black Spot'), None)
sample_cz = next((s for s in spots if s['classification'] == 'Caution Zone'), None)
sample_n = next((s for s in spots if s['classification'] == 'Normal'), None)

print(f"Black Spot: {json.dumps(sample_bs, indent=2)}")
print(f"Caution Zone: {json.dumps(sample_cz, indent=2)}")
print(f"Normal: {json.dumps(sample_n, indent=2)}")

# Check 4: Logical Impossibility
fails = []
for s in spots:
    if s['max_severe_accidents_in_window'] > s['total_accidents_all_years']:
        fails.append(f"Severe > Total: {s}")
    if s['max_fatalities_in_window'] > s['total_accidents_all_years']:
        fails.append(f"Fatalities > Total: {s}")

if fails:
    print("\nLOGICAL IMPOSSIBILITY FAILS:")
    for f in fails[:5]:
        print(f)
else:
    print("\nLogical impossibility checks: PASSED")
