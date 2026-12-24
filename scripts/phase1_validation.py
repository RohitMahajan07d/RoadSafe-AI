import pandas as pd
import numpy as np
import os

def create_validation_splits():
    path = "data/us_accidents_features.csv"
    if not os.path.exists(path):
        print("Features dataset not found. Run phase1_feature_engineering_us.py first.")
        return
        
    print("Loading engineered US sample for validation split...")
    df = pd.read_csv(path)
    
    if "State" not in df.columns:
        print("Error: State column missing. Cannot perform Spatial BlockCV.")
        return
        
    # Spatial BlockCV: split by geography (State)
    states = df["State"].dropna().unique()
    
    # Hold out 20% of states for testing
    np.random.seed(42)
    np.random.shuffle(states)
    
    test_size = int(len(states) * 0.20)
    test_states = states[:test_size]
    train_states = states[test_size:]
    
    # Assign indices
    test_idx = df[df["State"].isin(test_states)].index.values
    train_idx = df[df["State"].isin(train_states)].index.values
    
    # Save indices
    np.save("data/train_idx.npy", train_idx)
    np.save("data/test_idx.npy", test_idx)
    
    print(f"Spatial Split: {len(train_idx)} train, {len(test_idx)} test")
    print(f"Held out {len(test_states)} states for test set.")
    
    with open("data/validation_strategy.md", "w") as f:
        f.write("# Validation Strategy\n\n")
        f.write("## Primary Validation: Spatial BlockCV\n")
        f.write("Random splitting inflates metrics due to spatial autocorrelation. We hold out complete geographic blocks (States) to test true geographic generalization.\n\n")
        f.write(f"- **Train States**: {len(train_states)} states\n")
        f.write(f"- **Test States**: {len(test_states)} states ({', '.join(test_states)})\n")
        f.write(f"- **Train Records**: {len(train_idx)}\n")
        f.write(f"- **Test Records**: {len(test_idx)}\n\n")
        
        f.write("## Secondary Validation: Temporal Holdout\n")
        f.write("If timestamps are available and used later, the strategy is to train on 2016-2021 and test on 2022-2023 to prove temporal generalization.\n")
        
    print("Validation split complete.")

if __name__ == "__main__":
    create_validation_splits()
