import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def analyze_distribution(df, set_name="dataset"):
    """
    Analyzes and visualizes the class distribution of a specific dataset.
    """
    print(f"--- Analyzing {set_name} ---")
    
    target_col = None
    possible_names = ['Attack_type', 'label', 'Label', 'class', 'Class']
    
    for col in possible_names:
        if col in df.columns:
            target_col = col
            break
            
    if not target_col:
        print(f"Error: Could not find a label column in {set_name}. Columns found: {df.columns.tolist()}")
        return

    distribution = df[target_col].value_counts()
    percent = df[target_col].value_counts(normalize=True) * 100
    
    summary_df = pd.DataFrame({
        'Count': distribution,
        'Percentage': percent
    })
    
    print(summary_df)
    print(f"\nTotal Samples: {len(df)}")
    print(f"Number of Unique Classes: {distribution.shape[0]}")
    
    # Check for Imbalance
    if len(distribution) > 0:
        imbalance_ratio = distribution.iloc[0] / distribution.iloc[-1]
        if imbalance_ratio > 10:
            print(f"\n[!] ALERT: High Class Imbalance Detected.")
            print(f"    Ratio (Majority/Minority): {imbalance_ratio:.2f}x")
    
    # Visualization
    plt.figure(figsize=(12, 6))
    
    ax = sns.barplot(x=distribution.index, y=distribution.values, hue=distribution.index, legend=False, palette="viridis")
    
    ax.set_yscale("log") 
    
    plt.title(f'Distribution of Attack Types in {set_name} (Log Scale)')
    plt.xlabel('Attack Type')
    plt.ylabel('Count (Log Scale)')
    plt.xticks(rotation=90) 
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.show()


try:
    path = 'samples/RT_IOT2022.csv'
    full_df = pd.read_csv(path)
    
    analyze_distribution(full_df, "RT-IoT2022 Full Dataset")

except FileNotFoundError:
    print("Could not find the dataset file. Check the path.")
