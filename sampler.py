import pandas as pd
import os

# --- CONFIGURATION ---

INPUT_FILE = 'datasets/CICIOT23/train/train.csv'
OUTPUT_FILE = 'samples/train_stratified.csv'
TARGET_SAMPLES = 150_000  # How many total rows you want
MIN_SAMPLES_PER_CLASS = 10 # Ensure rare classes don't disappear


def unified_stratified_sampler(input_path, output_path, target_n, min_k):
    print(f"--- Processing {input_path} ---")
    
    print("Pass 1: Scanning distribution...")
    counts = {}
    label_col = 'label' # Default for CIC-IoT
    
    try:
        for chunk in pd.read_csv(input_path, usecols=[label_col], chunksize=500_000):
            chunk_counts = chunk[label_col].value_counts()
            for label, count in chunk_counts.items():
                counts[label] = counts.get(label, 0) + count
    except ValueError:
        # Fallback if column is named Label capital L
        label_col = 'Label'
        for chunk in pd.read_csv(input_path, usecols=[label_col], chunksize=500_000):
            chunk_counts = chunk[label_col].value_counts()
            for label, count in chunk_counts.items():
                counts[label] = counts.get(label, 0) + count
                
    total_original_rows = sum(counts.values())
    print(f"Original Total Rows: {total_original_rows:,}")
    print(f"Unique Classes: {len(counts)}")
    
    sampling_plan = {}
    
    global_fraction = target_n / total_original_rows
    
    print("\n--- Sampling Plan ---")
    expected_total = 0
    
    for label, count in counts.items():
        n_needed = int(count * global_fraction)
        
        n_to_take = max(n_needed, min(count, min_k))
        
        sampling_plan[label] = {
            'n_to_take': n_to_take,
            'total_available': count,
            'fraction': n_to_take / count 
        }
        expected_total += n_to_take

    print(f"Targeting approx {expected_total:,} rows (requested {target_n:,})")
    
    print("Pass 2: Writing sampled file...")
    
    # We keep track of how many we have collected for each class to avoid over-sampling
    collected_counts = {k: 0 for k in counts.keys()}

    mode = 'w'
    header = True
    
    for i, chunk in enumerate(pd.read_csv(input_path, chunksize=500_000)):
        
        processed_frames = []
        
        # Group the chunk by label so we can sample per label
        grouped = chunk.groupby(label_col)
        
        for label, group in grouped:
            plan = sampling_plan[label]
            needed = plan['n_to_take'] - collected_counts[label]
            
            if needed <= 0:
                continue
            
            if len(group) <= needed:
                sample = group
            else:
                sample = group.sample(frac=plan['fraction'], random_state=42)
                
                if len(sample) > needed:
                    sample = sample.iloc[:needed]
            
            collected_counts[label] += len(sample)
            processed_frames.append(sample)
        
        if processed_frames:
            final_chunk = pd.concat(processed_frames)
            # Shuffle the chunk to mix classes
            final_chunk = final_chunk.sample(frac=1, random_state=42)
            
            final_chunk.to_csv(output_path, mode=mode, header=header, index=False)
            header = False
            mode = 'a'
            
        print(f"Processed chunk {i+1}...", end='\r')

    print(f"\n\nDone! Saved to {output_path}")
    print(f"Final Class Count: {len([k for k, v in collected_counts.items() if v > 0])}")

if __name__ == "__main__":
    os.makedirs('samples', exist_ok=True)

    # unified_stratified_sampler('datasets/CICIOT23/train/train.csv', 'samples/train_stratified.csv', 150_000, 10)

    # unified_stratified_sampler('datasets/CICIOT23/train/train.csv', 'samples/train_stratified_1M.csv', 1_000_000, 10)
 
    # unified_stratified_sampler('datasets/CICIOT23/test/test.csv', 'samples/test_stratified.csv', 50_000, 10)

    # unified_stratified_sampler('datasets/CICIOT23/test/test.csv', 'samples/test_stratified_200K.csv', 200_000, 10)
    
    # unified_stratified_sampler('datasets/CICIOT23/validation/validation.csv', 'samples/val_stratified.csv', 50_000, 10)

    # unified_stratified_sampler('datasets/CICIOT23/validation/validation.csv', 'samples/val_stratified_100K.csv', 100_000, 10)

    
    unified_stratified_sampler('datasets/CICIOT23/train/train.csv', 'samples/train_stratified_200k.csv', 200_000, 10)

    unified_stratified_sampler('datasets/CICIOT23/test/test.csv', 'samples/test_stratified_50k.csv', 50_000, 10)
