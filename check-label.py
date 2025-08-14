import pandas as pd

# --- INPUT THE FILENAME YOU WANT TO CHECK ---
original_image_id = "ISIC_0024545" # <-- CHANGE THIS to the original ID of your test.jpg
# ---------------------------------------------

csv_path = 'skin-disease-dataset/HAM10000_metadata.csv'
df = pd.read_csv(csv_path)

# Search for the row with the matching image_id
result_row = df[df['image_id'] == original_image_id]

if not result_row.empty:
    true_label = result_row['dx'].values[0]
    print(f"The true medical label for '{original_image_id}' is: {true_label.upper()}")
else:
    print(f"Image ID '{original_image_id}' not found in the CSV file.")