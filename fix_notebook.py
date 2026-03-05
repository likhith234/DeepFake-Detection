import json

# Read the notebook
with open(r'D:\ai wrap proj\enhanced_deepfake_detection\01_dataset_analysis.ipynb', 'r', encoding='utf-8') as f:
    notebook = json.load(f)

# Find and fix cell 8 (index will vary, but it's the one with "Key Findings")
for i, cell in enumerate(notebook['cells']):
    if cell['cell_type'] == 'code' and any('KEY FINDINGS' in line for line in cell.get('source', [])):
        print(f"Found cell at index {i}")
        source = cell['source']
        
        # Fix the file opening to use UTF-8 encoding
        for j, line in enumerate(source):
            if "with open(os.path.join(OUTPUT_DIR, 'key_findings.txt'), 'w') as f:" in line:
                source[j] = line.replace("'w')", "'w', encoding='utf-8')")
                print(f"Fixed line {j}: {source[j]}")
            
            # Fix the threshold comparison (line with > 2)
            if "> 2 else" in line:
                # Change to check if minority class is less than 20% of dataset
                source[j] = line.replace("> 2 else", "> len(df) * 0.8 else")
                print(f"Fixed threshold line {j}: {source[j]}")

# Save the fixed notebook
with open(r'D:\ai wrap proj\enhanced_deepfake_detection\01_dataset_analysis.ipynb', 'w', encoding='utf-8') as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)

print("\n✓ Notebook fixed successfully!")
print("\nThe main fix:")
print("- Changed file opening to use UTF-8 encoding: open(..., 'w', encoding='utf-8')")
print("- Fixed threshold from '> 2' to '> len(df) * 0.8' for more meaningful class imbalance check")
