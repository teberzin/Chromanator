import os
import sys
import pandas as pd
import argparse
import glob

def aggregate_data(output_root, dataset_name="master_dataset.csv"):
    """
    Crawls the output_root for all 'scenes.csv' files and combines them.
    Tries to infer 'Medium' (Movie vs Game) from the folder structure if possible,
    or leaves it for manual labeling.
    """
    print(f"Scanning {output_root} for analysis data...")
    
    # Pattern: output_root/<VideoName>/Data/tables/scenes.csv (or just Data/scenes.csv depending on engine version)
    # We'll search recursively for scenes.csv
    csv_files = glob.glob(os.path.join(output_root, "**", "scenes.csv"), recursive=True)
    
    if not csv_files:
        print("No scenes.csv files found.")
        return

    print(f"Found {len(csv_files)} datasets. Merging...")
    
    all_dfs = []
    
    for f in csv_files:
        try:
            df = pd.read_csv(f)
            
            # Extract Video Name from path (usually the parent of Data)
            # path: .../VideoName/Data/tables/scenes.csv
            # parts: [..., VideoName, Data, tables, scenes.csv]
            parts = os.path.normpath(f).split(os.sep)
            
            # Robust way to find the video root folder name relative to output_root
            # This is tricky because output_root might be relative.
            # Let's just use the folder name 3 levels up from the csv file
            # scenes.csv -> tables -> Data -> VideoName
            # OR scenes.csv -> Data -> VideoName (older versions)
            
            if "tables" in parts:
                vid_name = parts[-4]
            else:
                vid_name = parts[-3]
            
            df['video_name'] = vid_name
            
            # Placeholder for Medium (User can fill this in CSV later via Excel/Pandas)
            # Or if the user organized output folders like outputs/Movies/Vid1 and outputs/Games/Vid2...
            # We can check that.
            if "Games" in parts or "Gameplay" in parts:
                df['medium'] = "Game"
            elif "Movies" in parts or "Film" in parts:
                df['medium'] = "Movie"
            else:
                df['medium'] = "Unknown"
                
            all_dfs.append(df)
            
        except Exception as e:
            print(f"Error reading {f}: {e}")

    if not all_dfs:
        print("No valid data frames extracted.")
        return

    master_df = pd.concat(all_dfs, ignore_index=True)
    
    out_path = os.path.join(output_root, dataset_name)
    master_df.to_csv(out_path, index=False)
    
    print(f"✅ Success! Master dataset saved to:\n   {out_path}")
    print(f"   Total Scenes: {len(master_df)}")
    print(f"   Unique Videos: {master_df['video_name'].nunique()}")
    print("   Columns:", list(master_df.columns))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", "-d", required=True, help="Path to the 'outputs' folder")
    parser.add_argument("--name", "-n", default="master_thesis_data.csv", help="Output filename")
    args = parser.parse_args()
    
    aggregate_data(args.dir, args.name)
