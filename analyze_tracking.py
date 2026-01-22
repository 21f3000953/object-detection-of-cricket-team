
import pandas as pd

try:
    df = pd.read_csv('tracking_results_analytical.csv')
    
    unique_ids = sorted(df['track_id'].unique())
    num_unique_ids = len(unique_ids)
    
    # Max players per frame
    players_per_frame = df.groupby('frame_index')['track_id'].count()
    max_players_detected = players_per_frame.max()
    avg_players_detected = players_per_frame.mean()
    
    # ID Lifespans
    id_lifespans = df.groupby('track_id')['frame_index'].agg(['min', 'max', 'count'])
    id_lifespans['duration'] = id_lifespans['max'] - id_lifespans['min'] + 1
    
    # ID Switches Analysis
    # We assume an ID switch if the total unique IDs > max detections per frame (roughly)
    # Or simply list when each ID first appears
    
    print(f"Total Unique IDs: {num_unique_ids}")
    print(f"Max Players Detected in a Single Frame: {max_players_detected}")
    print(f"Average Players Detected per Frame: {avg_players_detected:.2f}")
    print("\nID Lifespans:")
    print(id_lifespans)
    
    print("\nID Appearance Order:")
    for track_id in unique_ids:
        first_frame = id_lifespans.loc[track_id, 'min']
        print(f"ID {track_id} appeared at frame {first_frame}")

except Exception as e:
    print(f"Error analyzing CSV: {e}")
