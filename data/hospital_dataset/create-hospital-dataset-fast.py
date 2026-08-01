#!/usr/bin/env python3

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def main():
    print("Loading existing pairs dataset...")
    # Use the existing pairs dataset from pairs_dataset folder
    pairs_df = pd.read_csv("../pairs_dataset/pairs-dataset.csv")
    print(f"Loaded {len(pairs_df)} pairs")

    # Load clinical site mapping
    print("Loading clinical site data...")
    SOURCE_PATH = "/local2/acc/OAI"
    enrollee_df = pd.read_csv(os.path.join(SOURCE_PATH, "24MonthImages/oai_enrollee01.txt"), delimiter='\t', skiprows=[1])

    # Create subject ID to site mapping
    subject_site_map = enrollee_df.set_index('src_subject_id')['site'].to_dict()

    print(f"Found {len(subject_site_map)} subjects with site information")
    sites = sorted(enrollee_df['site'].unique())
    print(f"Clinical sites: {sites}")

    # Add site information to the dataset
    pairs_df['site'] = pairs_df['src_subject_id'].map(subject_site_map)

    # Remove rows without site information
    dataset_with_sites = pairs_df.dropna(subset=['site'])
    print(f"Dataset with site info: {len(dataset_with_sites)} pairs from {dataset_with_sites['src_subject_id'].nunique()} subjects")

    # Get unique subjects for each site
    print("\nSubjects per site:")
    for site in sites:
        site_subjects = dataset_with_sites[dataset_with_sites['site'] == site]['src_subject_id'].unique()
        print(f"Site {site}: {len(site_subjects)} subjects")

    # For each site, create train/val/test splits
    for site in sites:
        print(f"\nProcessing site {site}...")

        # Get all subjects NOT in this site (for train/val)
        other_sites_subjects = dataset_with_sites[dataset_with_sites['site'] != site]['src_subject_id'].unique()

        # Get subjects from this site (for test)
        test_site_subjects = dataset_with_sites[dataset_with_sites['site'] == site]['src_subject_id'].unique()

        print(f"  Train/Val subjects (other sites): {len(other_sites_subjects)}")
        print(f"  Test subjects (site {site}): {len(test_site_subjects)}")

        # Split other sites' subjects into train (80%) and val (20%)
        if len(other_sites_subjects) > 0:
            train_subjects, val_subjects = train_test_split(
                other_sites_subjects,
                train_size=0.8,
                random_state=42
            )
        else:
            train_subjects, val_subjects = [], []

        # Create datasets
        train_data = dataset_with_sites[dataset_with_sites['src_subject_id'].isin(train_subjects)]
        val_data = dataset_with_sites[dataset_with_sites['src_subject_id'].isin(val_subjects)]
        test_data = dataset_with_sites[dataset_with_sites['src_subject_id'].isin(test_site_subjects)]

        # Remove the 'site' column before saving to match original format
        train_data_clean = train_data.drop(columns=['site'])
        val_data_clean = val_data.drop(columns=['site'])
        test_data_clean = test_data.drop(columns=['site'])

        print(f"  Train pairs: {len(train_data_clean)}")
        print(f"  Val pairs: {len(val_data_clean)}")
        print(f"  Test pairs: {len(test_data_clean)}")

        # Save the datasets
        train_data_clean.to_csv(f"train{site}.csv", index=False)
        val_data_clean.to_csv(f"val{site}.csv", index=False)
        test_data_clean.to_csv(f"test{site}.csv", index=False)

        print(f"  Saved train{site}.csv, val{site}.csv, test{site}.csv")

    print("\nCompleted hospital dataset creation!")

if __name__ == "__main__":
    main()