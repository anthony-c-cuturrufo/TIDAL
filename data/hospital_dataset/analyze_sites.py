#!/usr/bin/env python3

import os
import pandas as pd

# Load enrollee data to analyze clinical sites
SOURCE_PATH = "/local2/acc/OAI"
df = pd.read_csv(os.path.join(SOURCE_PATH, "24MonthImages/oai_enrollee01.txt"), delimiter='\t', skiprows=[1])

print("Column names:")
print(df.columns.tolist())
print("\nDataframe shape:", df.shape)
print("\nFirst few rows:")
print(df.head())

print("\nUnique sites:")
sites = df['site'].unique()
print(f"Sites: {sites}")
print(f"Number of sites: {len(sites)}")

print("\nSite distribution:")
site_counts = df['site'].value_counts()
print(site_counts)

print("\nSubject ID to site mapping sample:")
subject_site_map = df.set_index('src_subject_id')['site'].to_dict()
print(f"Sample mappings: {dict(list(subject_site_map.items())[:10])}")
print(f"Total unique subjects: {len(subject_site_map)}")