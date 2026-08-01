#!/usr/bin/env python3

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Constants from the original create-pairs-dataset.py
MONTHS = ["00", "12", "18", "24", "30", "36", "48", "60", "72", "84", "96", "108"]

TREATMENTS = [
    "L_Arthroscopy", "R_Arthroscopy", "L_Meniscectomy", "R_Meniscectomy",
    "L_Hyl_Injection", "R_Hyl_Injection", "L_Steroid_Injection", "R_Steroid_Injection",
    "NSAIDS", "NSAIDRX", "L_KneeReplacement", "R_KneeReplacement",
    "L_HipReplacement", "R_HipReplacement", "LIDOCAINE", "VOLTAREN"
]

X_RAY_GRADES = [
    "JSN_Lateral", "JSN_Medial", "Osteophytes_Femur_Lateral",
    "Osteophytes_Femur_Medial", "Osteophytes_Tibial_Lateral",
    "Osteophytes_Tibial_Medial", "KLGrade"
]

CLINICAL_INFO = ["BMI", "AGE"]
DEMOGRAPHIC_INFO = ["sex", "ethnicity", "race"]

def get_crop_path(original_path, side):
    """
    Given an original bilateral scan path, returns the corresponding cropped image path.
    It replaces "OAI" with "YOLO_OAI" and appends _{side} before the file extension.
    """
    out_path = original_path.replace("OAI", "YOLO_OAI")
    base, ext = os.path.splitext(out_path)
    return base + f"_{side}" + ext

def get_xray_path(row, month, df_columns):
    col = f"{month}_BILATERAL_X_RAY"
    return row[col] if col in df_columns and isinstance(row[col], str) and row[col] != '-1' else None

def extract_xray_grades(row, month, knee_side, df_columns):
    """Extracts the radiological features (x_ray_grades) for the given knee side at a given timepoint."""
    grades = {}
    for feat in X_RAY_GRADES:
        col = f"{month}_{feat}_{knee_side}"
        grades[f"{knee_side}_{feat}"] = row[col] if col in df_columns and not pd.isna(row[col]) else -1
    return grades

def extract_clinical_info(row, month, df_columns):
    """Extracts clinical information (for example, BMI and AGE) for a given timepoint (no left/right)."""
    info = {}
    for feature in CLINICAL_INFO:
        col = f"{month}_{feature}"
        info[f"{feature}"] = row[col] if col in df_columns and not pd.isna(row[col]) else -1
    return info

def extract_demographic(row, df_columns):
    """Extracts demographic information (sex, ethnicity, race) once per patient."""
    demo = {}
    for feature in DEMOGRAPHIC_INFO:
        demo[feature] = row[feature] if feature in df_columns and not pd.isna(row[feature]) else None
    return demo

def prepare_dataset(df):
    """Same dataset preparation logic as the original create-pairs-dataset.py"""
    from PIL import Image
    rows = []
    df_columns = df.columns

    for _, row in df.iterrows():
        subject_id = row["src_subject_id"]
        # Extract demographic information once per patient.
        demographic_info = extract_demographic(row, df_columns)

        xray_months = sorted([(int(m), get_xray_path(row, m, df_columns)) for m in MONTHS if get_xray_path(row, m, df_columns)])
        for i in range(len(xray_months) - 1):
            month_earlier, img_earlier = xray_months[i]
            for j in range(i + 1, len(xray_months)):
                month_later, img_later = xray_months[j]

                # Create treatment month mapping.
                treatments_month = {treatment: -1 for treatment in TREATMENTS}
                for month in range(month_earlier + 1, month_later + 1):
                    str_month = f"{month:02d}"
                    for treatment in TREATMENTS:
                        col = f"{str_month}_{treatment}"
                        if col in df_columns and row[col] == 1 and treatments_month[treatment] == -1:
                            treatments_month[treatment] = month

                # Verify images can be opened.
                try:
                    Image.open(img_earlier).convert("RGB")
                    for side in ['L', 'R']:
                        Image.open(get_crop_path(img_earlier, side)).convert("RGB")
                except Exception as e:
                    print(f"Cannot open earlier image: {img_earlier}. Error: {e}")
                    continue

                try:
                    Image.open(img_later).convert("RGB")
                    for side in ['L', 'R']:
                        Image.open(get_crop_path(img_later, side)).convert("RGB")
                except Exception as e:
                    print(f"Cannot open later image: {img_later}. Error: {e}")
                    continue

                row_data = {
                    "src_subject_id": subject_id,
                    "month_earlier": month_earlier,
                    "image_earlier": img_earlier,
                    "month_later": month_later,
                    "image_later": img_later,
                    **treatments_month,
                }
                # Add X_RAY_GRADES for both knees (earlier and later).
                row_data.update({f"earlier_x_ray_grades_{k}": v
                                 for k, v in extract_xray_grades(row, f"{month_earlier:02d}", 'L', df_columns).items()})
                row_data.update({f"earlier_x_ray_grades_{k}": v
                                 for k, v in extract_xray_grades(row, f"{month_earlier:02d}", 'R', df_columns).items()})
                row_data.update({f"later_x_ray_grades_{k}": v
                                 for k, v in extract_xray_grades(row, f"{month_later:02d}", 'L', df_columns).items()})
                row_data.update({f"later_x_ray_grades_{k}": v
                                 for k, v in extract_xray_grades(row, f"{month_later:02d}", 'R', df_columns).items()})
                # Add CLINICAL_INFO for each time point.
                row_data.update({f"earlier_clinical_info_{k}": v
                                 for k, v in extract_clinical_info(row, f"{month_earlier:02d}", df_columns).items()})
                row_data.update({f"later_clinical_info_{k}": v
                                 for k, v in extract_clinical_info(row, f"{month_later:02d}", df_columns).items()})
                # Add demographic info (only once).
                row_data.update(demographic_info)
                rows.append(row_data)
    return pd.DataFrame(rows)

def main():
    # Load the main dataset
    print("Loading main dataset...")
    df = pd.read_csv("../dataset.csv")

    # Data cleaning - same as original
    df.replace(['-1', '.', '-1.0', -1, '.: Missing Form/Incomplete Workbook'], np.nan, inplace=True)
    df.replace(['0: Never'], 0, inplace=True)
    df.replace(['1: Less than 1 hour', '1: Seldom (1-2 days)'], 1, inplace=True)
    df.replace(['2: 1 hour but less than 2 hours', '2: Sometimes (3-4 days)'], 2, inplace=True)
    df.replace(['3: 2-4 hours', '3: Often (5-7 days)'], 3, inplace=True)
    df.replace(['4: More than 4 hours'], 4, inplace=True)

    # Load clinical site mapping
    print("Loading clinical site data...")
    SOURCE_PATH = "/local2/acc/OAI"
    enrollee_df = pd.read_csv(os.path.join(SOURCE_PATH, "24MonthImages/oai_enrollee01.txt"), delimiter='\t', skiprows=[1])

    # Create subject ID to site mapping
    subject_site_map = enrollee_df.set_index('src_subject_id')['site'].to_dict()

    print(f"Found {len(subject_site_map)} subjects with site information")
    sites = sorted(enrollee_df['site'].unique())
    print(f"Clinical sites: {sites}")

    # Prepare the pairs dataset
    print("Preparing pairs dataset...")
    dataset = prepare_dataset(df)
    print(f"Generated {len(dataset)} pairs")

    # Add site information to the dataset
    dataset['site'] = dataset['src_subject_id'].map(subject_site_map)

    # Remove rows without site information
    dataset_with_sites = dataset.dropna(subset=['site'])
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

        print(f"  Train pairs: {len(train_data)}")
        print(f"  Val pairs: {len(val_data)}")
        print(f"  Test pairs: {len(test_data)}")

        # Save the datasets
        train_data.to_csv(f"train{site}.csv", index=False)
        val_data.to_csv(f"val{site}.csv", index=False)
        test_data.to_csv(f"test{site}.csv", index=False)

        print(f"  Saved train{site}.csv, val{site}.csv, test{site}.csv")

if __name__ == "__main__":
    main()