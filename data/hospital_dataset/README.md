# Hospital Dataset

This directory contains site-specific train/validation/test splits for 5 clinical sites from the OAI dataset.

## Overview

The hospital dataset creates cross-site generalization splits where:
- **Test set**: Contains data from only one clinical site (A, B, C, D, or E)
- **Train/Validation sets**: Contain data from all other sites (80%/20% split)

## Clinical Sites

Based on the OAI enrollee data, there are 5 clinical sites:
- **Site A**: 703 subjects, 10,225 pairs
- **Site B**: 952 subjects, 15,183 pairs
- **Site C**: 1,275 subjects, 17,088 pairs
- **Site D**: 1,121 subjects, 17,297 pairs
- **Site E**: 454 subjects, 4,948 pairs

### Osteoarthritis Initiative (OAI) Clinical Centers

The five clinical sites correspond to the following institutions from the OAI study:

#### Clinical and Recruitment Centers

1. **The Ohio State University, Columbus, Ohio**
   - *Principal Investigator:* Dr. Rebecca Jackson
   - *Role:* One of the four main clinical centers conducting participant recruitment, clinical assessments, and imaging (MRI and x-ray).

2. **University of Maryland School of Medicine, Baltimore, Maryland**
   - *Principal Investigator:* Dr. Marc Hochberg
   - *Role:* Co-leader of the Baltimore site. Shares recruitment and imaging duties with Johns Hopkins University.

3. **Johns Hopkins University School of Medicine, Baltimore, Maryland**
   - *Principal Investigator:* Dr. Joan Bathon
   - *Role:* Collaborates with University of Maryland as a **joint recruitment site**; both share a dedicated Siemens Trio 3.0 T MRI scanner.

4. **University of Pittsburgh School of Medicine, Pittsburgh, Pennsylvania**
   - *Principal Investigator:* Dr. C. Kent Kwoh
   - *Role:* Clinical center responsible for participant recruitment, annual imaging, and data collection.

5. **Brown University School of Medicine and Memorial Hospital of Rhode Island, Pawtucket, Rhode Island**
   - *Principal Investigator:* Dr. Charles Eaton
   - *Role:* Clinical recruitment site focusing on imaging, biospecimen collection, and participant follow-up.

#### Data Coordinating Center

- **University of California, San Francisco (UCSF) School of Medicine**
  - *Director:* Dr. Michael Nevitt
  - *Function:* Serves as the **Data Coordinating Center**, responsible for data management, quality assurance, and integration of clinical, imaging, and biomarker data from all sites.

#### Overview of Site Responsibilities

Each clinical center recruited approximately one-quarter of the ~4,800 participants aged 45–79 years. All sites were equipped with **dedicated Siemens Trio 3.0 Tesla MRI scanners** and radiographic facilities for standardized imaging. Recruitment strategies included targeted mailings, community outreach, and advertisements to enroll both **progression** and **incidence** subcohorts, along with a small "reference" control group.

Together, these centers formed a **multi-institutional consortium** supported by the NIH and the Foundation for the National Institutes of Health, combining public and private funding to build a longitudinal resource on osteoarthritis progression and biomarkers.

## Files Generated

For each site X (A, B, C, D, E):
- `trainX.csv`: Training data from other 4 sites
- `valX.csv`: Validation data from other 4 sites
- `testX.csv`: Test data from site X only

## Data Format

The CSV files have the same structure as the original pairs dataset:
- **Subject info**: `src_subject_id`, temporal info (`month_earlier`, `month_later`)
- **Images**: `image_earlier`, `image_later` (bilateral X-ray paths)
- **Treatments**: 16 treatment columns (L_Arthroscopy, R_Arthroscopy, etc.)
- **X-ray grades**: Earlier and later radiological features for both knees
- **Clinical info**: BMI, age for both timepoints
- **Demographics**: sex, ethnicity, race

## Usage

This dataset enables testing cross-site generalization by training on 4 sites and testing on the held-out site. This simulates deploying a model trained at multiple hospitals to a new hospital site.

## Creation Scripts

- `analyze_sites.py`: Analyzes clinical site distribution
- `create-hospital-dataset-fast.py`: Creates the site-specific splits
- `create-hospital-dataset.py`: Full dataset creation with image validation (slower)