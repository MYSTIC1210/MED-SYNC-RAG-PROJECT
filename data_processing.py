"""
data_processing.py
==================
Clinical data acquisition and preprocessing module for Cortex-RAG.

Generates synthetic clinical datasets with:
  - Patient demographics
  - Lab results
  - Clinical notes
  - Imaging data
  - Patient outcome labels
"""

import logging
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict

logger = logging.getLogger("data_processing")


def load_and_preprocess(n_patients: int = 200) -> Dict:
    """
    Load and preprocess clinical data.
    
    Generates synthetic patient records including demographics, lab results,
    clinical notes, imaging findings, and outcome labels.
    
    Args:
        n_patients: Number of synthetic patients to generate
        
    Returns:
        Dictionary containing:
        - demographics: DataFrame with patient demographics
        - labs: DataFrame with lab test results
        - notes: DataFrame with clinical notes
        - imaging: DataFrame with imaging findings
        - patient_features: Structured feature matrix (n_patients, n_features)
        - outcomes: Outcome labels for each patient (n_patients, n_tasks)
    """
    logger.info(f"Generating synthetic dataset for {n_patients} patients...")
    
    # Generate patient IDs
    patient_ids = [f"P{i:04d}" for i in range(1, n_patients + 1)]
    
    # 1. Demographics
    demographics = pd.DataFrame({
        'patient_id': patient_ids,
        'age': np.random.randint(18, 85, n_patients),
        'gender': np.random.choice(['M', 'F'], n_patients),
        'admission_date': [
            datetime.now() - timedelta(days=np.random.randint(1, 365)) 
            for _ in range(n_patients)
        ],
    })
    
    # 2. Lab Results
    n_labs_per_patient = np.random.randint(5, 20, n_patients)
    labs_list = []
    for i, pid in enumerate(patient_ids):
        n_labs = n_labs_per_patient[i]
        for j in range(n_labs):
            labs_list.append({
                'patient_id': pid,
                'visit_date': demographics.loc[i, 'admission_date'] + timedelta(days=j),
                'test_type': np.random.choice(['WBC', 'RBC', 'HGB', 'PLT', 'GLU', 'CRE', 'BUN']),
                'value': np.random.uniform(50, 200),
                'unit': np.random.choice(['K/uL', 'M/uL', 'g/dL', 'mg/dL']),
            })
    labs = pd.DataFrame(labs_list)
    
    # 3. Clinical Notes
    note_types = ['admission', 'progress', 'assessment', 'discharge']
    note_templates = {
        'admission': 'Patient admitted with presenting complaint. Vital signs stable. Initial assessment completed.',
        'progress': 'Patient showing good progress. Continuing current treatment plan.',
        'assessment': 'Clinical assessment updated. Patient responding to therapy.',
        'discharge': 'Patient ready for discharge. Follow-up care arranged.',
    }
    notes_list = []
    for pid in patient_ids:
        n_notes = np.random.randint(2, 6)
        for _ in range(n_notes):
            note_type = np.random.choice(note_types)
            notes_list.append({
                'patient_id': pid,
                'note_date': datetime.now() - timedelta(days=np.random.randint(1, 30)),
                'note_type': note_type,
                'note_text': note_templates[note_type] + f' Day {np.random.randint(1, 10)}.',
            })
    notes = pd.DataFrame(notes_list)
    
    # 4. Imaging Data
    imaging_list = []
    for pid in patient_ids:
        n_studies = np.random.randint(1, 4)
        for _ in range(n_studies):
            imaging_list.append({
                'patient_id': pid,
                'study_date': datetime.now() - timedelta(days=np.random.randint(1, 30)),
                'modality': np.random.choice(['CT', 'MRI', 'X-RAY', 'ULTRASOUND']),
                'findings': np.random.choice(['normal', 'abnormal', 'concerning'], p=[0.6, 0.3, 0.1]),
                'severity': np.random.uniform(0, 1),
            })
    imaging = pd.DataFrame(imaging_list)
    
    # 5. Structured Patient Features (clinical risk scores)
    n_features = 15
    feature_data = np.random.randn(n_patients, n_features) * 0.5 + np.random.randn(n_features)
    
    # Create features DataFrame with patient_id and demographic info
    patient_features = pd.DataFrame(feature_data, columns=[f'feature_{i}' for i in range(n_features)])
    patient_features.insert(0, 'patient_id', patient_ids)
    patient_features['gender'] = demographics['gender'].values
    patient_features['age'] = demographics['age'].values
    patient_features['ethnicity'] = np.random.choice(['White', 'Black', 'Hispanic', 'Asian'], n_patients)
    patient_features['age_group'] = pd.cut(patient_features['age'], bins=[0, 30, 50, 70, 100], 
                                            labels=['18-30', '31-50', '51-70', '70+'])
    
    # Normalize numeric features
    for col in [f'feature_{i}' for i in range(n_features)]:
        patient_features[col] = (patient_features[col] - patient_features[col].mean()) / (patient_features[col].std() + 1e-8)
    
    # 6. Outcome Labels (3 clinical tasks: readmission, adverse events, mortality)
    outcomes = pd.DataFrame({
        'patient_id': patient_ids,
        'readmission_30d': np.random.binomial(1, p=0.2, size=n_patients),
        'adverse_event_90d': np.random.binomial(1, p=0.15, size=n_patients),
        'mortality_1yr': np.random.binomial(1, p=0.1, size=n_patients),
    })
    
    logger.info(f"Dataset generation complete.")
    
    return {
        'demographics': demographics,
        'labs': labs,
        'notes': notes,
        'imaging': imaging,
        'patient_features': patient_features,
        'outcomes': outcomes,
    }
