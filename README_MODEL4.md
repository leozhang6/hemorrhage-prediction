# Hemorrhage Prediction with XGBoost and ClinicalBERT

## Overview
This project builds XGBoost models to predict ICU hemorrhage using MIMIC-IV data, with progressive complexity:

- **Model 1**: Vital signs only (baseline)
- **Model 2**: Model 1 + GCS + CBC labs
- **Model 3**: Model 2 + Chemistry + Coagulation + Urine output (full structured data)
- **Model 4**: Model 3 + ClinicalBERT embeddings from physician notes (NLP signal)

## Setup

### Requirements
```bash
pip install -r requirements.txt
```

**Note**: ClinicalBERT embeddings use transformers and torch, which require significant disk space. Install separately if needed:
```bash
pip install transformers torch
```

### Data Structure
Expected MIMIC-IV CSV files in:
- `data/hosp/`: Hospital records (patients.csv, labevents.csv, etc.)
- `data/icu/`: ICU records (chartevents.csv, inputevents.csv, etc.)

## Training Pipeline

### Step 1: Standard Training (Models 1-3)
```bash
cd XGBoostModel
python train.py
```

This generates:
- Cohort extraction
- Feature extraction from structured data
- Model 1, 2, 3 training
- Visualization (ROC curves, learning curves, feature importance)
- SHAP values for interpretability

**Output**: `training_outputs/`
- `cohort.csv`: Hemorrhage cases and controls
- `all_features.csv`: Extracted features
- `X_train.csv, X_val.csv, X_test.csv`: Split features
- `y_train.csv, y_val.csv, y_test.csv`: Split labels
- `model_*_curves.png`: ROC and recall curves
- `model_*_shap.png`: SHAP analysis visualizations
- `results_summary.csv`: Model performance metrics

### Step 2: Generate Clinical Embeddings (For Model 4)
```bash
cd XGBoostModel
python generate_clinical_embeddings.py
```

This:
- Reads physician notes from noteevents.csv
- Extracts most recent note before hemorrhage (with 3-hour safety cutoff)
- Generates ClinicalBERT embeddings (768-dim)
- Reduces to 30 dimensions via PCA
- Caches to `training_outputs/clinical_embeddings.csv`

**Note**: This step requires:
- Transformer models (auto-downloaded on first run)
- Large disk space (~2GB for BERT models)
- GPU recommended (CPU works but slower)

**Output**: `training_outputs/`
- `clinical_embeddings.csv`: Cached embeddings for all stays
- `clinical_pca.pkl`: PCA transformation matrix

### Step 3: Train Model 4 (If embeddings available)
```bash
cd XGBoostModel
python train.py
```

The script will:
- Detect cached embeddings
- Automatically train Model 4 alongside Models 1-3
- Include Model 4 in evaluation, feature importance, and SHAP analysis

## Key Features

### Data Quality
- **Chunked CSV reading**: Handles 40GB+ chartevents without loading into memory
- **Data leakage prevention**: Features extracted only before hemorrhage (3-hour safety buffer)
- **Temporal alignment**: Features matched to correct ICU stay and admission time

### Model Architecture
- **3-tier progressive complexity**: Compare simple vs complex models
- **Probability threshold 0.3**: Better handles class imbalance than default 0.5
- **Early stopping**: Prevents overfitting with validation monitoring
- **Ensemble tracking**: All models trained with same random state for reproducibility

### Evaluation
- **Multiple metrics**: AUC, Recall, Precision, F1, Accuracy
- **Learning curves**: Track train/val divergence across boosting rounds
- **Feature importance**: 4 different importance metrics
  - Weight (# of times feature used in splits)
  - Gain (average improvement when used)
  - Cover (% of samples affected)
  - Combined score (normalized average)
- **SHAP values**: Model explanation via SHapley Additive exPlanations

### Clinical Features Extracted
**Static** (4):
- Age, Sex, Weight, Elixhauser Comorbidity Index

**Dynamic from chartevents** (11):
- Vital signs: Systolic/Mean/Diastolic BP, Heart Rate, Respiratory Rate, Temperature, SpO2
- GCS: Eye, Verbal, Motor scores

**Dynamic from labevents** (12):
- CBC: Hematocrit, Hemoglobin, WBC, Platelet
- Chemistry: Potassium, Sodium, BUN, Creatinine, Glucose
- Coagulation: PTT, INR, PT

**Dynamic from outputevents** (1):
- Urine Output

**NLP Features** (30, Model 4 only):
- ClinicalBERT embeddings from physician notes

## Architecture Details

### Feature Extraction Pipeline
1. Load MIMIC data files
2. Cache hemorrhage times from inputevents (PRBC transfusions)
3. For each stay, compute cutoff time:
   - Cases: `min(hemorrhage_time - 3 hours, admission + 24 hours)`
   - Controls: `admission + 24 hours`
4. Extract features only before cutoff time
5. Handle missing/NaN values with forward-fill then backward-fill

###  ClinicalBERT Pipeline
1. Read noteevents.csv (filtered for physician notes)
2. Map notes to ICU stays via hadm_id
3. For each stay, select most recent note before cutoff
4. Tokenize with ClinicalBERT tokenizer
5. Generate 768-dim embeddings from [CLS] token
6. Apply PCA to 30 dimensions
7. Cache to disk for reuse

### Model Training
1. Split data: 60% train, 20% val, 20% test
2. For each model:
   - Create DMatrix for XGBoost
   - Train with early stopping (patience=20)
   - Track both AUC and error metrics
3. Evaluate on test set
4. Compute feature importance

## Performance Notes

### Speed
- Initial run: ~30-45 minutes total
  - Cohort extraction: ~5 min
  - Feature extraction: ~15-25 min (depends on data size)
  - Model training: ~5 min
  - Clinical embeddings: ~10-15 min (first time only)
- Subsequent runs: ~10 min (uses cached embeddings)

### Data Characteristics
- Hemorrhage prevalence: ~25% (after matching)
- Feature correlation: Historically ~0.08 max (weak signal)
- Model generalization: Observed train AUC ~0.77, val AUC ~0.52 (overfitting)
  - May improve with data leakage prevention and larger sample sizes

### Considerations
- Class imbalance handled via probability threshold (0.3 instead of 0.5)
- Missing values common in EHR data - handled with imputation
- ClinicalBERT expensive - only retrain if note data changes
- SHAP computation slow for large test sets - samples 1000 max

## Troubleshooting

### Missing Data
```
⚠️ chartevents.csv not found
```
Check data paths in `train.py` (should be relative to XGBoostModel/)

### Out of Memory
Chunked reading is already optimized. If still OOM:
- Reduce cohort size by filtering cohort.csv
- Run on machine with more RAM
- Process one feature at a time

### No Clinical Embeddings
```
⚠️ No embeddings found at training_outputs/clinical_embeddings.csv
   Run: python generate_clinical_embeddings.py
```

### ClinicalBERT Loading Fails
Ensure transformers/torch installed:
```bash
pip install transformers>=4.20.0 torch>=1.10.0
```

Requires internet connection for first download (model cache).

## File Organization

```
hemorrhage-prediction/
├── data/
│   ├── hosp/          # MIMIC-IV hospital records
│   └── icu/           # MIMIC-IV ICU records
├── XGBoostModel/
│   ├── feature_extractor.py    # Feature extraction engine
│   ├── models.py               # Model definitions & evaluate
│   ├── train.py                # Training pipeline
│   ├── generate_clinical_embeddings.py  # ClinicalBERT embedding generation
│   └── __pycache__/
├── data_processing.py          # Cohort definition
├── requirements.txt
├── training_outputs/           # Generated outputs
│   ├── cohort.csv
│   ├── all_features.csv
│   ├── clinical_embeddings.csv (after embeddings step)
│   ├── X_*.csv, y_*.csv        # Train/val/test splits
│   ├── models/
│   │   ├── model_1.bin
│   │   ├── model_2.bin
│   │   ├── model_3.bin
│   │   └── model_4.bin (if embeddings generated)
│   ├── model_*_curves.png      # ROC + recall curves
│   ├── model_*_shap.png        # SHAP visualizations
│   ├── clinical_pca.pkl        # PCA for embeddings
│   └── results_summary.csv
└── README.md
```

## References

- **MIMIC-IV**: https://mimic.mit.edu/docs/iv/
- **XGBoost**: Chen & Guestrin (2016)
- **ClinicalBERT**: Alsentzer et al. (2019)
- **SHAP**: Lundberg & Lee (2017)
