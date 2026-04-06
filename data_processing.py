"""
Hemorrhage Cohort Extraction Pipeline
Extracts hemorrhage cases and matched controls from local MIMIC CSV files
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import timedelta
from typing import Tuple


class HemorrhageCohortExtractor:
    """
    Extracts hemorrhage cohort from local MIMIC CSV files.
    
    Criteria:
    1. Patients >= 18 years admitted to ICU
    2. Hemorrhage: > 1 unit PRBC transfusion OR > 1,500 mL within 3 hours
    3. Excludes hemorrhage within 12 hours of ICU admission
    4. Controls: No transfusions, matched 1:4 by length of stay
    """
    
    def __init__(self, hosp_dir: str = "data/hosp", icu_dir: str = "data/icu"):
        """
        Initialize cohort extractor with local data directories.
        
        Args:
            hosp_dir: Path to hospital data directory
            icu_dir: Path to ICU data directory
        """
        self.hosp_dir = Path(hosp_dir)
        self.icu_dir = Path(icu_dir)
        self.patients_df = None
        self.icustays_df = None
        self.inputevents_df = None
    
    def load_data(self):
        """Load MIMIC CSV files from local directories"""
        print("Loading MIMIC data from local CSVs...")
        self.patients_df = pd.read_csv(self.hosp_dir / "patients.csv")
        self.icustays_df = pd.read_csv(self.icu_dir / "icustays.csv")
        self.inputevents_df = pd.read_csv(self.icu_dir / "inputevents.csv")
        
        # Convert datetime columns
        self.icustays_df['intime'] = pd.to_datetime(self.icustays_df['intime'])
        self.icustays_df['outtime'] = pd.to_datetime(self.icustays_df['outtime'])
        self.inputevents_df['starttime'] = pd.to_datetime(self.inputevents_df['starttime'])
        self.inputevents_df['endtime'] = pd.to_datetime(self.inputevents_df['endtime'])
    
    def extract_cohort(self) -> pd.DataFrame:
        """
        Extract hemorrhage cohort from ICU stays.
        
        Returns:
            DataFrame with ICU stays and hemorrhage labels
        """
        self.load_data()
        
        print("Filtering by age criteria (≥18 years)...")
        eligible_stays = self._filter_age_criteria()
        print(f"  Eligible ICU stays: {len(eligible_stays)}")
        
        print("Identifying hemorrhage cases...")
        hemorrhage_stays = self._identify_hemorrhage_cases(eligible_stays)
        print(f"  Hemorrhage cases: {len(hemorrhage_stays)}")
        
        print("Identifying control group...")
        control_stays = self._identify_control_group(eligible_stays, hemorrhage_stays)
        print(f"  Potential controls: {len(control_stays)}")
        
        print("Performing propensity score matching (1:4 ratio)...")
        cases_final, controls_final = self._propensity_score_matching(
            hemorrhage_stays, control_stays, ratio=4
        )
        print(f"  Final cases: {len(cases_final)}")
        print(f"  Final controls: {len(controls_final)}")
        
        # Label and combine
        cases_final['hemorrhage_label'] = 1
        controls_final['hemorrhage_label'] = 0
        
        cohort = pd.concat([cases_final, controls_final], ignore_index=True)
        
        return cohort
    
    def _filter_age_criteria(self) -> pd.DataFrame:
        """Filter patients >= 18 years at ICU admission"""
        merged = self.icustays_df.merge(
            self.patients_df[['subject_id', 'anchor_age']], 
            on='subject_id'
        )
        return merged[merged['anchor_age'] >= 18].copy()
    
    def _identify_hemorrhage_cases(self, eligible_stays: pd.DataFrame) -> pd.DataFrame:
        """Identify hemorrhage cases using vectorized operations"""
        prbc_itemids = [227070, 225168]
        
        transfusions = self.inputevents_df[
            self.inputevents_df['itemid'].isin(prbc_itemids)
        ].copy()
        
        if len(transfusions) == 0:
            return pd.DataFrame()
        
        # Merge with ICU stay info to filter by intime
        transfusions = transfusions.merge(
            eligible_stays[['stay_id', 'intime']],
            on='stay_id'
        )
        
        # Only keep transfusions after ICU admission
        transfusions = transfusions[transfusions['starttime'] >= transfusions['intime']].copy()
        
        transfusions['amount'] = pd.to_numeric(transfusions['amount'], errors='coerce').fillna(0)
        
        # Criterion 1: Total volume > 250 mL per stay
        total_volumes = transfusions.groupby('stay_id')['amount'].sum()
        criterion_1_stays = set(total_volumes[total_volumes > 250].index)
        
        # Criterion 2: > 1500 mL within 3-hour window
        transfusions = transfusions.sort_values(['stay_id', 'starttime'])
        transfusions['time_seconds'] = transfusions.groupby('stay_id')['starttime'].transform(
            lambda x: (x - x.min()).dt.total_seconds()
        )
        transfusions['time_group'] = (transfusions['time_seconds'] / (3 * 3600)).astype(int)
        
        window_volumes = transfusions.groupby(['stay_id', 'time_group'])['amount'].sum()
        criterion_2_stays = set(window_volumes[window_volumes > 1500].index.get_level_values(0))
        
        hemorrhage_stay_ids = criterion_1_stays | criterion_2_stays
        
        # Get hemorrhage stays
        hemorrhage_stays = eligible_stays[eligible_stays['stay_id'].isin(hemorrhage_stay_ids)].copy()
        
        # Check 12-hour exclusion criterion
        first_transfusion_times = transfusions.groupby('stay_id')['starttime'].min()
        
        hemorrhage_stays = hemorrhage_stays.merge(
            first_transfusion_times.rename('first_transfusion'), 
            left_on='stay_id', 
            right_index=True
        )
        
        hemorrhage_stays['hours_to_hemorrhage'] = (
            (hemorrhage_stays['first_transfusion'] - hemorrhage_stays['intime']).dt.total_seconds() / 3600
        )
        
        hemorrhage_stays = hemorrhage_stays[hemorrhage_stays['hours_to_hemorrhage'] >= 12]
        
        return hemorrhage_stays.drop(columns=['first_transfusion', 'hours_to_hemorrhage'])
    
    def _identify_control_group(self, eligible_stays: pd.DataFrame,
                                hemorrhage_cases: pd.DataFrame) -> pd.DataFrame:
        """Select control patients with no PRBC transfusions"""
        prbc_itemids = [227070, 225168]
        transfused_stays = self.inputevents_df[
            self.inputevents_df['itemid'].isin(prbc_itemids)
        ]['stay_id'].unique()
        
        controls = eligible_stays[
            ~eligible_stays['stay_id'].isin(transfused_stays)
        ].copy()
        
        case_stays = hemorrhage_cases['stay_id'].unique()
        controls = controls[~controls['stay_id'].isin(case_stays)]
        
        return controls
    
    def _propensity_score_matching(self, cases: pd.DataFrame,
                                    controls: pd.DataFrame,
                                    ratio: int = 4) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Match controls to cases by length of stay using vectorized operations"""
        
        cases = cases.dropna(subset=['outtime']).copy()
        controls = controls.dropna(subset=['outtime']).copy()
        
        cases['los_hours'] = (
            (cases['outtime'] - cases['intime']).dt.total_seconds() / 3600
        ).astype(int)
        
        controls['los_hours'] = (
            (controls['outtime'] - controls['intime']).dt.total_seconds() / 3600
        ).astype(int)
        
        matched_controls_list = []
        used_control_ids = set()
        
        for _, case in cases.iterrows():
            case_los = case['los_hours']
            tolerance = max(1, int(case_los * 0.10))
            
            # Find candidates that haven't been used yet
            available_controls = controls[
                (controls['los_hours'] >= case_los - tolerance) &
                (controls['los_hours'] <= case_los + tolerance) &
                (~controls['stay_id'].isin(used_control_ids))
            ]
            
            if len(available_controls) > 0:
                # Sample up to `ratio` controls
                n_to_select = min(ratio, len(available_controls))
                selected = available_controls.sample(n=n_to_select, random_state=42)
                
                matched_controls_list.append(selected)
                used_control_ids.update(selected['stay_id'].tolist())
        
        if matched_controls_list:
            matched_controls_df = pd.concat(matched_controls_list, ignore_index=True)
        else:
            matched_controls_df = pd.DataFrame()
        
        return cases, matched_controls_df
    
    def save_cohort(self, cohort: pd.DataFrame, 
                    output_dir: str = "data/processed"):
        """Save cohort to disk"""
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        cohort.to_csv(f"{output_dir}/hemorrhage_cohort.csv", index=False)
        print(f"Cohort saved to {output_dir}/hemorrhage_cohort.csv")
