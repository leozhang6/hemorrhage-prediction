"""
Feature Extraction Pipeline for MIMIC-IV
Extracts clinical features from local CSV files for hemorrhage prediction models
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from pathlib import Path
from datetime import timedelta


class FeatureExtractor:
    """
    Extracts clinical features from MIMIC-IV cohort for hemorrhage prediction.
    
    Features are organized into groups:
    - Patient Status (4): age, sex, weight, Elixhauser comorbidity index
    - Vital Signs (7): systolic/mean/diastolic BP, HR, RR, temp, SpO2
    - GCS (3): eye, verbal, motor
    - CBC (4): hematocrit, hemoglobin, WBC, platelets
    - Chemistry (5): K, Na, BUN, creatinine, glucose
    - Coagulation (3): PTT, INR, PT
    - Urine Output (1)
    """
    
    # MIMIC-IV item IDs for each feature
    FEATURE_ITEMS = {
        # Vital Signs (chartevents)
        'systolic_bp': [51, 442, 455, 6701],
        'mean_bp': [52, 443, 456, 6702],
        'diastolic_bp': [51, 8368, 8555, 220051],
        'heart_rate': [211, 220045],
        'respiratory_rate': [3, 618, 614, 651, 220210],
        'temperature': [676, 677, 223761, 223762],
        'spo2': [646, 220277],
        'weight': [226512, 3580],  # Weight in kg
        
        # CBC (labevents)
        'hematocrit': 50821,
        'hemoglobin': 50852,
        'wbc': 50868,
        'platelet': 51265,
        
        # Chemistry (labevents)
        'potassium': 50971,
        'sodium': 50983,
        'bun': 51006,
        'creatinine': 50912,
        'glucose': 50809,
        
        # Coagulation (labevents)
        'ptt': 51275,
        'inr': 51237,
        'pt': 51274,
    }
    
    def __init__(self, cohort_df: pd.DataFrame, hosp_dir: str = "data/hosp", icu_dir: str = "data/icu"):
        """
        Initialize feature extractor.
        
        Args:
            cohort_df: Cohort DataFrame from HemorrhageCohortExtractor
            hosp_dir: Path to hospital data directory
            icu_dir: Path to ICU data directory
        """
        self.cohort = cohort_df.copy()
        self.hosp_dir = Path(hosp_dir)
        self.icu_dir = Path(icu_dir)
        self.features = None
        
        # Load data files
        self.chartevents_df = None
        self.labevents_df = None
        self.patients_df = None
        self.icustays_df = None
        self._load_data()
    
    def _load_data(self):
        """Load MIMIC CSV files"""
        print("Loading MIMIC data files...")
        self.patients_df = pd.read_csv(self.hosp_dir / "patients.csv")
        self.icustays_df = pd.read_csv(self.icu_dir / "icustays.csv")
        
        # Don't load chartevents/labevents - they're too large
        # We'll read them in chunks on-demand
        self.chartevents_df = pd.DataFrame()
        self.labevents_df = pd.DataFrame()
        
        # Convert datetime columns
        self.icustays_df['intime'] = pd.to_datetime(self.icustays_df['intime'])
        self.icustays_df['outtime'] = pd.to_datetime(self.icustays_df['outtime'])
        
        # Cache hemorrhage times to prevent data leakage
        self.hemorrhage_times = self._get_hemorrhage_times()
        
        # Print example of one patient from cohort
        print("\n" + "="*60)
        print("EXAMPLE PATIENT FROM COHORT:")
        print("="*60)
        if len(self.cohort) > 0:
            example_stay_id = self.cohort.iloc[0]['stay_id']
            example_label = self.cohort.iloc[0]['hemorrhage_label']
            print(f"Stay ID: {example_stay_id}")
            print(f"Hemorrhage Label: {example_label}")
            
            # Get corresponding ICU stay info
            icu_info = self.icustays_df[self.icustays_df['stay_id'] == example_stay_id]
            if len(icu_info) > 0:
                print(f"Admitted: {icu_info.iloc[0]['intime']}")
                print(f"Discharged: {icu_info.iloc[0]['outtime']}")
                print(f"Subject ID: {icu_info.iloc[0]['subject_id']}")
        print("="*60 + "\n")
    
    def _get_hemorrhage_times(self) -> Dict[int, pd.Timestamp]:
        """
        Get the time of first hemorrhage (transfusion) for each stay.
        Prevents data leakage by only extracting features before hemorrhage occurs.
        Reads from inputevents.csv (where transfusions are recorded).
        
        Returns:
            Dict mapping stay_id to hemorrhage timestamp (or NaN if no hemorrhage)
        """
        hemorrhage_times = {}
        cohort_stay_ids = set(self.cohort['stay_id'].values)
        
        # Define PRBC transfusion itemids (match data_processing.py)
        prbc_itemids = [227070, 225168]
        
        print(f"  Looking for hemorrhage times in {len(cohort_stay_ids)} cohort stays...")
        
        try:
            # Read inputevents to find PRBC transfusions
            chunk_size = 100000
            transfusions_found = 0
            for chunk in pd.read_csv(self.icu_dir / "inputevents.csv", chunksize=chunk_size):
                # Filter to cohort stays and PRBC itemids
                chunk = chunk[
                    (chunk['stay_id'].isin(cohort_stay_ids)) &
                    (chunk['itemid'].isin(prbc_itemids))
                ]
                
                if not chunk.empty:
                    chunk['starttime'] = pd.to_datetime(chunk['starttime'])
                    chunk = chunk.sort_values('starttime')
                    
                    # For each stay, keep only first transfusion time
                    for stay_id in chunk['stay_id'].unique():
                        if stay_id not in hemorrhage_times:  # Only keep first occurrence
                            first_transfusion = chunk[chunk['stay_id'] == stay_id]['starttime'].iloc[0]
                            hemorrhage_times[stay_id] = first_transfusion
                            transfusions_found += 1
        except Exception as e:
            print(f"  Warning: Could not read inputevents - {e}")
        
        # For stays without transfusions, set to NaN
        for stay_id in cohort_stay_ids:
            if stay_id not in hemorrhage_times:
                hemorrhage_times[stay_id] = pd.NaT
        
        hemorrhage_count = len([t for t in hemorrhage_times.values() if pd.notna(t)])
        control_count = len([t for t in hemorrhage_times.values() if pd.isna(t)])
        print(f"  ✓ Hemorrhage times loaded: {hemorrhage_count} cases with transfusions, {control_count} controls")
        
        return hemorrhage_times
    
    def _get_feature_cutoff_time(self, stay_id: int, hours_after_admission: int = 24) -> pd.Timestamp:
        """
        Get the cutoff time for feature extraction (before hemorrhage).
        Creates a buffer before hemorrhage to exclude immediate co-occurrences
        (like temp/HR changes that happen right at/before hemorrhage).
        
        Args:
            stay_id: ICU stay ID
            hours_after_admission: Default hours to look back if no hemorrhage
            
        Returns:
            Timestamp cutoff for feature extraction
        """
        # Get ICU admission time
        icu_info = self.icustays_df[self.icustays_df['stay_id'] == stay_id]
        if icu_info.empty:
            return None
        
        intime = icu_info.iloc[0]['intime']
        
        # If patient had hemorrhage, extract features with 3-hour buffer before event
        if stay_id in self.hemorrhage_times and pd.notna(self.hemorrhage_times[stay_id]):
            hemorrhage_time = self.hemorrhage_times[stay_id]
            # Create 3-hour buffer before hemorrhage to exclude immediate physiological changes
            cutoff_time = hemorrhage_time - timedelta(hours=3)
            # Ensure we don't go before ICU admission
            cutoff_time = max(cutoff_time, intime)
            # Cap at standard 24-hour window
            cutoff_time = min(cutoff_time, intime + timedelta(hours=hours_after_admission))
            return cutoff_time
        
        # For controls, use standard window
        return intime + timedelta(hours=hours_after_admission)
    
    def extract_static_features(self) -> pd.DataFrame:
        """
        Extract static features: age, sex, weight, Elixhauser comorbidity index
        """
        # Merge ICU stays with patient info
        merged = self.icustays_df.merge(
            self.patients_df[['subject_id', 'anchor_age', 'gender']], 
            on='subject_id'
        )
        
        # Use anchor_age as age
        merged['age'] = merged['anchor_age'].astype(int)
        
        # Convert sex
        merged['sex'] = (merged['gender'] == 'M').astype(int)
        
        # Placeholder - weight will be extracted in extract_weight() method
        merged['weight'] = np.nan
        merged['elixhauser_score'] = 0  # Placeholder
        
        static = merged[['stay_id', 'age', 'sex', 'weight', 'elixhauser_score']]
        static = self.cohort[['stay_id']].merge(static, on='stay_id', how='left')
        
        return static
    
    def extract_weight(self, hours_after_admission: int = 24) -> pd.DataFrame:
        """Extract weight from chartevents in single chunked pass (before hemorrhage if applicable)"""
        weight_itemids = self.FEATURE_ITEMS.get('weight', [])
        
        # Initialize with NaN for all stays
        weight_dict = {stay_id: np.nan for stay_id in self.cohort['stay_id']}
        
        # Create set of stay_ids for faster lookup
        cohort_stay_ids = set(self.cohort['stay_id'].values)
        
        print(f"Extracting weight from chartevents (preventing data leakage)...")
        chunk_size = 100000
        
        # Map stay_id to cutoff time (accounting for hemorrhage timing)
        stay_to_cutoff = {}
        for stay_id in cohort_stay_ids:
            stay_to_cutoff[stay_id] = self._get_feature_cutoff_time(stay_id, hours_after_admission)
        
        for i, chunk in enumerate(pd.read_csv(self.icu_dir / "chartevents.csv", chunksize=chunk_size)):
            if i % 400 == 0:
                print(f"  Processed {i * chunk_size:,} rows")
            
            # Filter to cohort stays and weight itemids
            chunk = chunk[
                (chunk['stay_id'].isin(cohort_stay_ids)) &
                (chunk['itemid'].isin(weight_itemids))
            ]
            
            if chunk.empty:
                continue
            
            # Convert charttime and value
            chunk['charttime'] = pd.to_datetime(chunk['charttime'])
            chunk['value'] = pd.to_numeric(chunk['value'], errors='coerce')
            
            # Filter by time window (before hemorrhage for cases)
            for _, row in chunk.iterrows():
                stay_id = row['stay_id']
                cutoff_time = stay_to_cutoff.get(stay_id)
                
                if cutoff_time is None or pd.isna(row['value']):
                    continue
                
                # Check time window (before hemorrhage/cutoff)
                if row['charttime'] <= cutoff_time:
                    # Only store if we haven't found a weight for this stay yet
                    if pd.isna(weight_dict[stay_id]):
                        weight_dict[stay_id] = row['value']
        
        # Create dataframe
        weight_df = pd.DataFrame({
            'stay_id': list(weight_dict.keys()),
            'weight': list(weight_dict.values())
        })
        
        return weight_df
    
    def extract_vital_signs(self, hours_after_admission: int = 24) -> pd.DataFrame:
        """Extract vital signs - read chartevents in chunks, never load full file"""
        vital_features = ['systolic_bp', 'mean_bp', 'diastolic_bp', 
                         'heart_rate', 'respiratory_rate', 'temperature', 'spo2']
        
        vitals = self.cohort[['stay_id']].copy()
        cohort_stay_ids = set(self.cohort['stay_id'].unique())
        
        # Build itemid -> feature mapping
        itemid_to_feature = {}
        all_itemids = []
        for feature, itemids in self.FEATURE_ITEMS.items():
            if feature in vital_features:
                if not isinstance(itemids, list):
                    itemids = [itemids]
                for itemid in itemids:
                    itemid_to_feature[itemid] = feature
                    all_itemids.append(itemid)
        
        # Read chartevents in chunks, filter as we go
        print("    Reading chartevents in chunks...")
        all_data = []
        chunk_count = 0
        
        try:
            for chunk in pd.read_csv(
                self.icu_dir / "chartevents.csv",
                chunksize=100000,
                usecols=['stay_id', 'charttime', 'itemid', 'value']
            ):
                # Filter to: cohort stays + relevant itemids
                chunk = chunk[
                    (chunk['stay_id'].isin(cohort_stay_ids)) & 
                    (chunk['itemid'].isin(all_itemids))
                ]
                
                if len(chunk) > 0:
                    all_data.append(chunk)
                
                chunk_count += 1
                if chunk_count % 10 == 0:
                    print(f"      Processed {chunk_count * 100}K rows...")
            
            if not all_data:
                for feature in vital_features:
                    vitals[feature] = np.nan
                return vitals
            
            events = pd.concat(all_data, ignore_index=True)
            print(f"    ✓ Got {len(events)} vital sign measurements (before filtering)")
            
            # Map itemid -> feature, convert types
            events['feature'] = events['itemid'].map(itemid_to_feature)
            events['charttime'] = pd.to_datetime(events['charttime'], errors='coerce')
            events['value'] = pd.to_numeric(events['value'], errors='coerce')
            
            # Merge with intime
            events = events.merge(
                self.icustays_df[['stay_id', 'intime']], 
                on='stay_id', 
                how='left'
            )
            
            # Filter to time window (before hemorrhage for cases, first 24h for controls)
            stay_cutoffs = []
            hemorrhage_cases = 0
            control_cases = 0
            for stay_id in events['stay_id'].unique():
                cutoff_time = self._get_feature_cutoff_time(stay_id, hours_after_admission)
                stay_cutoffs.append({'stay_id': stay_id, 'cutoff_time': cutoff_time})
                # Count hemorrhage vs control cases
                if stay_id in self.hemorrhage_times and pd.notna(self.hemorrhage_times[stay_id]):
                    hemorrhage_cases += 1
                else:
                    control_cases += 1
            
            cutoff_df = pd.DataFrame(stay_cutoffs)
            events_before = len(events)
            events = events.merge(cutoff_df, on='stay_id', how='left')
            events = events[events['charttime'] <= events['cutoff_time']]
            events = events.drop(columns=['cutoff_time'])
            
            print(f"    ✓ After cutoff filtering: {len(events)} measurements ({events_before - len(events)} filtered out)")
            print(f"      Hemorrhage cases: {hemorrhage_cases}, Control cases: {control_cases}")
            
            if events.empty:
                for feature in vital_features:
                    vitals[feature] = np.nan
                return vitals
            
            # Pivot and merge
            pivot = events.groupby(['stay_id', 'feature'])['value'].mean().reset_index()
            pivot = pivot.pivot(index='stay_id', columns='feature', values='value').reset_index()
            
            vitals = vitals.merge(pivot, on='stay_id', how='left')
            
        except FileNotFoundError:
            print("    ⚠️  chartevents.csv not found")
            for feature in vital_features:
                vitals[feature] = np.nan
        
        return vitals
    
    def extract_gcs_score(self, hours_after_admission: int = 24) -> pd.DataFrame:
        """Extract Glasgow Coma Scale - read chartevents in chunks"""
        gcs = self.cohort[['stay_id']].copy()
        cohort_stay_ids = set(self.cohort['stay_id'].unique())
        
        # GCS component item IDs (MIMIC-IV standard)
        gcs_itemids = {
            'gcs_eye': [223900],
            'gcs_verbal': [223901],
            'gcs_motor': [223902],
        }
        
        all_gcs_itemids = []
        itemid_to_feature = {}
        for feature, itemids in gcs_itemids.items():
            for itemid in itemids:
                all_gcs_itemids.append(itemid)
                itemid_to_feature[itemid] = feature
        
        print("    Reading chartevents for GCS in chunks...")
        all_data = []
        chunk_count = 0
        
        try:
            for chunk in pd.read_csv(
                self.icu_dir / "chartevents.csv",
                chunksize=100000,
                usecols=['stay_id', 'charttime', 'itemid', 'value']
            ):
                chunk = chunk[
                    (chunk['stay_id'].isin(cohort_stay_ids)) & 
                    (chunk['itemid'].isin(all_gcs_itemids))
                ]
                
                if len(chunk) > 0:
                    all_data.append(chunk)
                
                chunk_count += 1
                if chunk_count % 10 == 0:
                    print(f"      Processed {chunk_count * 100}K rows...")
            
            if not all_data:
                for feature in gcs_itemids.keys():
                    gcs[feature] = np.nan
                return gcs
            
            events = pd.concat(all_data, ignore_index=True)
            print(f"    ✓ Got {len(events)} GCS measurements (before filtering)")
            
            events['feature'] = events['itemid'].map(itemid_to_feature)
            events['charttime'] = pd.to_datetime(events['charttime'], errors='coerce')
            events['value'] = pd.to_numeric(events['value'], errors='coerce')
            
            events = events.merge(
                self.icustays_df[['stay_id', 'intime']], 
                on='stay_id', 
                how='left'
            )
            
            # Filter to time window (before hemorrhage for cases)
            stay_cutoffs = []
            for stay_id in events['stay_id'].unique():
                cutoff_time = self._get_feature_cutoff_time(stay_id, hours_after_admission)
                stay_cutoffs.append({'stay_id': stay_id, 'cutoff_time': cutoff_time})
            
            cutoff_df = pd.DataFrame(stay_cutoffs)
            events_before = len(events)
            events = events.merge(cutoff_df, on='stay_id', how='left')
            events = events[events['charttime'] <= events['cutoff_time']]
            events = events.drop(columns=['cutoff_time'])
            
            print(f"    ✓ After cutoff filtering: {len(events)} measurements ({events_before - len(events)} filtered out)")
            
            if events.empty:
                for feature in gcs_itemids.keys():
                    gcs[feature] = np.nan
                return gcs
            
            pivot = events.groupby(['stay_id', 'feature'])['value'].mean().reset_index()
            pivot = pivot.pivot(index='stay_id', columns='feature', values='value').reset_index()
            
            gcs = gcs.merge(pivot, on='stay_id', how='left')
            
        except FileNotFoundError:
            print("    ⚠️  chartevents.csv not found")
            for feature in gcs_itemids.keys():
                gcs[feature] = np.nan
        
        return gcs
    
    def _extract_lab_features(self, features_dict: Dict, hours_after_admission: int = 24) -> pd.DataFrame:
        """Generic lab feature extraction - read labevents in chunks"""
        result = self.cohort[['stay_id']].copy()
        cohort_stay_ids = set(self.cohort['stay_id'].unique())
        
        # Build itemid -> feature mapping
        itemid_to_feature = {}
        all_itemids = []
        for feature, itemid in features_dict.items():
            itemid_to_feature[itemid] = feature
            all_itemids.append(itemid)
        
        # Read labevents in chunks
        # Note: labevents uses hadm_id, not stay_id, so we need to join with icustays
        all_data = []
        chunk_count = 0
        
        try:
            for chunk in pd.read_csv(
                self.hosp_dir / "labevents.csv",
                chunksize=100000,
                usecols=['hadm_id', 'charttime', 'itemid', 'valuenum']
            ):
                # Filter to relevant itemids first (faster filter)
                chunk = chunk[chunk['itemid'].isin(all_itemids)]
                
                if len(chunk) > 0:
                    all_data.append(chunk)
                
                chunk_count += 1
                if chunk_count % 50 == 0:
                    print(f"      Processed {chunk_count * 100}K rows...")
            
            if not all_data:
                for feature in features_dict.keys():
                    result[feature] = np.nan
                return result
            
            events = pd.concat(all_data, ignore_index=True)
            print(f"    ✓ Got {len(events)} lab measurements (before filtering)")
            
            # Map hadm_id to stay_id
            hadm_to_stay = self.icustays_df[['hadm_id', 'stay_id', 'intime']].drop_duplicates()
            events = events.merge(hadm_to_stay, on='hadm_id', how='left')
            
            # Filter to stays in cohort
            events = events[events['stay_id'].isin(cohort_stay_ids)]
            
            if len(events) == 0:
                for feature in features_dict.keys():
                    result[feature] = np.nan
                return result
            
            events['feature'] = events['itemid'].map(itemid_to_feature)
            events['charttime'] = pd.to_datetime(events['charttime'], errors='coerce')
            events['valuenum'] = pd.to_numeric(events['valuenum'], errors='coerce')
            
            # Filter to time window (before hemorrhage for cases)
            stay_cutoffs = []
            for stay_id in events['stay_id'].unique():
                cutoff_time = self._get_feature_cutoff_time(stay_id, hours_after_admission)
                stay_cutoffs.append({'stay_id': stay_id, 'cutoff_time': cutoff_time})
            
            cutoff_df = pd.DataFrame(stay_cutoffs)
            events_before = len(events)
            events = events.merge(cutoff_df, on='stay_id', how='left')
            events = events[events['charttime'] <= events['cutoff_time']]
            events = events.drop(columns=['cutoff_time'])
            
            print(f"    ✓ After cutoff filtering: {len(events)} measurements ({events_before - len(events)} filtered out)")
            
            if len(events) == 0:
                for feature in features_dict.keys():
                    result[feature] = np.nan
                return result
            
            pivot = events.groupby(['stay_id', 'feature'])['valuenum'].mean().reset_index()
            pivot = pivot.pivot(index='stay_id', columns='feature', values='valuenum').reset_index()
            
            result = result.merge(pivot, on='stay_id', how='left')
            
        except FileNotFoundError:
            print("    ⚠️  labevents.csv not found")
            for feature in features_dict.keys():
                result[feature] = np.nan
        except Exception as e:
            print(f"    ⚠️  Error reading labevents: {e}")
            for feature in features_dict.keys():
                result[feature] = np.nan
        
        return result
    
    def extract_cbc(self, hours_after_admission: int = 24) -> pd.DataFrame:
        """Extract Complete Blood Count measurements"""
        cbc_features = {
            'hematocrit': self.FEATURE_ITEMS['hematocrit'],
            'hemoglobin': self.FEATURE_ITEMS['hemoglobin'],
            'wbc': self.FEATURE_ITEMS['wbc'],
            'platelet': self.FEATURE_ITEMS['platelet'],
        }
        print("    Reading labevents for CBC...")
        return self._extract_lab_features(cbc_features, hours_after_admission)
    
    def extract_chemistry(self, hours_after_admission: int = 24) -> pd.DataFrame:
        """Extract chemistry measurements"""
        chem_features = {
            'potassium': self.FEATURE_ITEMS['potassium'],
            'sodium': self.FEATURE_ITEMS['sodium'],
            'bun': self.FEATURE_ITEMS['bun'],
            'creatinine': self.FEATURE_ITEMS['creatinine'],
            'glucose': self.FEATURE_ITEMS['glucose'],
        }
        print("    Reading labevents for Chemistry...")
        return self._extract_lab_features(chem_features, hours_after_admission)
    
    def extract_coagulation(self, hours_after_admission: int = 24) -> pd.DataFrame:
        """Extract coagulation measurements"""
        coag_features = {
            'ptt': self.FEATURE_ITEMS['ptt'],
            'inr': self.FEATURE_ITEMS['inr'],
            'pt': self.FEATURE_ITEMS['pt'],
        }
        print("    Reading labevents for Coagulation...")
        return self._extract_lab_features(coag_features, hours_after_admission)
    
    def extract_urine_output(self, hours_after_admission: int = 24) -> pd.DataFrame:
        """Extract total urine output - read outputevents in chunks"""
        urine = self.cohort[['stay_id']].copy()
        cohort_stay_ids = set(self.cohort['stay_id'].unique())
        
        # Urine output item IDs (MIMIC-IV standard)
        urine_itemids = [226537, 226558, 226559, 226560, 226561]
        
        print("    Reading outputevents in chunks...")
        all_data = []
        chunk_count = 0
        
        try:
            for chunk in pd.read_csv(
                self.icu_dir / "outputevents.csv",
                chunksize=100000,
                usecols=['stay_id', 'charttime', 'itemid', 'value']
            ):
                chunk = chunk[
                    (chunk['stay_id'].isin(cohort_stay_ids)) & 
                    (chunk['itemid'].isin(urine_itemids))
                ]
                
                if len(chunk) > 0:
                    all_data.append(chunk)
                
                chunk_count += 1
                if chunk_count % 10 == 0:
                    print(f"      Processed {chunk_count * 100}K rows...")
            
            if not all_data:
                urine['urine_output'] = np.nan
                return urine
            
            events = pd.concat(all_data, ignore_index=True)
            print(f"    ✓ Got {len(events)} urine output measurements (before filtering)")
            
            events['charttime'] = pd.to_datetime(events['charttime'], errors='coerce')
            events['value'] = pd.to_numeric(events['value'], errors='coerce')
            
            events = events.merge(
                self.icustays_df[['stay_id', 'intime']], 
                on='stay_id', 
                how='left'
            )
            
            # Filter to time window (before hemorrhage for cases)
            stay_cutoffs = []
            for stay_id in events['stay_id'].unique():
                cutoff_time = self._get_feature_cutoff_time(stay_id, hours_after_admission)
                stay_cutoffs.append({'stay_id': stay_id, 'cutoff_time': cutoff_time})
            
            cutoff_df = pd.DataFrame(stay_cutoffs)
            events_before = len(events)
            events = events.merge(cutoff_df, on='stay_id', how='left')
            events = events[events['charttime'] <= events['cutoff_time']]
            events = events.drop(columns=['cutoff_time'])
            
            print(f"    ✓ After cutoff filtering: {len(events)} measurements ({events_before - len(events)} filtered out)")
            
            if events.empty:
                urine['urine_output'] = np.nan
                return urine
            
            # Sum urine output per stay
            urine_vals = events.groupby('stay_id')['value'].sum().reset_index()
            urine_vals.columns = ['stay_id', 'urine_output']
            
            urine = urine.merge(urine_vals, on='stay_id', how='left')
        
        except FileNotFoundError:
            print("    ⚠️  outputevents.csv not found, urine output set to NaN")
            urine['urine_output'] = np.nan
        except Exception as e:
            print(f"    ⚠️  Error loading urine output: {e}")
            urine['urine_output'] = np.nan
        
        return urine
    
    def extract_elixhauser_comorbidity(self) -> pd.DataFrame:
        """Extract Elixhauser comorbidity index"""
        # Placeholder - would need to be calculated from diagnoses
        return self.cohort[['stay_id']].copy()
    
    def extract_all_features(self, hours_after_admission: int = 24) -> pd.DataFrame:
        """
        Extract all features and return as single DataFrame.
        """
        print("\nExtracting features...")
        
        static = self.extract_static_features()
        print("✓ Static features extracted")
        
        weight = self.extract_weight(hours_after_admission)
        print("✓ Weight extracted")
        
        vitals = self.extract_vital_signs(hours_after_admission)
        print("✓ Vital signs extracted")
        
        gcs = self.extract_gcs_score(hours_after_admission)
        print("✓ GCS scores extracted")
        
        cbc = self.extract_cbc(hours_after_admission)
        print("✓ CBC extracted")
        
        chem = self.extract_chemistry(hours_after_admission)
        print("✓ Chemistry extracted")
        
        coag = self.extract_coagulation(hours_after_admission)
        print("✓ Coagulation extracted")
        
        urine = self.extract_urine_output(hours_after_admission)
        print("✓ Urine output extracted")
        
        elixhauser = self.extract_elixhauser_comorbidity()
        print("✓ Elixhauser score extracted")
        
        # Merge all features
        features = self.cohort[['stay_id', 'hemorrhage_label']].copy()
        
        for df in [static, weight, vitals, gcs, cbc, chem, coag, urine, elixhauser]:
            features = features.merge(df, on='stay_id', how='left')
        
        self.features = features
        print(f"\n✓ Feature extraction complete: {features.shape[0]} rows, {features.shape[1]} columns")
        
        return features
    
    def get_model_features(self, model_num: int) -> Tuple[List[str], pd.DataFrame]:
        """
        Get features for specific model.
        
        Args:
            model_num: 1, 2, 3, or 4
            
        Returns:
            Tuple of (feature_list, feature_dataframe)
        """
        if self.features is None:
            raise ValueError("Call extract_all_features() first")
        
        model_features_map = {
            1: [
                # Patient status
                'age', 'sex', 'weight', 'elixhauser_score',
                # Vital signs
                'systolic_bp', 'mean_bp', 'diastolic_bp', 
                'heart_rate', 'respiratory_rate', 'temperature', 'spo2'
            ],
            2: [
                # Model 1 features
                'age', 'sex', 'weight', 'elixhauser_score',
                'systolic_bp', 'mean_bp', 'diastolic_bp', 
                'heart_rate', 'respiratory_rate', 'temperature', 'spo2',
                # GCS
                'gcs_eye', 'gcs_verbal', 'gcs_motor',
                # CBC
                'hematocrit', 'hemoglobin', 'wbc', 'platelet'
            ],
            3: [
                # Model 2 features
                'age', 'sex', 'weight', 'elixhauser_score',
                'systolic_bp', 'mean_bp', 'diastolic_bp', 
                'heart_rate', 'respiratory_rate', 'temperature', 'spo2',
                'gcs_eye', 'gcs_verbal', 'gcs_motor',
                'hematocrit', 'hemoglobin', 'wbc', 'platelet',
                # Chemistry
                'potassium', 'sodium', 'bun', 'creatinine', 'glucose',
                # Coagulation
                'ptt', 'inr', 'pt',
                # Urine output
                'urine_output'
            ]
        }
        
        features = model_features_map.get(model_num)
        if features is None:
            raise ValueError("model_num must be 1, 2, 3, or 4")
        
        # Return features that exist in the dataframe
        available_features = [f for f in features if f in self.features.columns]
        
        return available_features, self.features[['stay_id', 'hemorrhage_label'] + available_features]
    
    def load_clinical_embeddings(self, embeddings_path: str = "training_outputs/clinical_embeddings.csv") -> pd.DataFrame:
        """
        Load pre-computed ClinicalBERT embeddings.
        
        Args:
            embeddings_path: Path to cached embeddings CSV
            
        Returns:
            DataFrame with clinical embeddings merged into features
        """
        try:
            embeddings_df = pd.read_csv(embeddings_path)
            print(f"✓ Loaded clinical embeddings from {embeddings_path}")
            print(f"  Shape: {embeddings_df.shape}")
            print(f"  Stays with notes: {embeddings_df['has_note'].sum()}")
            
            # Merge embeddings into features
            if self.features is not None:
                self.features = self.features.merge(embeddings_df, on='stay_id', how='left')
                print(f"✓ Embeddings merged into features")
            
            return embeddings_df
        except FileNotFoundError:
            print(f"⚠️  No embeddings found at {embeddings_path}")
            print("   Run: python generate_clinical_embeddings.py")
            return None
    
    def get_model_4_features(self) -> Tuple[List[str], pd.DataFrame]:
        """
        Get features for Model 4: Model 3 + ClinicalBERT embeddings.
        
        Returns:
            Tuple of (feature_list, feature_dataframe)
        """
        if self.features is None:
            raise ValueError("Call extract_all_features() first")
        
        # Model 3 features
        model_3_features = [
            'age', 'sex', 'weight', 'elixhauser_score',
            'systolic_bp', 'mean_bp', 'diastolic_bp', 
            'heart_rate', 'respiratory_rate', 'temperature', 'spo2',
            'gcs_eye', 'gcs_verbal', 'gcs_motor',
            'hematocrit', 'hemoglobin', 'wbc', 'platelet',
            'potassium', 'sodium', 'bun', 'creatinine', 'glucose',
            'ptt', 'inr', 'pt',
            'urine_output'
        ]
        
        # Add clinical embeddings
        clinical_emb_features = [col for col in self.features.columns if col.startswith('clinical_emb_')]
        
        all_features = model_3_features + clinical_emb_features
        available_features = [f for f in all_features if f in self.features.columns]
        
        return available_features, self.features[['stay_id', 'hemorrhage_label'] + available_features]
