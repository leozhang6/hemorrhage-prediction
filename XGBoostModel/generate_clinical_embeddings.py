"""
Generate ClinicalBERT embeddings from physician notes.
Separate script to pre-compute embeddings for clinical text.
Embeddings are cached to disk for reuse in Model 4.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import timedelta
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.decomposition import PCA
from typing import Dict, Tuple
import pickle


class ClinicalEmbeddingGenerator:
    """Generate and cache ClinicalBERT embeddings for physician notes."""
    
    def __init__(self, cohort_df: pd.DataFrame, hosp_dir: str = "../data/hosp", icu_dir: str = "../data/icu"):
        """
        Initialize embedding generator.
        
        Args:
            cohort_df: Cohort DataFrame with stay_id and hemorrhage_label
            hosp_dir: Path to hospital data directory
            icu_dir: Path to ICU data directory
        """
        self.cohort = cohort_df.copy()
        self.hosp_dir = Path(hosp_dir)
        self.icu_dir = Path(icu_dir)
        
        # Load ClinicalBERT
        print("Loading ClinicalBERT model...")
        self.model_name = "medicalai/ClinicalBERT"
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name)
        
        # Use GPU if available
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        print(f"  ✓ ClinicalBERT loaded on {self.device}")
    
    def _get_hemorrhage_times(self) -> Dict[int, pd.Timestamp]:
        """Get hemorrhage times from cohort (same logic as feature_extractor)"""
        hemorrhage_times = {}
        cohort_stay_ids = set(self.cohort['stay_id'].values)
        icustays_df = pd.read_csv(self.icu_dir / "icustays.csv")
        icustays_df['intime'] = pd.to_datetime(icustays_df['intime'])
        
        prbc_itemids = [227070, 225168]
        
        try:
            chunk_size = 100000
            for chunk in pd.read_csv(self.icu_dir / "inputevents.csv", chunksize=chunk_size):
                chunk = chunk[
                    (chunk['stay_id'].isin(cohort_stay_ids)) &
                    (chunk['itemid'].isin(prbc_itemids))
                ]
                
                if not chunk.empty:
                    chunk['starttime'] = pd.to_datetime(chunk['starttime'])
                    chunk = chunk.sort_values('starttime')
                    
                    for stay_id in chunk['stay_id'].unique():
                        if stay_id not in hemorrhage_times:
                            first_transfusion = chunk[chunk['stay_id'] == stay_id]['starttime'].iloc[0]
                            hemorrhage_times[stay_id] = first_transfusion
        except Exception as e:
            print(f"Warning: Could not read inputevents - {e}")
        
        # For stays without transfusions, set to NaN
        for stay_id in cohort_stay_ids:
            if stay_id not in hemorrhage_times:
                hemorrhage_times[stay_id] = pd.NaT
        
        return hemorrhage_times
    
    def _get_cutoff_time(self, stay_id: int, hemorrhage_times: Dict) -> pd.Timestamp:
        """Get cutoff time for feature extraction (3 hours before hemorrhage for cases)"""
        icustays_df = pd.read_csv(self.icu_dir / "icustays.csv")
        icustays_df['intime'] = pd.to_datetime(icustays_df['intime'])
        
        icu_info = icustays_df[icustays_df['stay_id'] == stay_id]
        if icu_info.empty:
            return None
        
        intime = icu_info.iloc[0]['intime']
        hours_after_admission = 24
        
        # If patient had hemorrhage, extract features with 3-hour buffer before event
        if stay_id in hemorrhage_times and pd.notna(hemorrhage_times[stay_id]):
            hemorrhage_time = hemorrhage_times[stay_id]
            cutoff_time = hemorrhage_time - timedelta(hours=3)
            cutoff_time = max(cutoff_time, intime)
            cutoff_time = min(cutoff_time, intime + timedelta(hours=hours_after_admission))
            return cutoff_time
        
        return intime + timedelta(hours=hours_after_admission)
    
    def _get_embedding(self, text: str) -> np.ndarray:
        """Get ClinicalBERT embedding for text"""
        if not text or len(str(text).strip()) == 0:
            return None
        
        try:
            # Tokenize and get embedding
            inputs = self.tokenizer(
                str(text)[:512],  # Truncate to max sequence length
                return_tensors="pt",
                truncation=True,
                padding=True
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model(**inputs)
            
            # Use [CLS] token embedding
            embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy()[0]
            return embedding
        except Exception as e:
            print(f"  Error generating embedding: {e}")
            return None
    
    def generate_embeddings(self, pca_dims: int = 30, cache_dir: str = "../training_outputs") -> pd.DataFrame:
        """
        Generate embeddings for most recent physician note before hemorrhage.
        
        Args:
            pca_dims: Number of dimensions to reduce to via PCA
            cache_dir: Directory to save cached embeddings
            
        Returns:
            DataFrame with embeddings
        """
        Path(cache_dir).mkdir(exist_ok=True)
        
        print("\n" + "="*60)
        print("GENERATING CLINICAL EMBEDDINGS FROM PHYSICIAN NOTES")
        print("="*60)
        
        # Get hemorrhage times and cutoff times
        hemorrhage_times = self._get_hemorrhage_times()
        icustays_df = pd.read_csv(self.icu_dir / "icustays.csv")
        icustays_df['intime'] = pd.to_datetime(icustays_df['intime'])
        
        cohort_stay_ids = set(self.cohort['stay_id'].values)
        
        # Map stay_id to hadm_id and intime
        stay_to_hadm = dict(zip(icustays_df['stay_id'], icustays_df['hadm_id']))
        stay_to_intime = dict(zip(icustays_df['stay_id'], icustays_df['intime']))
        
        # Pre-compute cutoff times for all stays (avoid re-reading icustays repeatedly)
        print("Pre-computing cutoff times for all stays...")
        stay_to_cutoff = {}
        for stay_id in cohort_stay_ids:
            intime = stay_to_intime.get(stay_id)
            if intime is None:
                continue
            
            hours_after_admission = 24
            # If patient had hemorrhage, extract features with 3-hour buffer before event
            if stay_id in hemorrhage_times and pd.notna(hemorrhage_times[stay_id]):
                hemorrhage_time = hemorrhage_times[stay_id]
                cutoff_time = hemorrhage_time - timedelta(hours=3)
                cutoff_time = max(cutoff_time, intime)
                cutoff_time = min(cutoff_time, intime + timedelta(hours=hours_after_admission))
                stay_to_cutoff[stay_id] = cutoff_time
            else:
                # For controls, use standard window
                stay_to_cutoff[stay_id] = intime + timedelta(hours=hours_after_admission)
        
        print(f"✓ Computed cutoff times for {len(stay_to_cutoff)} stays")
        
        embeddings_dict = {}
        
        # Read relevant notes
        print(f"\nReading noteevents for {len(cohort_stay_ids)} stays...")
        all_notes = []
        
        try:
            chunk_size = 50000
            for i, chunk in enumerate(pd.read_csv(self.hosp_dir / "radiology.csv", chunksize=chunk_size)):
                if len(chunk) > 0:
                    all_notes.append(chunk)
                
                if (i + 1) % 5 == 0:
                    print(f"  Processed {(i + 1) * chunk_size} rows...")
            
            if not all_notes:
                print("  ⚠️  No physician notes found")
                # Return empty embeddings dataframe
                embeddings_df = pd.DataFrame({
                    'stay_id': list(cohort_stay_ids),
                    'has_note': [False] * len(cohort_stay_ids)
                })
                for d in range(pca_dims):
                    embeddings_df[f'clinical_emb_{d}'] = np.nan
                return embeddings_df
            
            notes_df = pd.concat(all_notes, ignore_index=True)
            notes_df['charttime'] = pd.to_datetime(notes_df['charttime'])
            
            # For each stay, find most recent note before cutoff time
            print(f"\nExtracting most recent physician note before cutoff for each stay...")
            notes_found = 0
            
            # Create hadm_id to cutoff mapping
            hadm_to_cutoff = {}
            hadm_to_stay = {}
            for stay_id, hadm_id in stay_to_hadm.items():
                if hadm_id is not None:
                    cutoff = stay_to_cutoff.get(stay_id)
                    if cutoff is not None:
                        hadm_to_cutoff[hadm_id] = cutoff
                        hadm_to_stay[hadm_id] = stay_id
            
            # Filter notes to only those with relevant hadm_ids
            notes_df = notes_df[notes_df['hadm_id'].isin(hadm_to_cutoff.keys())]
            
            # For each note, check if it's before the cutoff time for that hadm
            valid_notes = []
            for _, row in notes_df.iterrows():
                hadm_id = row['hadm_id']
                cutoff = hadm_to_cutoff.get(hadm_id)
                
                if cutoff is not None and row['charttime'] <= cutoff:
                    valid_notes.append(row)
            
            if valid_notes:
                valid_df = pd.DataFrame(valid_notes)
                # Get most recent note per hadm_id
                latest_notes = valid_df.sort_values('charttime').drop_duplicates('hadm_id', keep='last')
                
                for _, row in latest_notes.iterrows():
                    hadm_id = row['hadm_id']
                    stay_id = hadm_to_stay.get(hadm_id)
                    if stay_id is not None:
                        embeddings_dict[stay_id] = {
                            'text': row['text'],
                            'charttime': row['charttime'],
                            'has_note': True
                        }
                        notes_found += 1
            
            print(f"  ✓ Found notes for {notes_found} stays")
            
        except Exception as e:
            print(f"  ⚠️  Error reading noteevents: {e}")
            # Return empty embeddings
            embeddings_df = pd.DataFrame({
                'stay_id': list(cohort_stay_ids),
                'has_note': [False] * len(cohort_stay_ids)
            })
            for d in range(pca_dims):
                embeddings_df[f'clinical_emb_{d}'] = np.nan
            return embeddings_df
        
        # Generate embeddings for notes found
        print(f"\nGenerating ClinicalBERT embeddings for {len(embeddings_dict)} notes...")
        raw_embeddings = []
        stay_ids_with_embeddings = []
        
        for i, (stay_id, note_data) in enumerate(embeddings_dict.items()):
            if (i + 1) % 100 == 0:
                print(f"  Processed {i + 1} notes...")
            
            embedding = self._get_embedding(note_data['text'])
            if embedding is not None:
                raw_embeddings.append(embedding)
                stay_ids_with_embeddings.append(stay_id)
        
        print(f"  ✓ Generated {len(raw_embeddings)} embeddings")
        
        # Apply PCA to reduce dimensions
        print(f"\nApplying PCA to reduce to {pca_dims} dimensions...")
        if len(raw_embeddings) > 0:
            raw_embeddings_array = np.array(raw_embeddings)
            
            # Fit PCA (use min to avoid overfitting if few samples)
            n_components = min(pca_dims, len(raw_embeddings) - 1)
            pca = PCA(n_components=n_components)
            reduced_embeddings = pca.fit_transform(raw_embeddings_array)
            
            # Explained variance
            explained_var = sum(pca.explained_variance_ratio_)
            print(f"  ✓ Explained variance: {explained_var:.2%}")
            
            # Save PCA for later use
            pca_path = f"{cache_dir}/clinical_pca.pkl"
            with open(pca_path, 'wb') as f:
                pickle.dump(pca, f)
            print(f"  ✓ PCA saved to {pca_path}")
        else:
            reduced_embeddings = np.array([])
        
        # Create dataframe with embeddings
        embeddings_data = {'stay_id': [], 'has_note': []}
        for d in range(pca_dims):
            embeddings_data[f'clinical_emb_{d}'] = []
        
        # Add embeddings for stays with notes
        for i, stay_id in enumerate(stay_ids_with_embeddings):
            embeddings_data['stay_id'].append(stay_id)
            embeddings_data['has_note'].append(True)
            for d in range(pca_dims):
                if d < len(reduced_embeddings[i]):
                    embeddings_data[f'clinical_emb_{d}'].append(reduced_embeddings[i][d])
                else:
                    embeddings_data[f'clinical_emb_{d}'].append(np.nan)
        
        # Add NaN embeddings for stays without notes
        for stay_id in cohort_stay_ids:
            if stay_id not in stay_ids_with_embeddings:
                embeddings_data['stay_id'].append(stay_id)
                embeddings_data['has_note'].append(False)
                for d in range(pca_dims):
                    embeddings_data[f'clinical_emb_{d}'].append(np.nan)
        
        embeddings_df = pd.DataFrame(embeddings_data)
        
        # Cache embeddings
        cache_path = f"{cache_dir}/clinical_embeddings.csv"
        embeddings_df.to_csv(cache_path, index=False)
        print(f"\n✓ Embeddings cached to {cache_path}")
        
        return embeddings_df


if __name__ == "__main__":
    """Generate embeddings for training"""
    
    # Load cohort
    cohort_path = "training_outputs/cohort.csv"
    if not Path(cohort_path).exists():
        print(f"Error: {cohort_path} not found. Run train.py first.")
        exit(1)
    
    cohort_df = pd.read_csv(cohort_path)
    
    # Generate embeddings
    generator = ClinicalEmbeddingGenerator(cohort_df)
    embeddings_df = generator.generate_embeddings(pca_dims=30, cache_dir="../training_outputs")
    
    print("\n" + "="*60)
    print("EMBEDDINGS GENERATION COMPLETE")
    print("="*60)
    print(f"Shape: {embeddings_df.shape}")
    print(f"Stays with notes: {embeddings_df['has_note'].sum()}")
    print(f"Stays without notes: {(~embeddings_df['has_note']).sum()}")
