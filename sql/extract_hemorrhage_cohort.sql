-- Hemorrhage Cohort Extraction for MIMIC-IV
-- Extracts patients with hemorrhage (based on PRBC transfusions)
-- and matched control group without transfusions

-- Step 1: Get eligible ICU stays (age >= 18)
WITH eligible_stays AS (
  SELECT 
    ie.stay_id,
    ie.hadm_id,
    ie.subject_id,
    ie.intime,
    ie.outtime,
    EXTRACT(YEAR FROM ie.intime) - EXTRACT(YEAR FROM p.dob) as age_at_admission,
    EXTRACT(EPOCH FROM (ie.outtime - ie.intime)) / 3600 as los_hours
  FROM icustays ie
  JOIN admissions a ON ie.hadm_id = a.hadm_id
  JOIN patients p ON ie.subject_id = p.subject_id
  WHERE EXTRACT(YEAR FROM ie.intime) - EXTRACT(YEAR FROM p.dob) >= 18
),

-- Step 2: Get PRBC transfusions after ICU admission
prbc_transfusions AS (
  SELECT 
    ie.hadm_id,
    ie.stay_id,
    ie.starttime,
    ie.endtime,
    ie.amount,
    SUM(ie.amount) OVER (
      PARTITION BY ie.hadm_id 
      ORDER BY ie.starttime 
      ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) as cumulative_volume,
    EXTRACT(EPOCH FROM (ie.starttime - icu.intime)) / 3600 as hours_after_icu_admission
  FROM inputevents ie
  JOIN icustays icu ON ie.stay_id = icu.stay_id
  WHERE ie.itemid IN (227070, 225168)  -- PRBC transfusion item IDs
    AND ie.starttime >= icu.intime
),

-- Step 3: Identify criterion 1 - total transfusion > 1 unit (>250 mL)
criterion_1 AS (
  SELECT DISTINCT
    es.stay_id,
    es.hadm_id,
    MAX(pt.cumulative_volume) as total_prbc_volume
  FROM eligible_stays es
  LEFT JOIN prbc_transfusions pt ON es.stay_id = pt.stay_id
  GROUP BY es.stay_id, es.hadm_id
  HAVING MAX(pt.cumulative_volume) > 250
),

-- Step 4: Identify criterion 2 - >1500 mL within 3 hours
criterion_2 AS (
  SELECT DISTINCT
    es.stay_id,
    es.hadm_id,
    MIN(pt.starttime) as first_transfusion_time
  FROM eligible_stays es
  JOIN prbc_transfusions pt ON es.stay_id = pt.stay_id
  WHERE EXISTS (
    SELECT 1
    FROM prbc_transfusions pt2
    WHERE pt2.stay_id = pt.stay_id
      AND pt2.starttime >= pt.starttime
      AND pt2.starttime <= pt.starttime + INTERVAL '3 hours'
    GROUP BY pt2.stay_id
    HAVING SUM(pt2.amount) > 1500
  )
  GROUP BY es.stay_id, es.hadm_id
),

-- Step 5: Combine both criteria
hemorrhage_candidates AS (
  SELECT DISTINCT
    es.stay_id,
    es.hadm_id,
    es.subject_id,
    es.intime,
    es.outtime,
    es.age_at_admission,
    es.los_hours,
    COALESCE(c1.total_prbc_volume, 0) as criterion_1_volume,
    CASE WHEN c2.stay_id IS NOT NULL THEN 1 ELSE 0 END as criterion_2_met,
    COALESCE(c2.first_transfusion_time, c1_times.first_transfusion_time) as first_transfusion_time
  FROM eligible_stays es
  LEFT JOIN criterion_1 c1 ON es.stay_id = c1.stay_id
  LEFT JOIN criterion_2 c2 ON es.stay_id = c2.stay_id
  LEFT JOIN (
    SELECT stay_id, MIN(starttime) as first_transfusion_time
    FROM prbc_transfusions
    GROUP BY stay_id
  ) c1_times ON es.stay_id = c1_times.stay_id
  WHERE c1.stay_id IS NOT NULL OR c2.stay_id IS NOT NULL
),

-- Step 6: Exclude hemorrhage within 12 hours of ICU admission
hemorrhage_cases_final AS (
  SELECT *
  FROM hemorrhage_candidates
  WHERE EXTRACT(EPOCH FROM (first_transfusion_time - intime)) / 3600 >= 12
),

-- Step 7: Get control group (no transfusions, matched by LOS)
control_group AS (
  SELECT 
    es.stay_id,
    es.hadm_id,
    es.subject_id,
    es.intime,
    es.outtime,
    es.age_at_admission,
    es.los_hours,
    ROW_NUMBER() OVER (
      PARTITION BY hcf.stay_id 
      ORDER BY ABS(es.los_hours - hcf.los_hours)
    ) as match_rank
  FROM eligible_stays es
  CROSS JOIN hemorrhage_cases_final hcf
  WHERE NOT EXISTS (
    SELECT 1
    FROM prbc_transfusions pt
    WHERE pt.hadm_id = es.hadm_id
  )
  AND NOT EXISTS (
    SELECT 1
    FROM hemorrhage_cases_final hcf2
    WHERE hcf2.hadm_id = es.hadm_id
  )
),

-- Final output: Cases and Controls
final_cohort AS (
  SELECT 
    hcf.stay_id,
    hcf.hadm_id,
    hcf.subject_id,
    hcf.intime,
    hcf.outtime,
    hcf.age_at_admission,
    hcf.los_hours,
    1 as hemorrhage_label
  FROM hemorrhage_cases_final hcf
  
  UNION ALL
  
  SELECT 
    cg.stay_id,
    cg.hadm_id,
    cg.subject_id,
    cg.intime,
    cg.outtime,
    cg.age_at_admission,
    cg.los_hours,
    0 as hemorrhage_label
  FROM control_group cg
  WHERE match_rank <= 4
)

SELECT * FROM final_cohort
ORDER BY hadm_id, hemorrhage_label DESC;
