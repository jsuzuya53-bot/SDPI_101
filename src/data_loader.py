"""
Data Loader Module
Handles loading, cleaning, and preprocessing of HMS production data.
"""

import pandas as pd
import numpy as np
from datetime import datetime


def load_data(filepath: str) -> pd.DataFrame:
    """Load HMS production data from CSV."""
    df = pd.read_csv(filepath)
    print(f"[INFO] Dataset loaded: {df.shape[0]} records, {df.shape[1]} columns")
    return df


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocess the dataset:
    - Convert datetime columns
    - Calculate delays
    - Create derived features
    """
    df = df.copy()
    
    # Convert datetime columns
    datetime_cols = ['Scheduled_Start', 'Scheduled_End', 'Actual_Start', 'Actual_End']
    for col in datetime_cols:
        df[col] = pd.to_datetime(df[col], errors='coerce')
    
    # Calculate Scheduled Duration (minutes)
    df['Scheduled_Duration'] = (
        (df['Scheduled_End'] - df['Scheduled_Start']).dt.total_seconds() / 60
    ).round(2)
    
    # Calculate Actual Duration (minutes) - only for jobs with actual times
    df['Actual_Duration'] = np.nan
    mask = df['Actual_Start'].notna() & df['Actual_End'].notna()
    df.loc[mask, 'Actual_Duration'] = (
        (df.loc[mask, 'Actual_End'] - df.loc[mask, 'Actual_Start']).dt.total_seconds() / 60
    ).round(2)
    
    # Calculate Start Delay (minutes) - positive = late, negative = early
    df['Start_Delay'] = np.nan
    mask_start = df['Actual_Start'].notna() & df['Scheduled_Start'].notna()
    df.loc[mask_start, 'Start_Delay'] = (
        (df.loc[mask_start, 'Actual_Start'] - df.loc[mask_start, 'Scheduled_Start']).dt.total_seconds() / 60
    ).round(2)
    
    # Calculate End Delay (Tardiness) - positive = late completion
    df['Tardiness'] = np.nan
    mask_end = df['Actual_End'].notna() & df['Scheduled_End'].notna()
    df.loc[mask_end, 'Tardiness'] = (
        (df.loc[mask_end, 'Actual_End'] - df.loc[mask_end, 'Scheduled_End']).dt.total_seconds() / 60
    ).round(2)
    
    # Is Late flag
    df['Is_Late'] = (df['Tardiness'] > 0).astype(int)
    df.loc[df['Tardiness'].isna(), 'Is_Late'] = np.nan
    
    # Due Date (same as Scheduled_End for our purposes)
    df['Due_Date'] = df['Scheduled_End']
    
    # Priority Weight based on Optimization Category
    priority_map = {
        'Optimal Efficiency': 1,
        'High Efficiency': 2,
        'Moderate Efficiency': 3,
        'Low Efficiency': 4
    }
    df['Priority_Weight'] = df['Optimization_Category'].map(priority_map)
    
    # Efficiency Score (numerical encoding)
    efficiency_map = {
        'Low Efficiency': 20,
        'Moderate Efficiency': 55,
        'High Efficiency': 80,
        'Optimal Efficiency': 95
    }
    df['Efficiency_Score'] = df['Optimization_Category'].map(efficiency_map)
    
    print(f"[INFO] Preprocessing complete. Added derived features.")
    print(f"  - Columns: {list(df.columns)}")
    print(f"  - Jobs with delays: {df[df['Tardiness'] > 0].shape[0]}")
    print(f"  - Average tardiness: {df['Tardiness'].mean():.2f} minutes")
    
    return df


def get_schedulable_jobs(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter jobs that are schedulable (not cancelled, have valid data).
    Returns a DataFrame of jobs ready for sequencing optimization.
    """
    schedulable = df[
        (df['Job_Status'] != 'Cancelled') &
        (df['Processing_Time'] > 0) &
        (df['Scheduled_Start'].notna())
    ].copy()
    
    print(f"[INFO] Schedulable jobs: {schedulable.shape[0]} / {df.shape[0]}")
    return schedulable


def summary_statistics(df: pd.DataFrame) -> dict:
    """Generate summary statistics for the dataset."""
    stats = {
        'total_jobs': len(df),
        'completed_jobs': len(df[df['Job_Status'] == 'Completed']),
        'pending_jobs': len(df[df['Job_Status'] == 'Pending']),
        'cancelled_jobs': len(df[df['Job_Status'] == 'Cancelled']),
        'in_progress_jobs': len(df[df['Job_Status'] == 'In Progress']),
        'avg_processing_time': df['Processing_Time'].mean(),
        'avg_tardiness': df['Tardiness'].mean(),
        'max_tardiness': df['Tardiness'].max(),
        'late_jobs_pct': (df['Is_Late'] == 1).sum() / df['Is_Late'].notna().sum() * 100,
        'avg_energy': df['Energy_Consumption'].mean(),
        'machine_availability_rate': df['Machine_Availability'].mean() * 100,
    }
    return stats
