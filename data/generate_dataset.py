"""
Generate Synthetic Dataset for Hybrid Manufacturing System
Dataset mencakup 1000 records dengan 13 kolom sesuai spesifikasi.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random
import os

np.random.seed(42)
random.seed(42)


def generate_dataset(n_records=1000):
    """Generate synthetic HMS dataset."""
    
    # Job IDs
    job_ids = [f"JOB_{str(i+1).zfill(4)}" for i in range(n_records)]
    
    # Machine IDs (10 machines)
    machine_ids = [f"MC_{str(random.randint(1, 10)).zfill(3)}" for _ in range(n_records)]
    
    # Operation Types
    operation_types = np.random.choice(
        ['Additive', 'Subtractive', 'Hybrid'],
        size=n_records,
        p=[0.3, 0.4, 0.3]
    )
    
    # Material Used (kg) - varies by operation type
    material_used = []
    for op in operation_types:
        if op == 'Additive':
            material_used.append(round(np.random.uniform(0.5, 15.0), 2))
        elif op == 'Subtractive':
            material_used.append(round(np.random.uniform(2.0, 25.0), 2))
        else:
            material_used.append(round(np.random.uniform(1.0, 20.0), 2))
    
    # Processing Time (minutes) - varies by operation type
    processing_times = []
    for op in operation_types:
        if op == 'Additive':
            processing_times.append(int(np.random.uniform(30, 480)))
        elif op == 'Subtractive':
            processing_times.append(int(np.random.uniform(15, 300)))
        else:
            processing_times.append(int(np.random.uniform(45, 600)))
    
    # Energy Consumption (kWh) - correlated with processing time
    energy_consumption = [
        round(pt * np.random.uniform(0.05, 0.15) + np.random.uniform(1, 10), 2)
        for pt in processing_times
    ]
    
    # Machine Availability (1 = available, 0 = not available)
    machine_availability = np.random.choice([0, 1], size=n_records, p=[0.15, 0.85])
    
    # Scheduled Start and End times
    base_date = datetime(2024, 1, 1, 8, 0, 0)
    scheduled_starts = []
    scheduled_ends = []
    
    for i in range(n_records):
        # Spread across 30 days
        day_offset = random.randint(0, 29)
        hour_offset = random.randint(0, 15)  # Working hours 8-23
        start = base_date + timedelta(days=day_offset, hours=hour_offset)
        end = start + timedelta(minutes=processing_times[i])
        scheduled_starts.append(start.strftime('%Y-%m-%d %H:%M:%S'))
        scheduled_ends.append(end.strftime('%Y-%m-%d %H:%M:%S'))
    
    # Actual Start and End (with some NaN for pending/cancelled jobs)
    actual_starts = []
    actual_ends = []
    job_statuses = []
    
    for i in range(n_records):
        status_roll = random.random()
        if status_roll < 0.07:  # 7% Cancelled
            actual_starts.append(None)
            actual_ends.append(None)
            job_statuses.append('Cancelled')
        elif status_roll < 0.129:  # ~5.9% Pending
            actual_starts.append(None)
            actual_ends.append(None)
            job_statuses.append('Pending')
        else:  # ~87.1% Completed or In Progress
            sched_start = datetime.strptime(scheduled_starts[i], '%Y-%m-%d %H:%M:%S')
            # Add delay (can be negative = early, positive = late)
            delay_minutes = int(np.random.normal(15, 45))  # Mean 15 min delay
            actual_start = sched_start + timedelta(minutes=max(-30, delay_minutes))
            actual_end = actual_start + timedelta(
                minutes=int(processing_times[i] * np.random.uniform(0.85, 1.3))
            )
            actual_starts.append(actual_start.strftime('%Y-%m-%d %H:%M:%S'))
            actual_ends.append(actual_end.strftime('%Y-%m-%d %H:%M:%S'))
            
            if status_roll < 0.20:
                job_statuses.append('In Progress')
            else:
                job_statuses.append('Completed')
    
    # Optimization Category
    optimization_categories = []
    for i in range(n_records):
        # Based on delay, machine availability, and processing efficiency
        score = 50  # base score
        
        # Machine availability bonus
        if machine_availability[i] == 1:
            score += 15
        else:
            score -= 20
        
        # Job status impact
        if job_statuses[i] == 'Completed':
            score += 10
        elif job_statuses[i] == 'Cancelled':
            score -= 25
        elif job_statuses[i] == 'Pending':
            score -= 10
        
        # Processing time impact (shorter = better for scheduling)
        if processing_times[i] < 100:
            score += 10
        elif processing_times[i] > 400:
            score -= 10
        
        # Add randomness
        score += int(np.random.normal(0, 12))
        score = max(0, min(100, score))
        
        if score <= 40:
            optimization_categories.append('Low Efficiency')
        elif score <= 70:
            optimization_categories.append('Moderate Efficiency')
        elif score <= 90:
            optimization_categories.append('High Efficiency')
        else:
            optimization_categories.append('Optimal Efficiency')
    
    # Create DataFrame
    df = pd.DataFrame({
        'Job_ID': job_ids,
        'Machine_ID': machine_ids,
        'Operation_Type': operation_types,
        'Material_Used': material_used,
        'Processing_Time': processing_times,
        'Energy_Consumption': energy_consumption,
        'Machine_Availability': machine_availability,
        'Scheduled_Start': scheduled_starts,
        'Scheduled_End': scheduled_ends,
        'Actual_Start': actual_starts,
        'Actual_End': actual_ends,
        'Job_Status': job_statuses,
        'Optimization_Category': optimization_categories
    })
    
    return df


if __name__ == '__main__':
    df = generate_dataset(1000)
    
    # Save to CSV
    output_path = os.path.join(os.path.dirname(__file__), 'hms_production_data.csv')
    df.to_csv(output_path, index=False)
    
    print(f"Dataset generated: {output_path}")
    print(f"\nDataset Info:")
    print(f"Shape: {df.shape}")
    print(f"\nColumn Types:")
    print(df.dtypes)
    print(f"\nOptimization Category Distribution:")
    print(df['Optimization_Category'].value_counts())
    print(f"\nJob Status Distribution:")
    print(df['Job_Status'].value_counts())
    print(f"\nNull Values:")
    print(df.isnull().sum())
