"""
Delay Analysis Module
Detailed analysis of delays and their causes in the HMS.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os


def analyze_delays(df: pd.DataFrame, output_dir: str = 'output') -> dict:
    """
    Perform comprehensive delay analysis.
    
    Returns:
        Dictionary with delay metrics and insights.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "="*70)
    print("ANALISIS KETERLAMBATAN (DELAY ANALYSIS)")
    print("="*70)
    
    results = {}
    
    # Filter jobs with actual completion data
    completed = df[df['Tardiness'].notna()].copy()
    
    # --- 1. Overall Delay Metrics ---
    print("\n--- 1. METRIK KETERLAMBATAN KESELURUHAN ---")
    
    total_jobs = len(completed)
    late_jobs = len(completed[completed['Tardiness'] > 0])
    early_jobs = len(completed[completed['Tardiness'] < 0])
    on_time_jobs = len(completed[completed['Tardiness'] == 0])
    
    results['total_analyzed'] = total_jobs
    results['late_jobs'] = late_jobs
    results['late_percentage'] = round(late_jobs / total_jobs * 100, 2)
    results['early_jobs'] = early_jobs
    results['on_time_jobs'] = on_time_jobs
    results['avg_tardiness'] = round(completed['Tardiness'].mean(), 2)
    results['max_tardiness'] = round(completed['Tardiness'].max(), 2)
    results['total_tardiness'] = round(completed[completed['Tardiness'] > 0]['Tardiness'].sum(), 2)
    results['std_tardiness'] = round(completed['Tardiness'].std(), 2)
    
    print(f"  Total jobs analyzed: {total_jobs}")
    print(f"  Late jobs: {late_jobs} ({results['late_percentage']}%)")
    print(f"  Early jobs: {early_jobs} ({early_jobs/total_jobs*100:.1f}%)")
    print(f"  On-time jobs: {on_time_jobs}")
    print(f"  Average tardiness: {results['avg_tardiness']} minutes")
    print(f"  Maximum tardiness: {results['max_tardiness']} minutes")
    print(f"  Total tardiness: {results['total_tardiness']} minutes")
    
    # --- 2. Delay by Operation Type ---
    print("\n--- 2. KETERLAMBATAN PER TIPE OPERASI ---")
    delay_by_op = completed.groupby('Operation_Type').agg({
        'Tardiness': ['mean', 'max', 'std', 'count'],
        'Is_Late': 'mean'
    }).round(2)
    print(delay_by_op)
    results['delay_by_operation'] = delay_by_op
    
    # --- 3. Delay by Machine ---
    print("\n--- 3. KETERLAMBATAN PER MESIN ---")
    delay_by_machine = completed.groupby('Machine_ID').agg({
        'Tardiness': ['mean', 'max', 'count'],
        'Is_Late': 'mean',
        'Processing_Time': 'mean'
    }).round(2)
    delay_by_machine.columns = ['Avg_Tardiness', 'Max_Tardiness', 'Job_Count',
                                 'Late_Rate', 'Avg_Processing_Time']
    delay_by_machine = delay_by_machine.sort_values('Avg_Tardiness', ascending=False)
    print(delay_by_machine)
    results['delay_by_machine'] = delay_by_machine
    
    # --- 4. Delay by Optimization Category ---
    print("\n--- 4. KETERLAMBATAN PER KATEGORI OPTIMASI ---")
    delay_by_cat = completed.groupby('Optimization_Category').agg({
        'Tardiness': ['mean', 'max', 'sum'],
        'Is_Late': ['sum', 'mean'],
        'Processing_Time': 'mean'
    }).round(2)
    print(delay_by_cat)
    results['delay_by_category'] = delay_by_cat
    
    # --- 5. Machine Availability Impact ---
    print("\n--- 5. DAMPAK KETERSEDIAAN MESIN ---")
    avail_impact = completed.groupby('Machine_Availability').agg({
        'Tardiness': ['mean', 'count'],
        'Is_Late': 'mean'
    }).round(2)
    print(avail_impact)
    results['availability_impact'] = avail_impact
    
    # --- 6. Identify Bottleneck Machines ---
    print("\n--- 6. IDENTIFIKASI MESIN BOTTLENECK ---")
    bottleneck_threshold = completed['Tardiness'].mean() + completed['Tardiness'].std()
    bottleneck_machines = delay_by_machine[
        delay_by_machine['Avg_Tardiness'] > bottleneck_threshold
    ]
    if len(bottleneck_machines) > 0:
        print(f"  Mesin dengan keterlambatan di atas threshold ({bottleneck_threshold:.1f} min):")
        for machine, row in bottleneck_machines.iterrows():
            print(f"    {machine}: Avg Tardiness = {row['Avg_Tardiness']:.1f} min, "
                  f"Late Rate = {row['Late_Rate']*100:.1f}%")
    else:
        print("  Tidak ada mesin bottleneck yang teridentifikasi.")
    results['bottleneck_machines'] = bottleneck_machines
    
    # --- 7. Delay Pattern Analysis ---
    print("\n--- 7. POLA KETERLAMBATAN ---")
    if 'Scheduled_Start' in completed.columns and completed['Scheduled_Start'].notna().any():
        completed_temp = completed.copy()
        completed_temp['Scheduled_Hour'] = completed_temp['Scheduled_Start'].dt.hour
        completed_temp['Scheduled_Day'] = completed_temp['Scheduled_Start'].dt.day_name()
        
        hourly_delay = completed_temp.groupby('Scheduled_Hour')['Tardiness'].mean()
        peak_hour = hourly_delay.idxmax()
        print(f"  Jam dengan keterlambatan tertinggi: {peak_hour}:00 "
              f"(Avg: {hourly_delay.max():.1f} min)")
        results['peak_delay_hour'] = peak_hour
    
    # Generate delay analysis plots
    _plot_delay_details(completed, output_dir)
    
    return results


def _plot_delay_details(df: pd.DataFrame, output_dir: str):
    """Generate detailed delay analysis plots."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Detail Analisis Keterlambatan', fontsize=14, fontweight='bold')
    
    # 1. Delay distribution with categories
    late_df = df[df['Tardiness'] > 0]
    if not late_df.empty:
        bins = [0, 15, 30, 60, 120, float('inf')]
        labels = ['<15 min', '15-30 min', '30-60 min', '60-120 min', '>120 min']
        late_df = late_df.copy()
        late_df['Delay_Category'] = pd.cut(late_df['Tardiness'], bins=bins, labels=labels)
        delay_dist = late_df['Delay_Category'].value_counts().sort_index()
        delay_dist.plot(kind='bar', ax=axes[0, 0], color=['green', 'yellowgreen', 
                                                           'orange', 'orangered', 'red'])
        axes[0, 0].set_title('Distribusi Kategori Keterlambatan')
        axes[0, 0].set_xlabel('Kategori Delay')
        axes[0, 0].set_ylabel('Jumlah Job')
        axes[0, 0].tick_params(axis='x', rotation=30)
    
    # 2. Tardiness vs Processing Time
    sns.scatterplot(data=df, x='Processing_Time', y='Tardiness', 
                    hue='Operation_Type', alpha=0.6, ax=axes[0, 1])
    axes[0, 1].axhline(y=0, color='red', linestyle='--', alpha=0.5)
    axes[0, 1].set_title('Tardiness vs Processing Time')
    axes[0, 1].set_xlabel('Processing Time (menit)')
    axes[0, 1].set_ylabel('Tardiness (menit)')
    
    # 3. Cumulative delay impact
    sorted_tardiness = df[df['Tardiness'] > 0]['Tardiness'].sort_values(ascending=False)
    if not sorted_tardiness.empty:
        cumulative = sorted_tardiness.cumsum() / sorted_tardiness.sum() * 100
        axes[1, 0].plot(range(1, len(cumulative)+1), cumulative.values, 
                        color='darkred', linewidth=2)
        axes[1, 0].axhline(y=80, color='orange', linestyle='--', 
                            label='80% total delay')
        axes[1, 0].set_title('Pareto: Akumulasi Keterlambatan')
        axes[1, 0].set_xlabel('Jumlah Job (urut dari terlambat)')
        axes[1, 0].set_ylabel('% Kumulatif Total Tardiness')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Hourly delay pattern
    if 'Scheduled_Start' in df.columns and df['Scheduled_Start'].notna().any():
        df_temp = df.copy()
        df_temp['Hour'] = df_temp['Scheduled_Start'].dt.hour
        hourly = df_temp.groupby('Hour')['Tardiness'].agg(['mean', 'count'])
        
        ax2 = axes[1, 1].twinx()
        axes[1, 1].bar(hourly.index, hourly['count'], alpha=0.3, 
                       color='steelblue', label='Jumlah Job')
        ax2.plot(hourly.index, hourly['mean'], color='red', 
                 marker='o', linewidth=2, label='Avg Tardiness')
        axes[1, 1].set_title('Pola Keterlambatan per Jam')
        axes[1, 1].set_xlabel('Jam')
        axes[1, 1].set_ylabel('Jumlah Job')
        ax2.set_ylabel('Avg Tardiness (menit)', color='red')
        axes[1, 1].legend(loc='upper left')
        ax2.legend(loc='upper right')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '05_delay_details.png'), dpi=150, bbox_inches='tight')
    plt.close()


def calculate_kpi_before_optimization(df: pd.DataFrame) -> dict:
    """Calculate KPIs before optimization (baseline)."""
    completed = df[df['Tardiness'].notna()]
    
    kpi = {
        'total_tardiness': completed[completed['Tardiness'] > 0]['Tardiness'].sum(),
        'max_tardiness': completed['Tardiness'].max(),
        'avg_tardiness': completed['Tardiness'].mean(),
        'number_of_late_jobs': (completed['Tardiness'] > 0).sum(),
        'late_job_percentage': (completed['Tardiness'] > 0).sum() / len(completed) * 100,
        'makespan': completed['Actual_Duration'].sum() if 'Actual_Duration' in completed.columns else None,
        'avg_flow_time': completed['Actual_Duration'].mean() if 'Actual_Duration' in completed.columns else None,
    }
    
    return kpi
