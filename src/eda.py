"""
Exploratory Data Analysis Module
Provides comprehensive EDA for the HMS production dataset.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os


def perform_eda(df: pd.DataFrame, output_dir: str = 'output'):
    """Perform comprehensive Exploratory Data Analysis."""
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "="*70)
    print("EXPLORATORY DATA ANALYSIS - Hybrid Manufacturing System")
    print("="*70)
    
    # 1. Basic Statistics
    print("\n--- 1. STATISTIK DASAR ---")
    print(f"Total Records: {len(df)}")
    print(f"Columns: {len(df.columns)}")
    print(f"\nNumerical Summary:")
    print(df[['Processing_Time', 'Material_Used', 'Energy_Consumption', 
              'Scheduled_Duration', 'Tardiness']].describe().round(2))
    
    # 2. Distribution of Operation Types
    print("\n--- 2. DISTRIBUSI TIPE OPERASI ---")
    print(df['Operation_Type'].value_counts())
    
    # 3. Job Status Distribution
    print("\n--- 3. DISTRIBUSI STATUS PEKERJAAN ---")
    print(df['Job_Status'].value_counts())
    
    # 4. Optimization Category Distribution
    print("\n--- 4. DISTRIBUSI KATEGORI OPTIMASI ---")
    print(df['Optimization_Category'].value_counts())
    
    # 5. Machine Utilization
    print("\n--- 5. UTILISASI MESIN ---")
    machine_stats = df.groupby('Machine_ID').agg({
        'Processing_Time': ['mean', 'sum', 'count'],
        'Tardiness': 'mean',
        'Machine_Availability': 'mean'
    }).round(2)
    print(machine_stats.head(10))
    
    # Generate Plots
    _plot_distributions(df, output_dir)
    _plot_correlations(df, output_dir)
    _plot_delay_analysis(df, output_dir)
    _plot_machine_performance(df, output_dir)
    
    print(f"\n[INFO] EDA plots saved to: {output_dir}/")


def _plot_distributions(df: pd.DataFrame, output_dir: str):
    """Plot distribution charts."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Distribusi Fitur - Hybrid Manufacturing System', fontsize=14, fontweight='bold')
    
    # Processing Time Distribution
    sns.histplot(df['Processing_Time'], kde=True, ax=axes[0, 0], color='steelblue')
    axes[0, 0].set_title('Distribusi Processing Time')
    axes[0, 0].set_xlabel('Processing Time (menit)')
    
    # Material Used Distribution
    sns.histplot(df['Material_Used'], kde=True, ax=axes[0, 1], color='coral')
    axes[0, 1].set_title('Distribusi Material Used')
    axes[0, 1].set_xlabel('Material (kg)')
    
    # Energy Consumption Distribution
    sns.histplot(df['Energy_Consumption'], kde=True, ax=axes[0, 2], color='green')
    axes[0, 2].set_title('Distribusi Energy Consumption')
    axes[0, 2].set_xlabel('Energy (kWh)')
    
    # Operation Type Counts
    sns.countplot(data=df, x='Operation_Type', ax=axes[1, 0], 
                  palette='Set2', order=df['Operation_Type'].value_counts().index)
    axes[1, 0].set_title('Jumlah per Tipe Operasi')
    
    # Job Status Counts
    sns.countplot(data=df, x='Job_Status', ax=axes[1, 1],
                  palette='Set3', order=df['Job_Status'].value_counts().index)
    axes[1, 1].set_title('Jumlah per Status Pekerjaan')
    
    # Optimization Category
    order = ['Low Efficiency', 'Moderate Efficiency', 'High Efficiency', 'Optimal Efficiency']
    existing_order = [o for o in order if o in df['Optimization_Category'].values]
    sns.countplot(data=df, x='Optimization_Category', ax=axes[1, 2],
                  palette='RdYlGn', order=existing_order)
    axes[1, 2].set_title('Kategori Optimasi')
    axes[1, 2].tick_params(axis='x', rotation=20)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '01_distributions.png'), dpi=150, bbox_inches='tight')
    plt.close()


def _plot_correlations(df: pd.DataFrame, output_dir: str):
    """Plot correlation heatmap."""
    fig, ax = plt.subplots(figsize=(10, 8))
    
    numeric_cols = ['Processing_Time', 'Material_Used', 'Energy_Consumption',
                    'Machine_Availability', 'Scheduled_Duration', 'Actual_Duration',
                    'Start_Delay', 'Tardiness', 'Efficiency_Score']
    
    available_cols = [c for c in numeric_cols if c in df.columns]
    corr_matrix = df[available_cols].corr()
    
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='RdBu_r',
                center=0, ax=ax, square=True)
    ax.set_title('Korelasi antar Fitur Numerik', fontsize=13, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '02_correlation_heatmap.png'), dpi=150, bbox_inches='tight')
    plt.close()


def _plot_delay_analysis(df: pd.DataFrame, output_dir: str):
    """Plot delay analysis charts."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Analisis Keterlambatan (Delay Analysis)', fontsize=14, fontweight='bold')
    
    # Tardiness Distribution
    tardiness_data = df['Tardiness'].dropna()
    sns.histplot(tardiness_data, kde=True, ax=axes[0, 0], color='red', alpha=0.7)
    axes[0, 0].axvline(x=0, color='black', linestyle='--', label='On-time threshold')
    axes[0, 0].set_title('Distribusi Tardiness')
    axes[0, 0].set_xlabel('Tardiness (menit)')
    axes[0, 0].legend()
    
    # Tardiness by Operation Type
    sns.boxplot(data=df, x='Operation_Type', y='Tardiness', ax=axes[0, 1], palette='Set2')
    axes[0, 1].set_title('Tardiness per Tipe Operasi')
    axes[0, 1].axhline(y=0, color='red', linestyle='--', alpha=0.5)
    
    # Tardiness by Optimization Category
    order = ['Low Efficiency', 'Moderate Efficiency', 'High Efficiency', 'Optimal Efficiency']
    existing_order = [o for o in order if o in df['Optimization_Category'].values]
    sns.boxplot(data=df, x='Optimization_Category', y='Tardiness', 
                ax=axes[1, 0], palette='RdYlGn', order=existing_order)
    axes[1, 0].set_title('Tardiness per Kategori Optimasi')
    axes[1, 0].tick_params(axis='x', rotation=15)
    axes[1, 0].axhline(y=0, color='red', linestyle='--', alpha=0.5)
    
    # Late vs On-time ratio
    late_counts = df['Is_Late'].dropna().value_counts()
    labels = ['On-time/Early', 'Late']
    colors = ['#2ecc71', '#e74c3c']
    if len(late_counts) == 2:
        axes[1, 1].pie([late_counts.get(0, 0), late_counts.get(1, 0)], 
                       labels=labels, colors=colors, autopct='%1.1f%%',
                       startangle=90, explode=(0, 0.05))
    axes[1, 1].set_title('Rasio Tepat Waktu vs Terlambat')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '03_delay_analysis.png'), dpi=150, bbox_inches='tight')
    plt.close()


def _plot_machine_performance(df: pd.DataFrame, output_dir: str):
    """Plot machine performance charts."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Performa Mesin', fontsize=14, fontweight='bold')
    
    # Average tardiness per machine
    machine_tardiness = df.groupby('Machine_ID')['Tardiness'].mean().sort_values()
    machine_tardiness.plot(kind='barh', ax=axes[0], color='steelblue')
    axes[0].set_title('Rata-rata Tardiness per Mesin')
    axes[0].set_xlabel('Rata-rata Tardiness (menit)')
    axes[0].axvline(x=0, color='red', linestyle='--', alpha=0.5)
    
    # Jobs per machine
    jobs_per_machine = df.groupby('Machine_ID').size().sort_values(ascending=False)
    jobs_per_machine.plot(kind='bar', ax=axes[1], color='coral')
    axes[1].set_title('Jumlah Job per Mesin')
    axes[1].set_xlabel('Machine ID')
    axes[1].set_ylabel('Jumlah Job')
    axes[1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '04_machine_performance.png'), dpi=150, bbox_inches='tight')
    plt.close()
