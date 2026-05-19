"""
Main Pipeline - Job Sequencing Optimization for Hybrid Manufacturing System

Menjalankan seluruh pipeline analisis:
1. Generate/Load dataset
2. Preprocessing
3. Exploratory Data Analysis (EDA)
4. Delay Analysis
5. Job Sequencing Optimization (6 algorithms)
6. Visualization & Reporting

Usage:
    python main.py
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import load_data, preprocess_data, get_schedulable_jobs, summary_statistics
from src.eda import perform_eda
from src.delay_analysis import analyze_delays, calculate_kpi_before_optimization
from src.job_sequencing import JobSequencer
from src.visualization import generate_all_visualizations


def main():
    """Run the complete Job Sequencing Optimization pipeline."""
    
    print("╔══════════════════════════════════════════════════════════════════════╗")
    print("║  OPTIMASI URUTAN PENJADWALAN (JOB SEQUENCING OPTIMIZATION)          ║")
    print("║  Hybrid Manufacturing System - Pengurangan Keterlambatan            ║")
    print("╚══════════════════════════════════════════════════════════════════════╝")
    print(f"\nTimestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Configuration
    DATA_PATH = os.path.join('data', 'hms_production_data.csv')
    OUTPUT_DIR = 'output'
    GA_GENERATIONS = 150
    GA_POPULATION = 60
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # =============================================
    # STEP 1: Generate/Load Dataset
    # =============================================
    print("\n" + "="*70)
    print("STEP 1: LOADING DATASET")
    print("="*70)
    
    if not os.path.exists(DATA_PATH):
        print("[INFO] Dataset not found. Generating synthetic data...")
        from data.generate_dataset import generate_dataset
        df = generate_dataset(1000)
        os.makedirs('data', exist_ok=True)
        df.to_csv(DATA_PATH, index=False)
        print(f"[INFO] Dataset saved to: {DATA_PATH}")
    
    df = load_data(DATA_PATH)
    
    # =============================================
    # STEP 2: Preprocessing
    # =============================================
    print("\n" + "="*70)
    print("STEP 2: PREPROCESSING")
    print("="*70)
    
    df = preprocess_data(df)
    
    # Summary Statistics
    stats = summary_statistics(df)
    print("\n--- RINGKASAN STATISTIK ---")
    for key, value in stats.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.2f}")
        else:
            print(f"  {key}: {value}")
    
    # =============================================
    # STEP 3: Exploratory Data Analysis
    # =============================================
    print("\n" + "="*70)
    print("STEP 3: EXPLORATORY DATA ANALYSIS")
    print("="*70)
    
    perform_eda(df, OUTPUT_DIR)
    
    # =============================================
    # STEP 4: Delay Analysis
    # =============================================
    print("\n" + "="*70)
    print("STEP 4: DELAY ANALYSIS")
    print("="*70)
    
    delay_results = analyze_delays(df, OUTPUT_DIR)
    
    # KPI Before Optimization
    kpi_before = calculate_kpi_before_optimization(df)
    print("\n--- KPI SEBELUM OPTIMASI ---")
    for key, value in kpi_before.items():
        if value is not None:
            if isinstance(value, float):
                print(f"  {key}: {value:.2f}")
            else:
                print(f"  {key}: {value}")
    
    # =============================================
    # STEP 5: Job Sequencing Optimization
    # =============================================
    print("\n" + "="*70)
    print("STEP 5: JOB SEQUENCING OPTIMIZATION")
    print("="*70)
    
    # Get schedulable jobs
    schedulable_jobs = get_schedulable_jobs(df)
    
    # Initialize sequencer
    sequencer = JobSequencer(schedulable_jobs)
    
    # Run all algorithms
    comparison_df = sequencer.run_all_algorithms(
        ga_generations=GA_GENERATIONS,
        ga_population=GA_POPULATION
    )
    
    # Generate recommendations
    recommendations = sequencer.get_recommendations()
    
    # =============================================
    # STEP 6: Visualization
    # =============================================
    print("\n" + "="*70)
    print("STEP 6: GENERATING VISUALIZATIONS")
    print("="*70)
    
    generate_all_visualizations(sequencer, OUTPUT_DIR)
    
    # =============================================
    # STEP 7: Final Report
    # =============================================
    print("\n" + "="*70)
    print("STEP 7: LAPORAN AKHIR")
    print("="*70)
    
    _generate_final_report(df, delay_results, sequencer, kpi_before, OUTPUT_DIR)
    
    print("\n" + "╔══════════════════════════════════════════════════════════════════════╗")
    print("║  PIPELINE COMPLETED SUCCESSFULLY                                     ║")
    print(f"║  Output directory: {OUTPUT_DIR + '/':<51}║")
    print("╚══════════════════════════════════════════════════════════════════════╝")


def _generate_final_report(df, delay_results, sequencer, kpi_before, output_dir):
    """Generate final summary report."""
    
    report_lines = []
    report_lines.append("="*70)
    report_lines.append("LAPORAN OPTIMASI PENJADWALAN - HYBRID MANUFACTURING SYSTEM")
    report_lines.append("="*70)
    report_lines.append(f"\nTanggal Analisis: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    report_lines.append("\n\n1. RINGKASAN DATASET")
    report_lines.append("-"*40)
    report_lines.append(f"   Total Jobs: {len(df)}")
    report_lines.append(f"   Jobs Completed: {len(df[df['Job_Status']=='Completed'])}")
    report_lines.append(f"   Jobs Cancelled: {len(df[df['Job_Status']=='Cancelled'])}")
    report_lines.append(f"   Machine Availability Rate: {df['Machine_Availability'].mean()*100:.1f}%")
    
    report_lines.append("\n\n2. ANALISIS KETERLAMBATAN (SEBELUM OPTIMASI)")
    report_lines.append("-"*40)
    report_lines.append(f"   Total Tardiness: {kpi_before['total_tardiness']:.2f} menit")
    report_lines.append(f"   Max Tardiness: {kpi_before['max_tardiness']:.2f} menit")
    report_lines.append(f"   Average Tardiness: {kpi_before['avg_tardiness']:.2f} menit")
    report_lines.append(f"   Late Job Percentage: {kpi_before['late_job_percentage']:.2f}%")
    report_lines.append(f"   Number of Late Jobs: {kpi_before['number_of_late_jobs']}")
    
    report_lines.append("\n\n3. HASIL OPTIMASI")
    report_lines.append("-"*40)
    report_lines.append(f"   Algoritma Terbaik: {sequencer.best_algorithm}")
    report_lines.append(f"   Improvement vs Baseline: {sequencer.improvement_pct:.2f}%")
    
    if hasattr(sequencer, 'comparison_df'):
        report_lines.append("\n   Perbandingan Algoritma:")
        report_lines.append("   " + sequencer.comparison_df.to_string().replace('\n', '\n   '))
    
    report_lines.append("\n\n4. REKOMENDASI")
    report_lines.append("-"*40)
    report_lines.append("   - Implementasikan algoritma optimal untuk penjadwalan harian")
    report_lines.append("   - Lakukan re-optimization setiap pergantian shift")
    report_lines.append("   - Monitor mesin bottleneck dan lakukan maintenance preventif")
    report_lines.append("   - Prioritaskan job dengan efisiensi rendah untuk improvement")
    
    report_lines.append("\n\n5. OUTPUT FILES")
    report_lines.append("-"*40)
    report_lines.append(f"   - {output_dir}/01_distributions.png")
    report_lines.append(f"   - {output_dir}/02_correlation_heatmap.png")
    report_lines.append(f"   - {output_dir}/03_delay_analysis.png")
    report_lines.append(f"   - {output_dir}/04_machine_performance.png")
    report_lines.append(f"   - {output_dir}/05_delay_details.png")
    report_lines.append(f"   - {output_dir}/06_algorithm_comparison.png")
    report_lines.append(f"   - {output_dir}/07_improvement_summary.png")
    report_lines.append(f"   - {output_dir}/08_ga_convergence.png")
    report_lines.append(f"   - {output_dir}/09_gantt_chart.png")
    report_lines.append(f"   - {output_dir}/10_radar_comparison.png")
    report_lines.append(f"   - {output_dir}/final_report.txt")
    
    report_lines.append("\n" + "="*70)
    
    report_text = "\n".join(report_lines)
    print(report_text)
    
    # Save report
    report_path = os.path.join(output_dir, 'final_report.txt')
    with open(report_path, 'w') as f:
        f.write(report_text)
    print(f"\n[INFO] Report saved to: {report_path}")
    
    # Save comparison as CSV
    if hasattr(sequencer, 'comparison_df'):
        comp_path = os.path.join(output_dir, 'algorithm_comparison.csv')
        sequencer.comparison_df.to_csv(comp_path, index=False)
        print(f"[INFO] Comparison table saved to: {comp_path}")


if __name__ == '__main__':
    main()
