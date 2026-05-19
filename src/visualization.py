"""
Visualization Module
Generates comprehensive charts for scheduling optimization results.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os


def plot_algorithm_comparison(comparison_df: pd.DataFrame, output_dir: str = 'output'):
    """Plot comprehensive algorithm comparison charts."""
    os.makedirs(output_dir, exist_ok=True)
    
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle('Perbandingan Algoritma Penjadwalan - Hybrid Manufacturing System', 
                 fontsize=15, fontweight='bold')
    
    algorithms = comparison_df['Algorithm'].tolist()
    colors = sns.color_palette('husl', len(algorithms))
    
    # 1. Total Tardiness
    bars = axes[0, 0].bar(algorithms, comparison_df['Total_Tardiness'], color=colors)
    axes[0, 0].set_title('Total Tardiness', fontweight='bold')
    axes[0, 0].set_ylabel('Total Tardiness (menit)')
    axes[0, 0].tick_params(axis='x', rotation=30)
    # Highlight best
    best_idx = comparison_df['Total_Tardiness'].idxmin()
    if isinstance(best_idx, int):
        bars[best_idx].set_edgecolor('gold')
        bars[best_idx].set_linewidth(3)
    
    # 2. Average Flow Time
    axes[0, 1].bar(algorithms, comparison_df['Avg_Flow_Time'], color=colors)
    axes[0, 1].set_title('Average Flow Time', fontweight='bold')
    axes[0, 1].set_ylabel('Avg Flow Time (menit)')
    axes[0, 1].tick_params(axis='x', rotation=30)
    
    # 3. Makespan
    axes[0, 2].bar(algorithms, comparison_df['Makespan'], color=colors)
    axes[0, 2].set_title('Makespan', fontweight='bold')
    axes[0, 2].set_ylabel('Makespan (menit)')
    axes[0, 2].tick_params(axis='x', rotation=30)
    
    # 4. Number of Late Jobs
    axes[1, 0].bar(algorithms, comparison_df['Late_Jobs'], color=colors)
    axes[1, 0].set_title('Jumlah Job Terlambat', fontweight='bold')
    axes[1, 0].set_ylabel('Jumlah Job')
    axes[1, 0].tick_params(axis='x', rotation=30)
    
    # 5. Late Job Percentage
    axes[1, 1].bar(algorithms, comparison_df['Late_Job_%'], color=colors)
    axes[1, 1].set_title('Persentase Job Terlambat', fontweight='bold')
    axes[1, 1].set_ylabel('Persentase (%)')
    axes[1, 1].tick_params(axis='x', rotation=30)
    axes[1, 1].axhline(y=comparison_df['Late_Job_%'].mean(), 
                        color='red', linestyle='--', label='Rata-rata')
    axes[1, 1].legend()
    
    # 6. Weighted Tardiness
    axes[1, 2].bar(algorithms, comparison_df['Weighted_Tardiness'], color=colors)
    axes[1, 2].set_title('Total Weighted Tardiness', fontweight='bold')
    axes[1, 2].set_ylabel('Weighted Tardiness')
    axes[1, 2].tick_params(axis='x', rotation=30)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '06_algorithm_comparison.png'), 
                dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Algorithm comparison plot saved.")


def plot_improvement_summary(results: dict, output_dir: str = 'output'):
    """Plot improvement summary comparing baseline vs optimized."""
    os.makedirs(output_dir, exist_ok=True)
    
    if 'FIFO' not in results or len(results) < 2:
        print("[WARNING] Need FIFO baseline and at least one other algorithm.")
        return
    
    baseline = results['FIFO']
    
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle('Improvement: FIFO (Baseline) vs Algoritma Optimal', 
                 fontsize=14, fontweight='bold')
    
    # Find best algorithm
    best_algo = min(results.keys(), 
                    key=lambda k: results[k]['total_tardiness'] if k != 'FIFO' else float('inf'))
    best = results[best_algo]
    
    # 1. Tardiness Comparison
    categories = ['FIFO\n(Baseline)', f'{best_algo}\n(Optimal)']
    values = [baseline['total_tardiness'], best['total_tardiness']]
    colors_bar = ['#e74c3c', '#2ecc71']
    
    bars = axes[0].bar(categories, values, color=colors_bar, width=0.5)
    axes[0].set_title('Total Tardiness')
    axes[0].set_ylabel('Menit')
    for bar, val in zip(bars, values):
        axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 50,
                     f'{val:.0f}', ha='center', fontweight='bold')
    
    # 2. Late Jobs Comparison
    values_late = [baseline['num_late_jobs'], best['num_late_jobs']]
    bars = axes[1].bar(categories, values_late, color=colors_bar, width=0.5)
    axes[1].set_title('Jumlah Job Terlambat')
    axes[1].set_ylabel('Jumlah')
    for bar, val in zip(bars, values_late):
        axes[1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1,
                     f'{val}', ha='center', fontweight='bold')
    
    # 3. Improvement Metrics
    metrics_names = ['Tardiness\nReduction', 'Late Jobs\nReduction', 'Flow Time\nImprovement']
    
    tard_improv = ((baseline['total_tardiness'] - best['total_tardiness']) / 
                   max(baseline['total_tardiness'], 1) * 100)
    late_improv = ((baseline['num_late_jobs'] - best['num_late_jobs']) / 
                   max(baseline['num_late_jobs'], 1) * 100)
    flow_improv = ((baseline['avg_flow_time'] - best['avg_flow_time']) / 
                   max(baseline['avg_flow_time'], 1) * 100)
    
    improvements = [tard_improv, late_improv, flow_improv]
    bar_colors = ['#2ecc71' if v > 0 else '#e74c3c' for v in improvements]
    
    bars = axes[2].bar(metrics_names, improvements, color=bar_colors, width=0.5)
    axes[2].set_title(f'Improvement (%) - {best_algo}')
    axes[2].set_ylabel('Improvement (%)')
    axes[2].axhline(y=0, color='black', linewidth=0.5)
    for bar, val in zip(bars, improvements):
        axes[2].text(bar.get_x() + bar.get_width()/2., 
                     bar.get_height() + (1 if val >= 0 else -3),
                     f'{val:.1f}%', ha='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '07_improvement_summary.png'), 
                dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Improvement summary plot saved.")


def plot_ga_convergence(convergence_history: list, output_dir: str = 'output'):
    """Plot GA convergence curve."""
    os.makedirs(output_dir, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(10, 5))
    
    generations = range(1, len(convergence_history) + 1)
    ax.plot(generations, convergence_history, color='darkblue', linewidth=2)
    ax.fill_between(generations, convergence_history, alpha=0.1, color='blue')
    
    ax.set_title('Konvergensi Genetic Algorithm', fontsize=13, fontweight='bold')
    ax.set_xlabel('Generasi')
    ax.set_ylabel('Best Fitness (Total Weighted Tardiness)')
    ax.grid(True, alpha=0.3)
    
    # Mark convergence point
    final_value = convergence_history[-1]
    ax.axhline(y=final_value, color='red', linestyle='--', alpha=0.5, 
               label=f'Final: {final_value:.2f}')
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '08_ga_convergence.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[INFO] GA convergence plot saved.")


def plot_gantt_chart(sequence: list, title: str = "Gantt Chart - Optimal Schedule",
                     max_jobs: int = 30, output_dir: str = 'output'):
    """Plot Gantt chart for job schedule (showing first N jobs)."""
    os.makedirs(output_dir, exist_ok=True)
    
    display_jobs = sequence[:max_jobs]
    
    fig, ax = plt.subplots(figsize=(14, max(6, len(display_jobs) * 0.25)))
    
    colors = plt.cm.Set3(np.linspace(0, 1, len(display_jobs)))
    
    for i, job in enumerate(display_jobs):
        start = job['start_time']
        duration = job['processing_time']
        
        # Color based on tardiness
        if job['tardiness'] > 0:
            color = '#e74c3c'  # Red for late
            alpha = 0.8
        else:
            color = '#2ecc71'  # Green for on-time
            alpha = 0.7
        
        ax.barh(i, duration, left=start, color=color, alpha=alpha, 
                edgecolor='black', linewidth=0.5)
        
        # Job label
        if duration > 20:
            ax.text(start + duration/2, i, job['job_id'], 
                    ha='center', va='center', fontsize=7)
    
    ax.set_xlabel('Waktu (menit)')
    ax.set_ylabel('Job Index')
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_yticks(range(len(display_jobs)))
    ax.set_yticklabels([j['job_id'] for j in display_jobs], fontsize=7)
    
    # Legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='#2ecc71', alpha=0.7, label='On-time'),
                       Patch(facecolor='#e74c3c', alpha=0.8, label='Late')]
    ax.legend(handles=legend_elements, loc='lower right')
    
    ax.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '09_gantt_chart.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Gantt chart saved (showing {len(display_jobs)} jobs).")


def plot_radar_comparison(comparison_df: pd.DataFrame, output_dir: str = 'output'):
    """Plot radar/spider chart comparing algorithms across multiple metrics."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Normalize metrics (0-1, where lower is better for all)
    metrics = ['Total_Tardiness', 'Avg_Flow_Time', 'Makespan', 
               'Late_Jobs', 'Weighted_Tardiness']
    
    normalized = comparison_df[metrics].copy()
    for col in metrics:
        max_val = normalized[col].max()
        if max_val > 0:
            normalized[col] = normalized[col] / max_val
    
    # Create radar chart
    categories = ['Total\nTardiness', 'Avg Flow\nTime', 'Makespan', 
                  'Late\nJobs', 'Weighted\nTardiness']
    n_cats = len(categories)
    
    angles = [n / float(n_cats) * 2 * np.pi for n in range(n_cats)]
    angles += angles[:1]  # Complete the circle
    
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    
    colors = sns.color_palette('husl', len(comparison_df))
    
    for idx, (_, row) in enumerate(comparison_df.iterrows()):
        values = normalized.iloc[idx].values.tolist()
        values += values[:1]
        
        ax.plot(angles, values, 'o-', linewidth=2, 
                label=row['Algorithm'], color=colors[idx])
        ax.fill(angles, values, alpha=0.1, color=colors[idx])
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=10)
    ax.set_title('Radar Chart - Perbandingan Algoritma\n(Lebih kecil = Lebih baik)', 
                 fontsize=13, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '10_radar_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Radar comparison chart saved.")


def generate_all_visualizations(sequencer, output_dir: str = 'output'):
    """Generate all visualization plots."""
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "="*70)
    print("GENERATING VISUALIZATIONS")
    print("="*70)
    
    # 1. Algorithm Comparison
    if hasattr(sequencer, 'comparison_df'):
        plot_algorithm_comparison(sequencer.comparison_df, output_dir)
    
    # 2. Improvement Summary
    if sequencer.results:
        plot_improvement_summary(sequencer.results, output_dir)
    
    # 3. GA Convergence
    if 'GA' in sequencer.results and 'convergence_history' in sequencer.results['GA']:
        plot_ga_convergence(sequencer.results['GA']['convergence_history'], output_dir)
    
    # 4. Gantt Chart (Optimal)
    optimal_sequence = sequencer.get_optimal_sequence()
    if optimal_sequence:
        plot_gantt_chart(optimal_sequence, 
                        f"Gantt Chart - {sequencer.best_algorithm} (Optimal)",
                        max_jobs=30, output_dir=output_dir)
    
    # 5. Radar Comparison
    if hasattr(sequencer, 'comparison_df'):
        plot_radar_comparison(sequencer.comparison_df, output_dir)
    
    print(f"\n[INFO] All visualizations saved to: {output_dir}/")
