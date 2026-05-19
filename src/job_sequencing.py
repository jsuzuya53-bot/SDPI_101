"""
Job Sequencing Optimization Module
Implements multiple scheduling algorithms to minimize tardiness.
"""

import pandas as pd
import numpy as np
from copy import deepcopy
import random


class JobSequencer:
    """
    Job Sequencing Optimizer for Hybrid Manufacturing System.
    Implements multiple algorithms and compares their performance.
    """
    
    def __init__(self, jobs_df: pd.DataFrame):
        """
        Initialize with a DataFrame of schedulable jobs.
        
        Required columns:
        - Job_ID, Processing_Time, Due_Date, Priority_Weight,
          Machine_ID, Machine_Availability, Operation_Type
        """
        self.original_df = jobs_df.copy()
        self.jobs = self._prepare_jobs(jobs_df)
        self.results = {}
    
    def _prepare_jobs(self, df: pd.DataFrame) -> list:
        """Convert DataFrame to list of job dictionaries for scheduling."""
        jobs = []
        for _, row in df.iterrows():
            job = {
                'id': row['Job_ID'],
                'processing_time': row['Processing_Time'],
                'due_date': row['Due_Date'] if pd.notna(row.get('Due_Date')) else None,
                'priority': row.get('Priority_Weight', 1),
                'machine_id': row['Machine_ID'],
                'machine_available': row['Machine_Availability'],
                'operation_type': row['Operation_Type'],
                'energy': row['Energy_Consumption'],
                'scheduled_start': row.get('Scheduled_Start'),
                'efficiency_score': row.get('Efficiency_Score', 50),
            }
            jobs.append(job)
        return jobs
    
    # ==========================================
    # ALGORITHM 1: Shortest Processing Time (SPT)
    # ==========================================
    def spt_scheduling(self) -> dict:
        """
        Shortest Processing Time First.
        Minimizes average flow time and average waiting time.
        """
        sorted_jobs = sorted(self.jobs, key=lambda x: x['processing_time'])
        metrics = self._calculate_metrics(sorted_jobs, 'SPT')
        self.results['SPT'] = metrics
        return metrics
    
    # ==========================================
    # ALGORITHM 2: Earliest Due Date (EDD)
    # ==========================================
    def edd_scheduling(self) -> dict:
        """
        Earliest Due Date First (Moore's Algorithm variant).
        Minimizes maximum tardiness.
        """
        # Filter jobs with due dates
        jobs_with_due = [j for j in self.jobs if j['due_date'] is not None]
        jobs_without_due = [j for j in self.jobs if j['due_date'] is None]
        
        # Sort by due date
        sorted_jobs = sorted(jobs_with_due, key=lambda x: x['due_date'])
        # Append jobs without due date at the end
        sorted_jobs.extend(jobs_without_due)
        
        metrics = self._calculate_metrics(sorted_jobs, 'EDD')
        self.results['EDD'] = metrics
        return metrics
    
    # ==========================================
    # ALGORITHM 3: Weighted Shortest Job First (WSJF)
    # ==========================================
    def wsjf_scheduling(self) -> dict:
        """
        Weighted Shortest Job First.
        Considers both job priority/urgency and processing time.
        WSJF Score = Priority Weight / Processing Time
        Higher score = scheduled first.
        """
        for job in self.jobs:
            # WSJF score: higher priority (weight) and shorter time = higher score
            job['wsjf_score'] = job['priority'] / max(job['processing_time'], 1)
        
        sorted_jobs = sorted(self.jobs, key=lambda x: x['wsjf_score'], reverse=True)
        metrics = self._calculate_metrics(sorted_jobs, 'WSJF')
        self.results['WSJF'] = metrics
        return metrics
    
    # ==========================================
    # ALGORITHM 4: Genetic Algorithm (GA)
    # ==========================================
    def genetic_algorithm_scheduling(self, population_size=50, generations=100, 
                                      mutation_rate=0.1, crossover_rate=0.8) -> dict:
        """
        Genetic Algorithm for job sequencing optimization.
        Objective: Minimize total weighted tardiness.
        """
        n_jobs = len(self.jobs)
        
        if n_jobs == 0:
            return {'algorithm': 'GA', 'total_tardiness': 0, 'sequence': []}
        
        # Initialize population (random permutations)
        population = [list(np.random.permutation(n_jobs)) for _ in range(population_size)]
        
        best_fitness_history = []
        best_solution = None
        best_fitness = float('inf')
        
        for gen in range(generations):
            # Evaluate fitness (total weighted tardiness - minimize)
            fitness_scores = [self._ga_fitness(individual) for individual in population]
            
            # Track best
            gen_best_idx = np.argmin(fitness_scores)
            if fitness_scores[gen_best_idx] < best_fitness:
                best_fitness = fitness_scores[gen_best_idx]
                best_solution = population[gen_best_idx].copy()
            
            best_fitness_history.append(best_fitness)
            
            # Selection (Tournament)
            new_population = []
            # Elitism: keep best 2
            sorted_indices = np.argsort(fitness_scores)
            new_population.append(population[sorted_indices[0]])
            new_population.append(population[sorted_indices[1]])
            
            while len(new_population) < population_size:
                # Tournament selection
                parent1 = self._tournament_select(population, fitness_scores)
                parent2 = self._tournament_select(population, fitness_scores)
                
                # Crossover
                if random.random() < crossover_rate:
                    child1, child2 = self._order_crossover(parent1, parent2)
                else:
                    child1, child2 = parent1.copy(), parent2.copy()
                
                # Mutation
                if random.random() < mutation_rate:
                    child1 = self._swap_mutation(child1)
                if random.random() < mutation_rate:
                    child2 = self._swap_mutation(child2)
                
                new_population.append(child1)
                if len(new_population) < population_size:
                    new_population.append(child2)
            
            population = new_population
        
        # Get best sequence
        best_sequence = [self.jobs[i] for i in best_solution]
        metrics = self._calculate_metrics(best_sequence, 'GA')
        metrics['convergence_history'] = best_fitness_history
        metrics['generations'] = generations
        metrics['population_size'] = population_size
        self.results['GA'] = metrics
        return metrics
    
    def _ga_fitness(self, individual: list) -> float:
        """Calculate fitness (total weighted tardiness) for GA individual."""
        current_time = 0
        total_weighted_tardiness = 0
        
        for idx in individual:
            job = self.jobs[idx]
            current_time += job['processing_time']
            
            if job['due_date'] is not None:
                due_timestamp = job['due_date'].timestamp() / 60  # Convert to minutes
                start_timestamp = (job.get('scheduled_start') or job['due_date']).timestamp() / 60
                relative_due = due_timestamp - start_timestamp
                tardiness = max(0, current_time - relative_due)
            else:
                tardiness = 0
            
            # Weight by priority (higher priority = more penalty for being late)
            total_weighted_tardiness += tardiness * job['priority']
        
        # Add penalty for unavailable machines
        for idx in individual:
            if not self.jobs[idx]['machine_available']:
                total_weighted_tardiness += self.jobs[idx]['processing_time'] * 0.5
        
        return total_weighted_tardiness
    
    def _tournament_select(self, population, fitness_scores, tournament_size=3):
        """Tournament selection."""
        candidates = random.sample(range(len(population)), 
                                   min(tournament_size, len(population)))
        best = min(candidates, key=lambda i: fitness_scores[i])
        return population[best].copy()
    
    def _order_crossover(self, parent1, parent2):
        """Order crossover (OX) for permutation-based encoding."""
        n = len(parent1)
        start, end = sorted(random.sample(range(n), 2))
        
        child1 = [-1] * n
        child2 = [-1] * n
        
        # Copy segment from parents
        child1[start:end] = parent1[start:end]
        child2[start:end] = parent2[start:end]
        
        # Fill remaining from other parent
        self._fill_child(child1, parent2, start, end)
        self._fill_child(child2, parent1, start, end)
        
        return child1, child2
    
    def _fill_child(self, child, parent, start, end):
        """Fill remaining positions in child from parent."""
        n = len(child)
        parent_idx = end
        child_idx = end
        
        while -1 in child:
            if parent[parent_idx % n] not in child:
                child[child_idx % n] = parent[parent_idx % n]
                child_idx += 1
            parent_idx += 1
    
    def _swap_mutation(self, individual):
        """Swap mutation: swap two random positions."""
        n = len(individual)
        i, j = random.sample(range(n), 2)
        individual[i], individual[j] = individual[j], individual[i]
        return individual
    
    # ==========================================
    # ALGORITHM 5: Priority-based with Machine Constraints
    # ==========================================
    def priority_scheduling(self) -> dict:
        """
        Priority-based scheduling considering:
        - Job priority (from Optimization Category)
        - Machine availability
        - Operation type dependencies
        """
        # Score each job: higher score = schedule first
        scored_jobs = []
        for job in self.jobs:
            score = 0
            # Priority factor (Low Efficiency = priority 4 = most urgent to fix)
            score += job['priority'] * 100
            # Machine availability bonus (available machines first)
            score += job['machine_available'] * 50
            # Shorter processing time bonus
            score += (600 - job['processing_time']) * 0.1
            # Energy efficiency bonus
            score -= job['energy'] * 0.5
            
            job_copy = job.copy()
            job_copy['priority_score'] = score
            scored_jobs.append(job_copy)
        
        sorted_jobs = sorted(scored_jobs, key=lambda x: x['priority_score'], reverse=True)
        metrics = self._calculate_metrics(sorted_jobs, 'Priority')
        self.results['Priority'] = metrics
        return metrics
    
    # ==========================================
    # ALGORITHM 6: FIFO (Baseline)
    # ==========================================
    def fifo_scheduling(self) -> dict:
        """
        First In First Out (FIFO) - Baseline comparison.
        Jobs are processed in their original order.
        """
        metrics = self._calculate_metrics(self.jobs, 'FIFO')
        self.results['FIFO'] = metrics
        return metrics
    
    # ==========================================
    # Metrics Calculation
    # ==========================================
    def _calculate_metrics(self, sequence: list, algorithm_name: str) -> dict:
        """
        Calculate scheduling performance metrics for a given sequence.
        
        Metrics:
        - Total Tardiness
        - Maximum Tardiness
        - Average Flow Time
        - Makespan
        - Number of Late Jobs
        - Total Weighted Tardiness
        """
        if not sequence:
            return {
                'algorithm': algorithm_name,
                'total_tardiness': 0,
                'max_tardiness': 0,
                'avg_flow_time': 0,
                'makespan': 0,
                'num_late_jobs': 0,
                'total_weighted_tardiness': 0,
                'sequence': [],
            }
        
        current_time = 0
        total_tardiness = 0
        max_tardiness = 0
        total_flow_time = 0
        num_late_jobs = 0
        total_weighted_tardiness = 0
        job_sequence = []
        
        for job in sequence:
            # Add waiting time if machine not available
            wait_time = 0 if job['machine_available'] else job['processing_time'] * 0.2
            
            start_time = current_time + wait_time
            completion_time = start_time + job['processing_time']
            flow_time = completion_time  # From time 0
            
            # Calculate tardiness relative to due window
            if job['due_date'] is not None and job.get('scheduled_start') is not None:
                scheduled_duration = (job['due_date'] - job['scheduled_start']).total_seconds() / 60
                tardiness = max(0, completion_time - scheduled_duration)
            else:
                tardiness = 0
            
            total_tardiness += tardiness
            max_tardiness = max(max_tardiness, tardiness)
            total_flow_time += flow_time
            total_weighted_tardiness += tardiness * job['priority']
            
            if tardiness > 0:
                num_late_jobs += 1
            
            job_sequence.append({
                'job_id': job['id'],
                'start_time': start_time,
                'completion_time': completion_time,
                'tardiness': tardiness,
                'processing_time': job['processing_time'],
            })
            
            current_time = completion_time
        
        n_jobs = len(sequence)
        makespan = current_time
        
        metrics = {
            'algorithm': algorithm_name,
            'total_tardiness': round(total_tardiness, 2),
            'max_tardiness': round(max_tardiness, 2),
            'avg_tardiness': round(total_tardiness / n_jobs, 2),
            'avg_flow_time': round(total_flow_time / n_jobs, 2),
            'makespan': round(makespan, 2),
            'num_late_jobs': num_late_jobs,
            'late_job_percentage': round(num_late_jobs / n_jobs * 100, 2),
            'total_weighted_tardiness': round(total_weighted_tardiness, 2),
            'sequence': job_sequence,
            'n_jobs': n_jobs,
        }
        
        return metrics
    
    # ==========================================
    # Run All Algorithms
    # ==========================================
    def run_all_algorithms(self, ga_generations=100, ga_population=50) -> pd.DataFrame:
        """
        Run all scheduling algorithms and return comparison DataFrame.
        """
        print("\n" + "="*70)
        print("OPTIMASI URUTAN PENJADWALAN (JOB SEQUENCING OPTIMIZATION)")
        print("="*70)
        
        print(f"\nTotal jobs to schedule: {len(self.jobs)}")
        print(f"Total processing time: {sum(j['processing_time'] for j in self.jobs)} minutes")
        
        # Run all algorithms
        print("\n[1/6] Running FIFO (Baseline)...")
        self.fifo_scheduling()
        
        print("[2/6] Running SPT (Shortest Processing Time)...")
        self.spt_scheduling()
        
        print("[3/6] Running EDD (Earliest Due Date)...")
        self.edd_scheduling()
        
        print("[4/6] Running WSJF (Weighted Shortest Job First)...")
        self.wsjf_scheduling()
        
        print("[5/6] Running Priority-based Scheduling...")
        self.priority_scheduling()
        
        print(f"[6/6] Running Genetic Algorithm (pop={ga_population}, gen={ga_generations})...")
        self.genetic_algorithm_scheduling(
            population_size=ga_population, 
            generations=ga_generations
        )
        
        # Create comparison table
        comparison_data = []
        for algo_name, metrics in self.results.items():
            comparison_data.append({
                'Algorithm': metrics['algorithm'],
                'Total_Tardiness': metrics['total_tardiness'],
                'Max_Tardiness': metrics['max_tardiness'],
                'Avg_Tardiness': metrics['avg_tardiness'],
                'Avg_Flow_Time': metrics['avg_flow_time'],
                'Makespan': metrics['makespan'],
                'Late_Jobs': metrics['num_late_jobs'],
                'Late_Job_%': metrics['late_job_percentage'],
                'Weighted_Tardiness': metrics['total_weighted_tardiness'],
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('Total_Tardiness')
        
        print("\n" + "-"*70)
        print("PERBANDINGAN ALGORITMA PENJADWALAN")
        print("-"*70)
        print(comparison_df.to_string(index=False))
        
        # Determine best algorithm
        best_algo = comparison_df.iloc[0]['Algorithm']
        baseline_tardiness = self.results['FIFO']['total_tardiness']
        best_tardiness = comparison_df.iloc[0]['Total_Tardiness']
        
        if baseline_tardiness > 0:
            improvement = (baseline_tardiness - best_tardiness) / baseline_tardiness * 100
        else:
            improvement = 0
        
        print(f"\n{'='*70}")
        print(f"ALGORITMA TERBAIK: {best_algo}")
        print(f"  - Total Tardiness: {best_tardiness:.2f} (vs FIFO: {baseline_tardiness:.2f})")
        print(f"  - Improvement: {improvement:.2f}%")
        print(f"  - Late Jobs: {comparison_df.iloc[0]['Late_Jobs']}")
        print(f"{'='*70}")
        
        self.comparison_df = comparison_df
        self.best_algorithm = best_algo
        self.improvement_pct = improvement
        
        return comparison_df
    
    def get_optimal_sequence(self) -> list:
        """Get the job sequence from the best performing algorithm."""
        if not self.results:
            self.run_all_algorithms()
        
        best_algo = self.comparison_df.iloc[0]['Algorithm']
        return self.results[best_algo]['sequence']
    
    def get_recommendations(self) -> str:
        """Generate scheduling recommendations based on analysis."""
        if not hasattr(self, 'comparison_df'):
            self.run_all_algorithms()
        
        recommendations = []
        recommendations.append("\n" + "="*70)
        recommendations.append("REKOMENDASI OPTIMASI PENJADWALAN")
        recommendations.append("="*70)
        
        best = self.comparison_df.iloc[0]
        worst = self.comparison_df.iloc[-1]
        
        recommendations.append(f"\n1. ALGORITMA REKOMENDASI: {best['Algorithm']}")
        recommendations.append(f"   - Menghasilkan total tardiness terendah: {best['Total_Tardiness']:.2f}")
        recommendations.append(f"   - Persentase job terlambat: {best['Late_Job_%']:.2f}%")
        
        recommendations.append(f"\n2. HINDARI: {worst['Algorithm']}")
        recommendations.append(f"   - Total tardiness tertinggi: {worst['Total_Tardiness']:.2f}")
        
        recommendations.append(f"\n3. IMPROVEMENT POTENTIAL:")
        recommendations.append(f"   - Dari baseline (FIFO) ke optimal: {self.improvement_pct:.2f}% pengurangan tardiness")
        
        recommendations.append(f"\n4. STRATEGI IMPLEMENTASI:")
        recommendations.append(f"   - Prioritaskan job dengan deadline terdekat (EDD principle)")
        recommendations.append(f"   - Hindari mesin dengan availability rendah untuk job kritis")
        recommendations.append(f"   - Gunakan GA untuk re-optimization periodik (setiap shift)")
        recommendations.append(f"   - Monitor dan update real-time untuk job dengan priority tinggi")
        
        recommendations.append(f"\n5. MACHINE ALLOCATION:")
        # Analyze machine utilization from optimal sequence
        machine_jobs = {}
        for job in self.jobs:
            m = job['machine_id']
            if m not in machine_jobs:
                machine_jobs[m] = {'total_time': 0, 'count': 0, 'unavailable': 0}
            machine_jobs[m]['total_time'] += job['processing_time']
            machine_jobs[m]['count'] += 1
            if not job['machine_available']:
                machine_jobs[m]['unavailable'] += 1
        
        for machine, stats in sorted(machine_jobs.items(), 
                                      key=lambda x: x[1]['total_time'], reverse=True)[:5]:
            recommendations.append(
                f"   - {machine}: {stats['count']} jobs, "
                f"{stats['total_time']} min total, "
                f"{stats['unavailable']} unavailable slots"
            )
        
        result = "\n".join(recommendations)
        print(result)
        return result
