"""
Visualization system for consent mechanism evaluation results
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def plot_performance_comparison(results_df, output_file='mechanism_comparison.png'):
    """Create comprehensive visualization of mechanism performance"""
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Consent Mechanism Evaluation Results', fontsize=16, fontweight='bold')
    
    mechanisms = results_df['Mechanism'].values
    colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6']
    
    # 1. nDCG@10 Comparison
    ax = axes[0, 0]
    bars = ax.bar(range(len(mechanisms)), results_df['nDCG@10'], color=colors, alpha=0.7)
    ax.set_xticks(range(len(mechanisms)))
    ax.set_xticklabels(mechanisms, rotation=45, ha='right')
    ax.set_ylabel('nDCG@10')
    ax.set_title('Retrieval Quality (Higher is Better)')
    ax.set_ylim(0, 1)
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for i, bar in enumerate(bars):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}',
                ha='center', va='bottom', fontsize=9)
    
    # 2. Privacy Violation Rate
    ax = axes[0, 1]
    bars = ax.bar(range(len(mechanisms)), results_df['Privacy_Violation_Rate'] * 100, 
                  color=colors, alpha=0.7)
    ax.set_xticks(range(len(mechanisms)))
    ax.set_xticklabels(mechanisms, rotation=45, ha='right')
    ax.set_ylabel('Privacy Violation Rate (%)')
    ax.set_title('Privacy Compliance (Lower is Better)')
    ax.set_ylim(0, 100)
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for i, bar in enumerate(bars):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%',
                ha='center', va='bottom', fontsize=9)
    
    # 3. Consent Accuracy
    ax = axes[0, 2]
    bars = ax.bar(range(len(mechanisms)), results_df['Consent_Accuracy'] * 100,
                  color=colors, alpha=0.7)
    ax.set_xticks(range(len(mechanisms)))
    ax.set_xticklabels(mechanisms, rotation=45, ha='right')
    ax.set_ylabel('Consent Accuracy (%)')
    ax.set_title('Consent Compliance (Higher is Better)')
    ax.set_ylim(0, 100)
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for i, bar in enumerate(bars):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%',
                ha='center', va='bottom', fontsize=9)
    
    # 4. Recall@10
    ax = axes[1, 0]
    bars = ax.bar(range(len(mechanisms)), results_df['Recall@10'], color=colors, alpha=0.7)
    ax.set_xticks(range(len(mechanisms)))
    ax.set_xticklabels(mechanisms, rotation=45, ha='right')
    ax.set_ylabel('Recall@10')
    ax.set_title('Coverage of Relevant Documents')
    ax.set_ylim(0, 1)
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for i, bar in enumerate(bars):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}',
                ha='center', va='bottom', fontsize=9)
    
    # 5. Latency
    ax = axes[1, 1]
    bars = ax.bar(range(len(mechanisms)), results_df['Avg_Latency_ms'], 
                  color=colors, alpha=0.7)
    ax.set_xticks(range(len(mechanisms)))
    ax.set_xticklabels(mechanisms, rotation=45, ha='right')
    ax.set_ylabel('Latency (ms)')
    ax.set_title('Retrieval Speed (Lower is Better)')
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for i, bar in enumerate(bars):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}',
                ha='center', va='bottom', fontsize=9)
    
    # 6. Performance vs Privacy Trade-off (Pareto frontier)
    ax = axes[1, 2]
    scatter = ax.scatter(
        results_df['Privacy_Violation_Rate'] * 100,
        results_df['nDCG@10'],
        s=200,
        c=range(len(mechanisms)),
        cmap='viridis',
        alpha=0.7,
        edgecolors='black',
        linewidths=2
    )
    
    # Add labels for each point
    for i, mech in enumerate(mechanisms):
        ax.annotate(
            f"{i+1}",
            (results_df['Privacy_Violation_Rate'].iloc[i] * 100, 
             results_df['nDCG@10'].iloc[i]),
            fontsize=12,
            fontweight='bold',
            ha='center',
            va='center'
        )
    
    ax.set_xlabel('Privacy Violation Rate (%)')
    ax.set_ylabel('nDCG@10')
    ax.set_title('Performance vs Privacy Trade-off')
    ax.grid(alpha=0.3)
    
    # Add legend
    legend_labels = [f"{i+1}. {mech}" for i, mech in enumerate(mechanisms)]
    ax.legend(handles=[plt.Line2D([0], [0], marker='o', color='w', 
                                markerfacecolor=plt.cm.viridis(i/len(mechanisms)), 
                                markersize=10, label=label)
                    for i, label in enumerate(legend_labels)],
            loc='best', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\nVisualization saved to: {output_file}")
    plt.close()

def plot_radar_chart(results_df, output_file='radar_comparison.png'):
    """Create radar chart comparing mechanisms across multiple dimensions"""
    
    # Normalize metrics to 0-1 scale (some need inversion)
    normalized = results_df.copy()
    normalized['nDCG@10_norm'] = normalized['nDCG@10']
    normalized['Recall@10_norm'] = normalized['Recall@10']
    normalized['Privacy_norm'] = 1 - normalized['Privacy_Violation_Rate']
    normalized['Consent_norm'] = normalized['Consent_Accuracy']
    normalized['Speed_norm'] = 1 - (normalized['Avg_Latency_ms'] / normalized['Avg_Latency_ms'].max())
    
    categories = ['Retrieval\nQuality', 'Recall', 'Privacy\nProtection', 
                  'Consent\nAccuracy', 'Speed']
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12), subplot_kw=dict(projection='polar'))
    fig.suptitle('Mechanism Performance Profiles (Radar Charts)', fontsize=16, fontweight='bold')
    
    axes = axes.flatten()
    
    for idx, (_, row) in enumerate(normalized.iterrows()):
        if idx >= len(axes):
            break
            
        ax = axes[idx]
        
        values = [
            row['nDCG@10_norm'],
            row['Recall@10_norm'],
            row['Privacy_norm'],
            row['Consent_norm'],
            row['Speed_norm']
        ]
        values += values[:1]  # Complete the circle
        
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        angles += angles[:1]
        
        ax.plot(angles, values, 'o-', linewidth=2, label=row['Mechanism'])
        ax.fill(angles, values, alpha=0.25)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, size=8)
        ax.set_ylim(0, 1)
        ax.set_title(row['Mechanism'], fontsize=12, fontweight='bold', pad=20)
        ax.grid(True)
    
    # Remove extra subplot
    if len(normalized) < len(axes):
        fig.delaxes(axes[-1])
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Radar chart saved to: {output_file}")
    plt.close()

def create_summary_table(results_df, output_file='summary_table.png'):
    """Create a formatted summary table"""
    
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.axis('tight')
    ax.axis('off')
    
    # Format the data
    display_data = results_df.copy()
    display_data['nDCG@10'] = display_data['nDCG@10'].map('{:.4f}'.format)
    display_data['Recall@10'] = display_data['Recall@10'].map('{:.4f}'.format)
    display_data['Privacy_Violation_Rate'] = display_data['Privacy_Violation_Rate'].map('{:.2%}'.format)
    display_data['Consent_Accuracy'] = display_data['Consent_Accuracy'].map('{:.2%}'.format)
    display_data['Avg_Latency_ms'] = display_data['Avg_Latency_ms'].map('{:.2f}ms'.format)
    
    # Create table
    table = ax.table(cellText=display_data.values,
                    colLabels=display_data.columns,
                    cellLoc='center',
                    loc='center',
                    bbox=[0, 0, 1, 1])
    
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 2)
    
    # Style header
    for i in range(len(display_data.columns)):
        table[(0, i)].set_facecolor('#3498db')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Alternate row colors
    for i in range(1, len(display_data) + 1):
        for j in range(len(display_data.columns)):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#ecf0f1')
    
    plt.title('Consent Mechanism Evaluation Summary', 
             fontsize=14, fontweight='bold', pad=20)
    
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Summary table saved to: {output_file}")
    plt.close()

def generate_latex_table(results_df, output_file='results_table.tex'):
    """Generate LaTeX table for academic paper"""
    
    latex = results_df.to_latex(
        index=False,
        float_format="%.4f",
        caption="Performance comparison of consent enforcement mechanisms in RAG systems",
        label="tab:consent_mechanisms",
        position="htbp"
    )
    
    with open(output_file, 'w') as f:
        f.write(latex)
    
    print(f"LaTeX table saved to: {output_file}")

def main():
    """Generate all visualizations"""
    
    # Load results
    results = pd.read_csv('consent_mechanism_results.csv')
    
    print("Generating visualizations...")
    
    # Generate all plots
    plot_performance_comparison(results)
    plot_radar_chart(results)
    create_summary_table(results)
    generate_latex_table(results)
    
    print("\n✓ All visualizations generated successfully!")

if __name__ == "__main__":
    main()