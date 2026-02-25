"""
ForensicAI V8 - Module de Visualisation Avancée
===============================================

Fonctions de visualisation pour les analyses de manipulation
et la création de rapports visuels.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.figure import Figure
from matplotlib.colors import LinearSegmentedColormap
import cv2
from typing import Dict, List, Tuple, Optional


# Colormap personnalisée pour les heatmaps (vert -> jaune -> rouge)
MANIPULATION_CMAP = LinearSegmentedColormap.from_list(
    'manipulation',
    [(0, '#22c55e'), (0.5, '#eab308'), (1, '#ef4444')]
)


def create_heatmap_overlay(
    image: np.ndarray, 
    heatmap: np.ndarray, 
    alpha: float = 0.4,
    normalize: bool = True
) -> np.ndarray:
    """
    Crée une superposition de carte de chaleur sur l'image.
    
    Args:
        image: Image RGB numpy array
        heatmap: Carte de chaleur (2D array, petite taille)
        alpha: Transparence de l'overlay (0-1)
        normalize: Normaliser la heatmap entre 0-1
    
    Returns:
        Image avec overlay en RGB numpy array
    """
    h, w = image.shape[:2]
    
    # Normaliser la heatmap si nécessaire
    if normalize and heatmap.max() > 0:
        heatmap_norm = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-10)
    else:
        heatmap_norm = heatmap
    
    # Redimensionner la heatmap à la taille de l'image
    heatmap_resized = cv2.resize(heatmap_norm.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    
    # Appliquer la colormap
    heatmap_colored = plt.cm.RdYlGn_r(heatmap_resized)[:, :, :3]  # Rouge = suspect, Vert = OK
    heatmap_colored = (heatmap_colored * 255).astype(np.uint8)
    
    # Fusion avec l'image originale
    overlay = cv2.addWeighted(image, 1 - alpha, heatmap_colored, alpha, 0)
    
    return overlay


def create_region_grid_visualization(
    image: np.ndarray, 
    scores: np.ndarray,
    grid_size: int = 4,
    show_values: bool = True
) -> Figure:
    """
    Visualise les scores par région sur une grille superposée à l'image.
    
    Args:
        image: Image RGB numpy array
        scores: Scores par région (2D array grid_size x grid_size)
        grid_size: Taille de la grille
        show_values: Afficher les valeurs numériques
    
    Returns:
        Figure matplotlib
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Afficher l'image
    ax.imshow(image)
    
    h, w = image.shape[:2]
    cell_h, cell_w = h / grid_size, w / grid_size
    
    # Normaliser les scores
    if scores.max() > 0:
        scores_norm = (scores - scores.min()) / (scores.max() - scores.min() + 1e-10)
    else:
        scores_norm = scores
    
    # Dessiner les rectangles colorés
    for i in range(grid_size):
        for j in range(grid_size):
            x = j * cell_w
            y = i * cell_h
            score = scores_norm[i, j]
            
            # Couleur basée sur le score (vert -> rouge)
            color = plt.cm.RdYlGn_r(score)
            
            rect = patches.Rectangle(
                (x, y), cell_w, cell_h,
                linewidth=2,
                edgecolor='white',
                facecolor=color,
                alpha=0.4
            )
            ax.add_patch(rect)
            
            if show_values:
                ax.text(
                    x + cell_w/2, y + cell_h/2,
                    f'{scores[i, j]:.1f}',
                    ha='center', va='center',
                    fontsize=12, fontweight='bold',
                    color='white',
                    bbox=dict(boxstyle='round', facecolor='black', alpha=0.7)
                )
    
    ax.set_title('Analyse par Régions - Scores d\'Anomalie', fontsize=14, fontweight='bold')
    ax.axis('off')
    
    # Légende
    sm = plt.cm.ScalarMappable(cmap=plt.cm.RdYlGn_r, norm=plt.Normalize(0, scores.max()))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, orientation='vertical', fraction=0.046, pad=0.04)
    cbar.set_label('Score d\'Anomalie', fontsize=10)
    
    plt.tight_layout()
    return fig


def create_manipulation_report_figure(results: Dict) -> Figure:
    """
    Génère une figure récapitulative complète des analyses de manipulation.
    
    Args:
        results: Résultats de analyze_splicing()
    
    Returns:
        Figure matplotlib multi-panneaux
    """
    fig = plt.figure(figsize=(16, 12))
    
    # Layout: 3 lignes, 3 colonnes
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    image_rgb = results.get('image_rgb', np.zeros((100, 100, 3), dtype=np.uint8))
    technique_results = results.get('technique_results', {})
    
    # 1. Image originale avec verdict
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(image_rgb)
    ax1.set_title(f"Image Originale\n{results.get('verdict', '')}", fontsize=10, fontweight='bold')
    ax1.axis('off')
    
    # 2. Heatmap combinée
    ax2 = fig.add_subplot(gs[0, 1])
    combined_heatmap = results.get('combined_heatmap', np.zeros((4, 4)))
    overlay = create_heatmap_overlay(image_rgb, combined_heatmap, alpha=0.5)
    ax2.imshow(overlay)
    ax2.set_title('Carte des Anomalies', fontsize=10, fontweight='bold')
    ax2.axis('off')
    
    # 3. Score global (gauge)
    ax3 = fig.add_subplot(gs[0, 2])
    global_score = results.get('global_score', 0)
    _draw_gauge(ax3, global_score, "Score de Manipulation")
    
    # 4. ELA Zonal
    ax4 = fig.add_subplot(gs[1, 0])
    if 'ela_zonal' in technique_results and 'ela_image' in technique_results['ela_zonal']:
        ax4.imshow(technique_results['ela_zonal']['ela_image'], cmap='hot')
        score = technique_results['ela_zonal'].get('inconsistency_score', 0)
        ax4.set_title(f'ELA Zonal (Score: {score:.1f})', fontsize=10)
    else:
        ax4.text(0.5, 0.5, 'N/A', ha='center', va='center', fontsize=14)
    ax4.axis('off')
    
    # 5. Bruit résiduel
    ax5 = fig.add_subplot(gs[1, 1])
    if 'noise' in technique_results and 'noise_image' in technique_results['noise']:
        ax5.imshow(technique_results['noise']['noise_image'], cmap='gray')
        score = technique_results['noise'].get('coherence_score', 0)
        ax5.set_title(f'Bruit Résiduel (Score: {score:.1f})', fontsize=10)
    else:
        ax5.text(0.5, 0.5, 'N/A', ha='center', va='center', fontsize=14)
    ax5.axis('off')
    
    # 6. Détection de bordures
    ax6 = fig.add_subplot(gs[1, 2])
    if 'edges' in technique_results and 'edges_image' in technique_results['edges']:
        ax6.imshow(technique_results['edges']['edges_image'], cmap='gray')
        score = technique_results['edges'].get('artifact_score', 0)
        ax6.set_title(f'Bordures (Score: {score:.1f})', fontsize=10)
    else:
        ax6.text(0.5, 0.5, 'N/A', ha='center', va='center', fontsize=14)
    ax6.axis('off')
    
    # 7. Tableau récapitulatif des scores
    ax7 = fig.add_subplot(gs[2, :])
    ax7.axis('off')
    
    # Créer le tableau
    table_data = []
    table_colors = []
    
    score_mapping = {
        'illumination': ('Illumination Régionale', 'coherence_score'),
        'ela_zonal': ('ELA Zonal', 'inconsistency_score'),
        'noise': ('Cohérence Bruit', 'coherence_score'),
        'edges': ('Bordures Artificielles', 'artifact_score'),
        'texture': ('Cohérence Texture', 'coherence_score'),
        'jpeg_ghosts': ('Fantômes JPEG', 'ghost_score'),
        'copy_move': ('Copy-Move', 'copy_move_score')
    }
    
    for key, (name, score_key) in score_mapping.items():
        if key in technique_results:
            score = technique_results[key].get(score_key, 0)
            status = "🟢" if score < 25 else ("🟡" if score < 50 else "🔴")
            table_data.append([name, f"{score:.1f}", status])
            
            if score < 25:
                table_colors.append(['#d4edda', '#d4edda', '#d4edda'])
            elif score < 50:
                table_colors.append(['#fff3cd', '#fff3cd', '#fff3cd'])
            else:
                table_colors.append(['#f8d7da', '#f8d7da', '#f8d7da'])
    
    if table_data:
        table = ax7.table(
            cellText=table_data,
            colLabels=['Technique', 'Score', 'Statut'],
            cellLoc='center',
            loc='center',
            cellColours=table_colors,
            colColours=['#e9ecef', '#e9ecef', '#e9ecef']
        )
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 1.5)
    
    fig.suptitle('Rapport de Détection de Manipulation', fontsize=14, fontweight='bold', y=0.98)
    
    return fig


def _draw_gauge(ax, value: float, title: str):
    """
    Dessine un indicateur de type gauge.
    
    Args:
        ax: Axes matplotlib
        value: Valeur entre 0 et 100
        title: Titre du gauge
    """
    # Fond du gauge
    theta = np.linspace(0, np.pi, 100)
    r = 1
    
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-0.3, 1.3)
    
    # Arc de fond
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    ax.plot(x, y, color='#e0e0e0', linewidth=15, solid_capstyle='round')
    
    # Arc de valeur (coloré)
    value_clamped = np.clip(value, 0, 100)
    theta_val = np.linspace(0, np.pi * (value_clamped / 100), 50)
    
    # Couleur basée sur la valeur
    if value_clamped < 25:
        color = '#22c55e'  # Vert
    elif value_clamped < 50:
        color = '#eab308'  # Jaune
    else:
        color = '#ef4444'  # Rouge
    
    x_val = r * np.cos(theta_val)
    y_val = r * np.sin(theta_val)
    ax.plot(x_val, y_val, color=color, linewidth=15, solid_capstyle='round')
    
    # Valeur au centre
    ax.text(0, 0.3, f'{value:.0f}%', ha='center', va='center', 
            fontsize=24, fontweight='bold', color=color)
    
    # Titre
    ax.text(0, -0.1, title, ha='center', va='center', fontsize=10)
    
    # Labels
    ax.text(-1.1, 0, '0', ha='center', va='center', fontsize=8)
    ax.text(1.1, 0, '100', ha='center', va='center', fontsize=8)
    
    ax.axis('off')


def visualize_suspect_regions(
    image: np.ndarray, 
    suspect_regions: List[Dict],
    show_labels: bool = True
) -> Figure:
    """
    Dessine les régions suspectes sur l'image.
    
    Args:
        image: Image RGB numpy array
        suspect_regions: Liste des régions suspectes avec bounds
        show_labels: Afficher les étiquettes avec les raisons
    
    Returns:
        Figure matplotlib
    """
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(image)
    
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    
    for i, region in enumerate(suspect_regions[:10]):
        bounds = region.get('bounds', None)
        if bounds is None:
            continue
        
        y1, y2, x1, x2 = bounds
        color = colors[i % 10]
        
        rect = patches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1,
            linewidth=3,
            edgecolor=color,
            facecolor=color,
            alpha=0.3
        )
        ax.add_patch(rect)
        
        if show_labels:
            technique = region.get('technique', 'Inconnu')
            reason = region.get('reason', '')
            label = f"{technique}\n{reason}"
            
            ax.text(
                x1, y1 - 5,
                label,
                fontsize=8,
                color='white',
                bbox=dict(boxstyle='round', facecolor=color, alpha=0.8)
            )
    
    ax.set_title(f'Régions Suspectes Détectées ({len(suspect_regions)})', fontsize=12, fontweight='bold')
    ax.axis('off')
    
    plt.tight_layout()
    return fig


def create_comparison_figure(
    original: np.ndarray,
    analysis_images: Dict[str, np.ndarray],
    titles: Dict[str, str] = None
) -> Figure:
    """
    Crée une figure de comparaison entre l'image originale et les analyses.
    
    Args:
        original: Image originale RGB
        analysis_images: Dict de nom -> image d'analyse
        titles: Dict de nom -> titre personnalisé
    
    Returns:
        Figure matplotlib
    """
    n_images = len(analysis_images) + 1
    n_cols = min(3, n_images)
    n_rows = (n_images + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
    
    if n_rows == 1 and n_cols == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    elif n_cols == 1:
        axes = axes.reshape(-1, 1)
    
    # Image originale
    axes[0, 0].imshow(original)
    axes[0, 0].set_title('Image Originale', fontsize=10, fontweight='bold')
    axes[0, 0].axis('off')
    
    # Images d'analyse
    for idx, (name, img) in enumerate(analysis_images.items(), 1):
        row = idx // n_cols
        col = idx % n_cols
        
        if row < n_rows and col < n_cols:
            if len(img.shape) == 2:
                axes[row, col].imshow(img, cmap='hot')
            else:
                axes[row, col].imshow(img)
            
            title = titles.get(name, name) if titles else name
            axes[row, col].set_title(title, fontsize=10)
            axes[row, col].axis('off')
    
    # Cacher les axes vides
    for idx in range(n_images, n_rows * n_cols):
        row = idx // n_cols
        col = idx % n_cols
        axes[row, col].axis('off')
    
    plt.tight_layout()
    return fig
