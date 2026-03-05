"""
ForensicAI V9 - Module de Détection de Splicing/Manipulation
============================================================

Ce module implémente 10 techniques avancées pour détecter les manipulations 
partielles d'images (splicing IA/réel).

Techniques 1-7: Originales (illumination, ELA, bruit, bords, texture, JPEG, copy-move)
Techniques 8-10: Nouvelles (DCT spectrale, co-occurrence, coût de codage ZED)
"""

import numpy as np
import cv2
from PIL import Image
from scipy import ndimage
from scipy.stats import entropy as scipy_entropy
from skimage.feature import graycomatrix, graycoprops
from skimage import img_as_ubyte
from io import BytesIO
from typing import Dict, List, Tuple, Optional
import warnings

warnings.filterwarnings('ignore')


def _divide_into_grid(image: np.ndarray, grid_size: int = 4) -> List[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
    """
    Divise une image en une grille de régions.
    
    Returns:
        Liste de tuples (région, (y1, y2, x1, x2))
    """
    h, w = image.shape[:2]
    cell_h, cell_w = h // grid_size, w // grid_size
    regions = []
    
    for i in range(grid_size):
        for j in range(grid_size):
            y1, y2 = i * cell_h, (i + 1) * cell_h
            x1, x2 = j * cell_w, (j + 1) * cell_w
            region = image[y1:y2, x1:x2]
            regions.append((region, (y1, y2, x1, x2)))
    
    return regions


def analyze_regional_illumination(image_rgb: np.ndarray, grid_size: int = 4) -> Dict:
    """
    Technique 1: Analyse de Cohérence d'Illumination par Régions
    
    Divise l'image en grille et analyse la cohérence des paramètres 
    d'illumination L*a*b* entre les régions.
    
    Args:
        image_rgb: Image en format RGB numpy array
        grid_size: Taille de la grille (4 = 16 régions)
    
    Returns:
        Dict avec scores de cohérence et carte de chaleur
    """
    # Conversion en LAB
    image_lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    
    regions = _divide_into_grid(image_lab, grid_size)
    
    # Calcul des statistiques par région
    region_stats = []
    for region, bounds in regions:
        L_channel = region[:, :, 0].astype(float)
        stats = {
            'L_mean': np.mean(L_channel),
            'L_std': np.std(L_channel),
            'L_gradient_x': np.mean(np.abs(np.diff(L_channel, axis=1))),
            'L_gradient_y': np.mean(np.abs(np.diff(L_channel, axis=0))),
            'bounds': bounds
        }
        region_stats.append(stats)
    
    # Analyse de cohérence
    L_means = [s['L_mean'] for s in region_stats]
    L_stds = [s['L_std'] for s in region_stats]
    grad_x = [s['L_gradient_x'] for s in region_stats]
    grad_y = [s['L_gradient_y'] for s in region_stats]
    
    # Calcul des scores d'anomalie par région
    mean_L = np.mean(L_means)
    std_L = np.std(L_means)
    
    anomaly_scores = []
    suspect_regions = []
    
    for i, stats in enumerate(region_stats):
        # Score basé sur l'écart à la moyenne
        z_score = abs(stats['L_mean'] - mean_L) / (std_L + 1e-10)
        
        # Score basé sur la cohérence des gradients
        mean_grad = np.mean(grad_x + grad_y)
        grad_score = abs((stats['L_gradient_x'] + stats['L_gradient_y']) / 2 - mean_grad)
        
        combined_score = z_score * 0.6 + grad_score * 0.4
        anomaly_scores.append(combined_score)
        
        if z_score > 2.0:  # Plus de 2 écarts-types
            suspect_regions.append({
                'region_idx': i,
                'bounds': stats['bounds'],
                'z_score': z_score,
                'reason': 'Luminosité incohérente'
            })
    
    # Création de la carte de chaleur
    heatmap = np.zeros((grid_size, grid_size))
    for i, score in enumerate(anomaly_scores):
        row, col = i // grid_size, i % grid_size
        heatmap[row, col] = score
    
    # Score global de cohérence (0 = cohérent, 100 = incohérent)
    coherence_score = min(100, np.mean(anomaly_scores) * 25)
    
    return {
        'coherence_score': coherence_score,
        'heatmap': heatmap,
        'suspect_regions': suspect_regions,
        'region_stats': region_stats,
        'technique': 'Illumination Régionale'
    }


def detect_ela_inconsistency(image_rgb: np.ndarray, grid_size: int = 4, quality: int = 75) -> Dict:
    """
    Technique 2: Détection d'Incohérences ELA Zonales
    
    Calcule l'ELA par zones et détecte les régions avec une erreur 
    anormalement différente.
    
    Args:
        image_rgb: Image en format RGB numpy array
        grid_size: Taille de la grille
        quality: Qualité JPEG pour la recompression
    
    Returns:
        Dict avec régions suspectes et visualisation
    """
    # Compression JPEG
    pil_img = Image.fromarray(image_rgb)
    buffer = BytesIO()
    pil_img.save(buffer, format='JPEG', quality=quality)
    buffer.seek(0)
    compressed = np.array(Image.open(buffer))
    
    # Calcul ELA
    ela = cv2.absdiff(image_rgb, compressed).astype(float)
    ela_gray = np.mean(ela, axis=2)
    
    # Analyse par régions
    regions = _divide_into_grid(ela_gray, grid_size)
    
    region_ela_means = []
    region_ela_stds = []
    
    for region, bounds in regions:
        region_ela_means.append(np.mean(region))
        region_ela_stds.append(np.std(region))
    
    # Détection d'anomalies
    global_mean = np.mean(region_ela_means)
    global_std = np.std(region_ela_means)
    
    anomaly_scores = []
    suspect_regions = []
    
    for i, (ela_mean, ela_std) in enumerate(zip(region_ela_means, region_ela_stds)):
        z_score = abs(ela_mean - global_mean) / (global_std + 1e-10)
        anomaly_scores.append(z_score)
        
        if z_score > 2.5:  # Anomalie significative
            suspect_regions.append({
                'region_idx': i,
                'bounds': regions[i][1],
                'ela_mean': ela_mean,
                'z_score': z_score,
                'reason': 'ELA anormalement différent'
            })
    
    # Carte de chaleur
    heatmap = np.zeros((grid_size, grid_size))
    for i, score in enumerate(anomaly_scores):
        row, col = i // grid_size, i % grid_size
        heatmap[row, col] = score
    
    # Score global
    inconsistency_score = min(100, np.max(anomaly_scores) * 20)
    
    return {
        'inconsistency_score': inconsistency_score,
        'heatmap': heatmap,
        'ela_image': (ela_gray * 10).clip(0, 255).astype(np.uint8),
        'suspect_regions': suspect_regions,
        'technique': 'ELA Zonal'
    }


def analyze_noise_coherence(image_rgb: np.ndarray, grid_size: int = 4) -> Dict:
    """
    Technique 3: Analyse de Cohérence du Bruit par Zones
    
    Compare les patterns de bruit entre différentes régions pour 
    détecter des sources différentes.
    
    Args:
        image_rgb: Image en format RGB numpy array
        grid_size: Taille de la grille
    
    Returns:
        Dict avec analyse de cohérence du bruit
    """
    # Extraction du bruit résiduel
    blurred = cv2.GaussianBlur(image_rgb, (5, 5), 0)
    noise = cv2.absdiff(image_rgb, blurred).astype(float)
    noise_gray = np.mean(noise, axis=2)
    
    # Analyse par régions
    regions = _divide_into_grid(noise_gray, grid_size)
    
    noise_stats = []
    for region, bounds in regions:
        stats = {
            'mean': np.mean(region),
            'std': np.std(region),
            'entropy': scipy_entropy(region.flatten() + 1e-10),
            'bounds': bounds
        }
        noise_stats.append(stats)
    
    # Cohérence globale
    means = [s['mean'] for s in noise_stats]
    stds = [s['std'] for s in noise_stats]
    
    global_mean = np.mean(means)
    global_std = np.std(means)
    
    anomaly_scores = []
    suspect_regions = []
    
    for i, stats in enumerate(noise_stats):
        z_mean = abs(stats['mean'] - global_mean) / (global_std + 1e-10)
        z_std = abs(stats['std'] - np.mean(stds)) / (np.std(stds) + 1e-10)
        
        combined_z = (z_mean + z_std) / 2
        anomaly_scores.append(combined_z)
        
        if combined_z > 2.0:
            suspect_regions.append({
                'region_idx': i,
                'bounds': stats['bounds'],
                'z_score': combined_z,
                'reason': 'Pattern de bruit incohérent'
            })
    
    # Carte de chaleur
    heatmap = np.zeros((grid_size, grid_size))
    for i, score in enumerate(anomaly_scores):
        row, col = i // grid_size, i % grid_size
        heatmap[row, col] = score
    
    coherence_score = min(100, np.mean(anomaly_scores) * 25)
    
    return {
        'coherence_score': coherence_score,
        'heatmap': heatmap,
        'noise_image': (noise_gray * 5).clip(0, 255).astype(np.uint8),
        'suspect_regions': suspect_regions,
        'technique': 'Cohérence Bruit'
    }


def detect_edge_artifacts(image_rgb: np.ndarray, threshold: float = 0.15) -> Dict:
    """
    Technique 4: Détection de Bordures Artificielles
    
    Analyse les bordures pour détecter les transitions artificielles
    typiques du collage d'éléments.
    
    Args:
        image_rgb: Image en format RGB numpy array
        threshold: Seuil de détection
    
    Returns:
        Dict avec bordures suspectes
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    
    # Détection de contours multi-échelles
    edges_canny = cv2.Canny(gray, 50, 150)
    edges_sobel = cv2.Sobel(gray, cv2.CV_64F, 1, 1, ksize=3)
    edges_sobel = np.abs(edges_sobel)
    edges_sobel = (edges_sobel / edges_sobel.max() * 255).astype(np.uint8)
    
    # Analyse de la cohérence des bordures
    # Les bordures de collage ont souvent une intensité uniforme artificiellement
    kernel = np.ones((5, 5), np.uint8)
    edges_dilated = cv2.dilate(edges_canny, kernel, iterations=1)
    
    # Extraction des régions de bordures
    contours, _ = cv2.findContours(edges_canny, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    suspect_contours = []
    for i, contour in enumerate(contours):
        if cv2.contourArea(contour) > 100:  # Ignorer les petits contours
            # Analyser la régularité du contour
            perimeter = cv2.arcLength(contour, True)
            area = cv2.contourArea(contour)
            
            if perimeter > 0:
                circularity = 4 * np.pi * area / (perimeter ** 2)
                
                # Contours très réguliers peuvent indiquer un collage
                if circularity > 0.8:  # Très circulaire/régulier
                    x, y, w, h = cv2.boundingRect(contour)
                    suspect_contours.append({
                        'bounds': (y, y+h, x, x+w),
                        'circularity': circularity,
                        'reason': 'Contour anormalement régulier'
                    })
    
    # Score basé sur le nombre de contours suspects
    artifact_score = min(100, len(suspect_contours) * 15)
    
    return {
        'artifact_score': artifact_score,
        'edges_image': edges_canny,
        'suspect_contours': suspect_contours[:10],  # Limiter à 10
        'technique': 'Bordures Artificielles'
    }


def analyze_texture_coherence(image_rgb: np.ndarray, grid_size: int = 4) -> Dict:
    """
    Technique 5: Analyse de Cohérence de Texture (GLCM)
    
    Utilise les matrices de co-occurrence (GLCM) pour mesurer 
    la cohérence des textures entre régions.
    
    Args:
        image_rgb: Image en format RGB numpy array
        grid_size: Taille de la grille
    
    Returns:
        Dict avec analyse de texture
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    
    # Réduction pour GLCM (plus rapide)
    gray_small = cv2.resize(gray, (256, 256))
    gray_quantized = (gray_small // 4).astype(np.uint8)  # 64 niveaux
    
    regions = _divide_into_grid(gray_quantized, grid_size)
    
    texture_features = []
    for region, bounds in regions:
        try:
            # Calcul GLCM
            glcm = graycomatrix(region, distances=[1], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
                               levels=64, symmetric=True, normed=True)
            
            # Propriétés de texture
            contrast = graycoprops(glcm, 'contrast').mean()
            homogeneity = graycoprops(glcm, 'homogeneity').mean()
            energy = graycoprops(glcm, 'energy').mean()
            correlation = graycoprops(glcm, 'correlation').mean()
            
            texture_features.append({
                'contrast': contrast,
                'homogeneity': homogeneity,
                'energy': energy,
                'correlation': correlation,
                'bounds': bounds
            })
        except Exception:
            texture_features.append({
                'contrast': 0,
                'homogeneity': 0,
                'energy': 0,
                'correlation': 0,
                'bounds': bounds
            })
    
    # Analyse de cohérence
    contrasts = [f['contrast'] for f in texture_features]
    homogeneities = [f['homogeneity'] for f in texture_features]
    
    anomaly_scores = []
    suspect_regions = []
    
    mean_contrast = np.mean(contrasts)
    std_contrast = np.std(contrasts)
    
    for i, features in enumerate(texture_features):
        z_contrast = abs(features['contrast'] - mean_contrast) / (std_contrast + 1e-10)
        anomaly_scores.append(z_contrast)
        
        if z_contrast > 2.5:
            suspect_regions.append({
                'region_idx': i,
                'bounds': features['bounds'],
                'z_score': z_contrast,
                'reason': 'Texture incohérente'
            })
    
    # Carte de chaleur
    heatmap = np.zeros((grid_size, grid_size))
    for i, score in enumerate(anomaly_scores):
        row, col = i // grid_size, i % grid_size
        heatmap[row, col] = score
    
    coherence_score = min(100, np.mean(anomaly_scores) * 20)
    
    return {
        'coherence_score': coherence_score,
        'heatmap': heatmap,
        'texture_features': texture_features,
        'suspect_regions': suspect_regions,
        'technique': 'Cohérence Texture'
    }


def detect_jpeg_ghosts(image_rgb: np.ndarray, quality_range: Tuple[int, int] = (60, 95)) -> Dict:
    """
    Technique 6: Détection de Fantômes JPEG
    
    Cherche des fantômes de compression à différentes qualités pour 
    détecter des régions compressées différemment.
    
    Args:
        image_rgb: Image en format RGB numpy array
        quality_range: Plage de qualités à tester
    
    Returns:
        Dict avec détection de fantômes
    """
    pil_img = Image.fromarray(image_rgb)
    
    min_diffs = []
    best_qualities = []
    
    # Tester plusieurs qualités
    test_qualities = range(quality_range[0], quality_range[1], 5)
    
    for q in test_qualities:
        buffer = BytesIO()
        pil_img.save(buffer, format='JPEG', quality=q)
        buffer.seek(0)
        compressed = np.array(Image.open(buffer))
        
        diff = np.mean(cv2.absdiff(image_rgb, compressed))
        min_diffs.append(diff)
    
    # Trouver la qualité qui minimise la différence
    min_idx = np.argmin(min_diffs)
    estimated_quality = list(test_qualities)[min_idx]
    
    # Analyser si certaines régions ont une qualité différente
    grid_size = 4
    regions = _divide_into_grid(image_rgb, grid_size)
    
    region_qualities = []
    for region_data, bounds in regions:
        region_pil = Image.fromarray(region_data)
        region_min_diffs = []
        
        for q in [70, 80, 90]:
            buffer = BytesIO()
            region_pil.save(buffer, format='JPEG', quality=q)
            buffer.seek(0)
            compressed = np.array(Image.open(buffer))
            diff = np.mean(cv2.absdiff(region_data, compressed))
            region_min_diffs.append((q, diff))
        
        best_q = min(region_min_diffs, key=lambda x: x[1])[0]
        region_qualities.append(best_q)
    
    # Détecter les incohérences de qualité
    quality_variance = np.std(region_qualities)
    ghost_score = min(100, quality_variance * 5)
    
    suspect_regions = []
    median_quality = np.median(region_qualities)
    for i, q in enumerate(region_qualities):
        if abs(q - median_quality) > 10:
            row, col = i // grid_size, i % grid_size
            suspect_regions.append({
                'region_idx': i,
                'estimated_quality': q,
                'median_quality': median_quality,
                'reason': f'Qualité JPEG différente ({q} vs {median_quality})'
            })
    
    return {
        'ghost_score': ghost_score,
        'estimated_quality': estimated_quality,
        'region_qualities': region_qualities,
        'suspect_regions': suspect_regions,
        'technique': 'Fantômes JPEG'
    }


def detect_copy_move(image_rgb: np.ndarray, min_matches: int = 10) -> Dict:
    """
    Technique 7: Détection Copy-Move
    
    Utilise ORB pour détecter les zones dupliquées (clonage).
    
    Args:
        image_rgb: Image en format RGB numpy array
        min_matches: Nombre minimum de correspondances pour une détection
    
    Returns:
        Dict avec détection de duplication
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    
    # Détecteur ORB
    orb = cv2.ORB_create(nfeatures=1000)
    keypoints, descriptors = orb.detectAndCompute(gray, None)
    
    if descriptors is None or len(keypoints) < min_matches:
        return {
            'copy_move_score': 0,
            'duplicated_regions': [],
            'keypoints_count': len(keypoints) if keypoints else 0,
            'technique': 'Copy-Move'
        }
    
    # Matcher les descripteurs avec eux-mêmes
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = bf.knnMatch(descriptors, descriptors, k=2)
    
    # Filtrer les auto-matches et les matches trop proches
    good_matches = []
    for m, n in matches:
        if m.queryIdx != m.trainIdx:  # Pas d'auto-match
            pt1 = keypoints[m.queryIdx].pt
            pt2 = keypoints[m.trainIdx].pt
            distance = np.sqrt((pt1[0] - pt2[0])**2 + (pt1[1] - pt2[1])**2)
            
            # Match éloigné (pas le même point)
            if distance > 50 and m.distance < 40:
                good_matches.append({
                    'pt1': pt1,
                    'pt2': pt2,
                    'distance': distance,
                    'descriptor_distance': m.distance
                })
    
    # Score basé sur le nombre de matches suspects
    copy_move_score = min(100, len(good_matches) * 5)
    
    # Grouper les matches en régions
    duplicated_regions = []
    if len(good_matches) >= min_matches:
        # Simplification: prendre les paires les plus significatives
        for match in good_matches[:5]:
            duplicated_regions.append({
                'region1': (int(match['pt1'][0]), int(match['pt1'][1])),
                'region2': (int(match['pt2'][0]), int(match['pt2'][1])),
                'confidence': 1 - (match['descriptor_distance'] / 256)
            })
    
    return {
        'copy_move_score': copy_move_score,
        'duplicated_regions': duplicated_regions,
        'good_matches_count': len(good_matches),
        'keypoints_count': len(keypoints),
        'technique': 'Copy-Move'
    }


def analyze_splicing(image: Image.Image) -> Dict:
    """
    Pipeline complet de détection de splicing/manipulation.
    
    Combine toutes les techniques et retourne un verdict unifié.
    
    Args:
        image: Image PIL
    
    Returns:
        Dict avec résultats complets et verdict
    """
    from .advanced_forensics import analyze_dct_spectral, analyze_cooccurrence, analyze_coding_cost_gap, compute_technique_agreement
    
    # Conversion
    img_rgb = np.array(image.convert('RGB'))
    
    # Exécution de toutes les techniques
    results = {}
    
    # Technique 1: Illumination
    results['illumination'] = analyze_regional_illumination(img_rgb)
    
    # Technique 2: ELA Zonal
    results['ela_zonal'] = detect_ela_inconsistency(img_rgb)
    
    # Technique 3: Cohérence Bruit
    results['noise'] = analyze_noise_coherence(img_rgb)
    
    # Technique 4: Bordures Artificielles
    results['edges'] = detect_edge_artifacts(img_rgb)
    
    # Technique 5: Cohérence Texture
    results['texture'] = analyze_texture_coherence(img_rgb)
    
    # Technique 6: Fantômes JPEG
    results['jpeg_ghosts'] = detect_jpeg_ghosts(img_rgb)
    
    # Technique 7: Copy-Move
    results['copy_move'] = detect_copy_move(img_rgb)
    
    # Technique 8: Analyse Spectrale DCT (NOUVEAU - inspiré littérature)
    results['dct_spectral'] = analyze_dct_spectral(img_rgb)
    
    # Technique 9: Matrice de Co-occurrence (NOUVEAU - Goebel et al.)
    results['cooccurrence'] = analyze_cooccurrence(img_rgb)
    
    # Technique 10: Écart Coût de Codage (NOUVEAU - inspiré ZED)
    results['coding_gap'] = analyze_coding_cost_gap(img_rgb)
    
    # Calcul du score global de manipulation (10 techniques, poids redistribués)
    scores = [
        results['illumination']['coherence_score'] * 0.14,
        results['ela_zonal']['inconsistency_score'] * 0.14,
        results['noise']['coherence_score'] * 0.10,
        results['edges']['artifact_score'] * 0.07,
        results['texture']['coherence_score'] * 0.10,
        results['jpeg_ghosts']['ghost_score'] * 0.07,
        results['copy_move']['copy_move_score'] * 0.08,
        results['dct_spectral']['dct_score'] * 0.12,
        results['cooccurrence']['cooccurrence_score'] * 0.08,
        results['coding_gap']['coding_gap_score'] * 0.10,
    ]
    
    global_score = sum(scores)
    
    # Accord inter-techniques (bonus de confiance)
    all_technique_scores = [
        results['illumination']['coherence_score'],
        results['ela_zonal']['inconsistency_score'],
        results['noise']['coherence_score'],
        results['edges']['artifact_score'],
        results['texture']['coherence_score'],
        results['jpeg_ghosts']['ghost_score'],
        results['copy_move']['copy_move_score'],
        results['dct_spectral']['dct_score'],
        results['cooccurrence']['cooccurrence_score'],
        results['coding_gap']['coding_gap_score'],
    ]
    agreement = compute_technique_agreement(all_technique_scores, threshold=40.0)
    
    # Appliquer le bonus d'accord
    global_score = min(100, global_score + agreement['confidence_bonus'])
    
    # Collecte des régions suspectes
    all_suspect_regions = []
    for technique_name, technique_results in results.items():
        if 'suspect_regions' in technique_results:
            for region in technique_results['suspect_regions']:
                region['technique'] = technique_results.get('technique', technique_name)
                all_suspect_regions.append(region)
    
    # Verdict
    if global_score >= 60:
        verdict = "🚨 MANIPULATION DÉTECTÉE"
        color = "error"
    elif global_score >= 40:
        verdict = "⚠️ MANIPULATION PROBABLE"
        color = "warning"
    elif global_score >= 25:
        verdict = "❓ MANIPULATION POSSIBLE"
        color = "warning"
    else:
        verdict = "✅ IMAGE COHÉRENTE"
        color = "success"
    
    # Création de la carte de chaleur combinée
    combined_heatmap = np.zeros((4, 4))
    heatmap_count = 0
    
    for key in ['illumination', 'ela_zonal', 'noise', 'texture']:
        if 'heatmap' in results[key]:
            combined_heatmap += results[key]['heatmap']
            heatmap_count += 1
    
    if heatmap_count > 0:
        combined_heatmap /= heatmap_count
    
    return {
        'verdict': verdict,
        'color': color,
        'global_score': global_score,
        'technique_results': results,
        'suspect_regions': all_suspect_regions,
        'combined_heatmap': combined_heatmap,
        'technique_agreement': agreement,
        'image_rgb': img_rgb
    }
