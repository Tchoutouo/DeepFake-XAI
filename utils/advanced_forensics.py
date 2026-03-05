"""
ForensicAI V9 - Techniques Forensiques Avancées
=================================================

Ce module implémente 3 nouvelles techniques inspirées de la littérature 
scientifique récente pour améliorer la détection d'images IA/manipulées.

Techniques:
    1. Analyse Spectrale DCT (Discrete Cosine Transform)
    2. Matrice de Co-occurrence des Pixels
    3. Écart de Coût de Codage Multi-Résolution (inspiré de ZED)

Références:
    - Cozzolino et al., "Zero-Shot Detection of AI-Generated Images" (ZED)
    - Goebel et al., "Detection and Attribution of GAN Images" (Co-occurrence)
    - Mahara & Rishe, "Methods and Trends in Detecting AI-Generated Images"
    - Bird & Lotfi, "CIFAKE: Image Classification and Explainable Identification"
"""

import numpy as np
import cv2
from scipy.stats import entropy as scipy_entropy
from scipy.fft import dctn
from typing import Dict, List, Tuple
import warnings

warnings.filterwarnings('ignore')


# =============================================================================
# Technique 8 : Analyse Spectrale DCT (Discrete Cosine Transform)
# =============================================================================

def analyze_dct_spectral(image_rgb: np.ndarray, block_size: int = 8) -> Dict:
    """
    Analyse la distribution des coefficients DCT par blocs 8x8.
    
    Les images naturelles ont une distribution caractéristique des coefficients
    AC (alternating current) dans le domaine DCT, tandis que les images IA 
    présentent souvent des distributions plus uniformes ou anormales.
    
    Inspiré de: Frequency-Domain Analysis (Comprehensive Review, Section 2.3)
    
    Args:
        image_rgb: Image en format numpy RGB
        block_size: Taille des blocs DCT (défaut: 8x8)
    
    Returns:
        Dict avec score, détails et description
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)
    h, w = gray.shape
    
    # Ajuster aux dimensions multiples du block_size
    h_blocks = h // block_size
    w_blocks = w // block_size
    gray = gray[:h_blocks * block_size, :w_blocks * block_size]
    
    # Collecter les statistiques DCT par bloc
    ac_energies = []
    dc_values = []
    high_freq_ratios = []
    
    for i in range(h_blocks):
        for j in range(w_blocks):
            block = gray[i*block_size:(i+1)*block_size, 
                        j*block_size:(j+1)*block_size]
            
            # Calcul DCT 2D du bloc
            dct_block = dctn(block, type=2, norm='ortho')
            
            # Coefficient DC (énergie moyenne)
            dc_values.append(dct_block[0, 0])
            
            # Coefficients AC (tous sauf DC)
            ac_coeffs = dct_block.copy()
            ac_coeffs[0, 0] = 0
            ac_energy = np.sum(ac_coeffs ** 2)
            ac_energies.append(ac_energy)
            
            # Ratio haute fréquence vs basse fréquence
            total_energy = np.sum(dct_block ** 2)
            if total_energy > 0:
                # Haute fréquence: coins du bloc DCT
                hf_mask = np.zeros((block_size, block_size), dtype=bool)
                for bi in range(block_size):
                    for bj in range(block_size):
                        if bi + bj >= block_size:
                            hf_mask[bi, bj] = True
                hf_energy = np.sum(dct_block[hf_mask] ** 2)
                high_freq_ratios.append(hf_energy / total_energy)
    
    ac_energies = np.array(ac_energies)
    high_freq_ratios = np.array(high_freq_ratios)
    
    # --- Métriques discriminantes ---
    
    # 1. Uniformité de l'énergie AC entre les blocs
    # Images IA: distribution plus uniforme (faible CV)
    ac_cv = np.std(ac_energies) / (np.mean(ac_energies) + 1e-10)
    
    # 2. Ratio moyen haute fréquence
    # Images naturelles: plus d'énergie haute fréquence (bruit capteur)
    mean_hf_ratio = np.mean(high_freq_ratios)
    
    # 3. Entropie de la distribution des énergies AC (histogramme)
    ac_hist, _ = np.histogram(ac_energies, bins=50, density=True)
    ac_hist = ac_hist + 1e-10
    ac_entropy = scipy_entropy(ac_hist)
    
    # 4. Kurtosis des coefficients AC (forme de la distribution)
    all_ac_flat = ac_energies.flatten()
    if len(all_ac_flat) > 0 and np.std(all_ac_flat) > 0:
        ac_kurtosis = float(np.mean(((all_ac_flat - np.mean(all_ac_flat)) / np.std(all_ac_flat)) ** 4) - 3)
    else:
        ac_kurtosis = 0.0
    
    # --- Scoring ---
    score = 0.0
    indicators = []
    
    # CV faible = distribution trop uniforme = suspect
    if ac_cv < 0.5:
        score += 35
        indicators.append(f"Distribution DCT très uniforme (CV={ac_cv:.2f})")
    elif ac_cv < 1.0:
        score += 15
        indicators.append(f"Distribution DCT modérément uniforme (CV={ac_cv:.2f})")
    else:
        indicators.append(f"Distribution DCT naturelle (CV={ac_cv:.2f})")
    
    # Peu de haute fréquence = suspect (images IA ont des HF lisses)
    if mean_hf_ratio < 0.02:
        score += 25
        indicators.append(f"Très peu d'énergie haute fréquence ({mean_hf_ratio:.4f})")
    elif mean_hf_ratio < 0.05:
        score += 10
        indicators.append(f"Énergie haute fréquence faible ({mean_hf_ratio:.4f})")
    else:
        indicators.append(f"Énergie haute fréquence normale ({mean_hf_ratio:.4f})")
    
    # Kurtosis anormal
    if abs(ac_kurtosis) > 20:
        score += 15
        indicators.append(f"Distribution des coefficients anormale (kurtosis={ac_kurtosis:.1f})")
    elif abs(ac_kurtosis) > 10:
        score += 5
        indicators.append(f"Distribution des coefficients légèrement atypique (kurtosis={ac_kurtosis:.1f})")
    
    # Entropie DCT faible = trop régulier
    if ac_entropy < 2.0:
        score += 15
        indicators.append(f"Entropie spectrale faible ({ac_entropy:.2f})")
    elif ac_entropy < 3.0:
        score += 5
        indicators.append(f"Entropie spectrale modérée ({ac_entropy:.2f})")
    
    score = min(100, score)
    
    return {
        'technique': 'Analyse Spectrale DCT',
        'dct_score': score,
        'ac_cv': float(ac_cv),
        'mean_hf_ratio': float(mean_hf_ratio),
        'ac_entropy': float(ac_entropy),
        'ac_kurtosis': float(ac_kurtosis),
        'indicators': indicators,
        'description_public': _dct_description_public(score),
        'description_expert': _dct_description_expert(score, ac_cv, mean_hf_ratio, ac_entropy, ac_kurtosis)
    }


def _dct_description_public(score: float) -> str:
    if score >= 50:
        return ("🚨 L'analyse des fréquences de l'image révèle des motifs inhabituels, "
                "typiques d'une image générée par IA. Les détails fins manquent de naturel.")
    elif score >= 25:
        return ("⚠️ Certaines caractéristiques fréquentielles sont atypiques. "
                "L'image pourrait avoir été retouchée ou partiellement générée.")
    else:
        return ("✅ Les fréquences de l'image sont cohérentes avec une photographie naturelle. "
                "Les détails fins et le bruit sont typiques d'un capteur réel.")


def _dct_description_expert(score, ac_cv, mean_hf_ratio, ac_entropy, ac_kurtosis):
    return (f"DCT 8×8 Block Analysis: AC coefficient CV={ac_cv:.3f}, "
            f"HF energy ratio={mean_hf_ratio:.4f}, AC entropy={ac_entropy:.2f}, "
            f"Kurtosis={ac_kurtosis:.1f}. Score={score:.0f}/100.")


# =============================================================================
# Technique 9 : Matrice de Co-occurrence des Pixels
# =============================================================================

def analyze_cooccurrence(image_rgb: np.ndarray) -> Dict:
    """
    Analyse des matrices de co-occurrence des pixels dans 4 orientations.
    
    Les images générées par IA présentent souvent des patterns de transition 
    de pixels différents des images naturelles (plus uniformes, moins de 
    variabilité dans les transitions).
    
    Inspiré de: Goebel et al. (2020), "Detection and Attribution of GAN Images"
    
    Args:
        image_rgb: Image en format numpy RGB
    
    Returns:
        Dict avec score, détails et description
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    
    # Réduire la résolution pour le calcul (performance)
    max_dim = 512
    h, w = gray.shape
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)))
    
    # Quantifier les niveaux de gris (256 -> 64 pour des matrices gérables)
    gray_quantized = (gray // 4).astype(np.uint8)
    num_levels = 64
    
    h, w = gray_quantized.shape
    
    # Calculer les co-occurrences dans 4 directions
    directions = {
        'horizontal': (0, 1),
        'vertical': (1, 0),
        'diagonal': (1, 1),
        'anti_diagonal': (1, -1)
    }
    
    cooc_features = {}
    entropies = []
    energies = []
    contrasts = []
    homogeneities = []
    
    for name, (dy, dx) in directions.items():
        # Construire la matrice de co-occurrence
        cooc = np.zeros((num_levels, num_levels), dtype=np.float64)
        
        for i in range(max(0, -dy), min(h, h - dy)):
            for j in range(max(0, -dx), min(w, w - dx)):
                val1 = gray_quantized[i, j]
                val2 = gray_quantized[i + dy, j + dx]
                cooc[val1, val2] += 1
        
        # Normaliser
        total = cooc.sum()
        if total > 0:
            cooc /= total
        
        # Métriques de texture de Haralick
        cooc_flat = cooc.flatten()
        cooc_flat = cooc_flat[cooc_flat > 0]
        
        # Entropie: mesure de la randomité des transitions
        ent = -np.sum(cooc_flat * np.log2(cooc_flat + 1e-10))
        entropies.append(ent)
        
        # Énergie (Angular Second Moment): mesure d'uniformité
        energy = np.sum(cooc ** 2)
        energies.append(energy)
        
        # Contraste: mesure des différences locales
        ii, jj = np.meshgrid(range(num_levels), range(num_levels), indexing='ij')
        contrast = np.sum(cooc * (ii - jj) ** 2)
        contrasts.append(contrast)
        
        # Homogénéité: mesure de proximité des valeurs
        homogeneity = np.sum(cooc / (1 + np.abs(ii - jj)))
        homogeneities.append(homogeneity)
        
        cooc_features[name] = {
            'entropy': float(ent),
            'energy': float(energy),
            'contrast': float(contrast),
            'homogeneity': float(homogeneity)
        }
    
    # --- Métriques globales ---
    mean_entropy = np.mean(entropies)
    mean_energy = np.mean(energies)
    mean_contrast = np.mean(contrasts)
    mean_homogeneity = np.mean(homogeneities)
    
    # Variation entre directions (images naturelles = plus variable)
    entropy_std = np.std(entropies)
    energy_std = np.std(energies)
    
    # --- Scoring ---
    score = 0.0
    indicators = []
    
    # Homogénéité trop élevée = transitions trop lisses = suspect IA
    if mean_homogeneity > 0.6:
        score += 30
        indicators.append(f"Transitions pixel très lisses (homogénéité={mean_homogeneity:.3f})")
    elif mean_homogeneity > 0.45:
        score += 15
        indicators.append(f"Transitions pixel modérément lisses (homogénéité={mean_homogeneity:.3f})")
    else:
        indicators.append(f"Transitions pixel naturelles (homogénéité={mean_homogeneity:.3f})")
    
    # Énergie élevée = distribution concentrée = suspect
    if mean_energy > 0.01:
        score += 20
        indicators.append(f"Énergie de co-occurrence élevée ({mean_energy:.4f})")
    elif mean_energy > 0.005:
        score += 10
        indicators.append(f"Énergie de co-occurrence modérée ({mean_energy:.4f})")
    
    # Faible variation entre directions = texture isotrope artificielle
    if entropy_std < 0.1:
        score += 20
        indicators.append(f"Texture très isotrope (σ entropie={entropy_std:.3f})")
    elif entropy_std < 0.3:
        score += 5
        indicators.append(f"Texture légèrement isotrope (σ entropie={entropy_std:.3f})")
    else:
        indicators.append(f"Anisotropie naturelle (σ entropie={entropy_std:.3f})")
    
    # Contraste très faible = pas assez de variations locales
    if mean_contrast < 10:
        score += 20
        indicators.append(f"Très peu de contrastes locaux ({mean_contrast:.1f})")
    elif mean_contrast < 30:
        score += 5
        indicators.append(f"Contrastes locaux faibles ({mean_contrast:.1f})")
    
    score = min(100, score)
    
    return {
        'technique': 'Matrice de Co-occurrence',
        'cooccurrence_score': score,
        'mean_entropy': float(mean_entropy),
        'mean_energy': float(mean_energy),
        'mean_contrast': float(mean_contrast),
        'mean_homogeneity': float(mean_homogeneity),
        'entropy_std': float(entropy_std),
        'direction_features': cooc_features,
        'indicators': indicators,
        'description_public': _cooc_description_public(score),
        'description_expert': _cooc_description_expert(
            score, mean_entropy, mean_energy, mean_contrast, mean_homogeneity, entropy_std
        )
    }


def _cooc_description_public(score: float) -> str:
    if score >= 50:
        return ("🚨 Les transitions entre pixels adjacents sont anormalement lisses et uniformes, "
                "ce qui est un signe fort de génération par IA ou de manipulation lourde.")
    elif score >= 25:
        return ("⚠️ Certaines zones montrent des transitions de pixels inhabituelles. "
                "L'image pourrait avoir subi des retouches ou contenir des éléments générés.")
    else:
        return ("✅ Les transitions entre pixels sont naturelles et variées, "
                "cohérentes avec une image capturée par un appareil photo réel.")


def _cooc_description_expert(score, mean_entropy, mean_energy, mean_contrast, mean_homogeneity, entropy_std):
    return (f"Co-occurrence Matrix (4 directions, 64 levels): "
            f"Entropy={mean_entropy:.2f}, Energy={mean_energy:.5f}, "
            f"Contrast={mean_contrast:.1f}, Homogeneity={mean_homogeneity:.3f}, "
            f"Direction σ(entropy)={entropy_std:.3f}. Score={score:.0f}/100.")


# =============================================================================
# Technique 10 : Écart de Coût de Codage Multi-Résolution (inspiré ZED)
# =============================================================================

def analyze_coding_cost_gap(image_rgb: np.ndarray) -> Dict:
    """
    Mesure l'écart entre le coût de codage réel et attendu à plusieurs résolutions.
    
    Inspiré de ZED (Cozzolino et al.): les images réelles sont "prévisibles" par un
    modèle entraîné sur des images réelles, tandis que les images synthétiques sont 
    "surprenantes" (NLL élevé par rapport à l'entropie attendue).
    
    Version simplifiée: utilise un prédicteur contextuel statistique au lieu du 
    réseau neuronal SReC, mais conserve le principe du coding cost gap.
    
    Args:
        image_rgb: Image en format numpy RGB
    
    Returns:
        Dict avec score, détails et description
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)
    
    # Limiter la résolution pour la performance
    max_dim = 512
    h, w = gray.shape
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)))
    
    # Construire la pyramide multi-résolution (3 niveaux)
    levels = [gray]
    for _ in range(2):
        h, w = levels[-1].shape
        # Average pooling 2x2
        h2, w2 = h // 2, w // 2
        downsampled = levels[-1][:h2*2, :w2*2].reshape(h2, 2, w2, 2).mean(axis=(1, 3))
        levels.append(downsampled)
    
    # Calculer NLL et Entropie à chaque niveau de résolution
    gaps = []
    nlls = []
    entropies_list = []
    
    for level_idx in range(len(levels) - 1):
        current = levels[level_idx]
        lower = levels[level_idx + 1]
        
        h_cur, w_cur = current.shape
        h_low, w_low = lower.shape
        
        # Prédire les pixels du niveau courant à partir du niveau inférieur
        # Upscale le niveau inférieur
        predicted = cv2.resize(lower, (w_cur, h_cur), interpolation=cv2.INTER_LINEAR)
        
        # Calculer l'erreur de prédiction
        error = current - predicted
        
        # Modèle de distribution: supposer une distribution laplacienne des erreurs
        # Le paramètre d'échelle est estimé localement (fenêtre 5x5)
        kernel_size = 5
        local_abs_error = cv2.blur(np.abs(error), (kernel_size, kernel_size))
        scale_param = local_abs_error + 1e-6  # paramètre b de Laplace
        
        # NLL par pixel: -log(P(x)) pour distribution Laplace
        # P(x) = 1/(2b) * exp(-|x|/b)
        # -log(P(x)) = log(2b) + |x|/b
        nll_map = np.log(2 * scale_param) + np.abs(error) / scale_param
        
        # Entropie attendue de la distribution Laplace: 1 + log(2b)
        entropy_map = 1 + np.log(2 * scale_param)
        
        # Moyennes spatiales
        mean_nll = np.mean(nll_map)
        mean_entropy = np.mean(entropy_map)
        
        # Coding cost gap: D = NLL - H
        gap = mean_nll - mean_entropy
        
        gaps.append(float(gap))
        nlls.append(float(mean_nll))
        entropies_list.append(float(mean_entropy))
    
    # --- Features discriminantes (inspiré ZED Sec. 3.4) ---
    
    # D(0): gap au niveau pleine résolution (le plus discriminant)
    d0 = gaps[0] if len(gaps) > 0 else 0
    
    # D(1): gap au niveau intermédiaire
    d1 = gaps[1] if len(gaps) > 1 else 0
    
    # Δ01 = D(0) - D(1): pente du gap (crucial pour ZED)
    delta_01 = d0 - d1
    
    # Valeurs absolues (certaines images IA ont un gap négatif - cf. GLIDE dans ZED)
    abs_d0 = abs(d0)
    abs_delta_01 = abs(delta_01)
    
    # --- Scoring ---
    score = 0.0
    indicators = []
    
    # Coding cost gap élevé au niveau 0 = surprise forte = probable IA
    if abs_d0 > 0.15:
        score += 35
        indicators.append(f"Écart de codage très élevé au niveau 0 (|D⁰|={abs_d0:.4f})")
    elif abs_d0 > 0.08:
        score += 20
        indicators.append(f"Écart de codage modéré au niveau 0 (|D⁰|={abs_d0:.4f})")
    elif abs_d0 > 0.04:
        score += 10
        indicators.append(f"Écart de codage léger au niveau 0 (|D⁰|={abs_d0:.4f})")
    else:
        indicators.append(f"Écart de codage faible au niveau 0 (|D⁰|={abs_d0:.4f})")
    
    # Pente du gap élevée = le gap croît avec la résolution = signe IA
    if abs_delta_01 > 0.10:
        score += 30
        indicators.append(f"Pente de l'écart très forte (|Δ₀₁|={abs_delta_01:.4f})")
    elif abs_delta_01 > 0.05:
        score += 15
        indicators.append(f"Pente de l'écart modérée (|Δ₀₁|={abs_delta_01:.4f})")
    elif abs_delta_01 > 0.02:
        score += 5
        indicators.append(f"Pente de l'écart légère (|Δ₀₁|={abs_delta_01:.4f})")
    else:
        indicators.append(f"Pente de l'écart faible (|Δ₀₁|={abs_delta_01:.4f})")
    
    # Si le gap est négatif (image "trop prévisible") c'est aussi suspect
    if d0 < -0.05:
        score += 15
        indicators.append(f"Image anormalement prévisible (D⁰={d0:.4f} < 0)")
    
    # Ratio NLL/Entropy au niveau 0
    if len(nlls) > 0 and entropies_list[0] > 0:
        nll_entropy_ratio = nlls[0] / entropies_list[0]
        if nll_entropy_ratio > 1.15:
            score += 10
            indicators.append(f"Ratio NLL/Entropie élevé ({nll_entropy_ratio:.3f})")
        elif nll_entropy_ratio < 0.85:
            score += 10
            indicators.append(f"Ratio NLL/Entropie anormalement bas ({nll_entropy_ratio:.3f})")
    
    score = min(100, score)
    
    return {
        'technique': 'Écart Coût de Codage (ZED)',
        'coding_gap_score': score,
        'd0': float(d0),
        'd1': float(d1),
        'delta_01': float(delta_01),
        'abs_d0': float(abs_d0),
        'abs_delta_01': float(abs_delta_01),
        'nlls': nlls,
        'entropies': entropies_list,
        'gaps': gaps,
        'indicators': indicators,
        'description_public': _zed_description_public(score),
        'description_expert': _zed_description_expert(score, d0, d1, delta_01, nlls, entropies_list)
    }


def _zed_description_public(score: float) -> str:
    if score >= 50:
        return ("🚨 L'image présente des caractéristiques statistiques très inhabituelles "
                "lorsqu'on la compare à un modèle d'images réelles. Les détails à différentes "
                "échelles ne correspondent pas à ce qu'on attend d'une photo authentique.")
    elif score >= 25:
        return ("⚠️ Certaines propriétés statistiques de l'image diffèrent légèrement "
                "de celles d'une image naturelle. Cela peut indiquer un post-traitement "
                "ou une génération partielle.")
    else:
        return ("✅ L'image est statistiquement cohérente avec une photographie naturelle. "
                "Ses propriétés à différentes résolutions correspondent au modèle attendu.")


def _zed_description_expert(score, d0, d1, delta_01, nlls, entropies):
    return (f"Multi-Resolution Coding Cost Gap (ZED-inspired): "
            f"D⁰={d0:.4f}, D¹={d1:.4f}, Δ₀₁={delta_01:.4f}. "
            f"NLLs={[f'{n:.3f}' for n in nlls]}, "
            f"Entropies={[f'{e:.3f}' for e in entropies]}. "
            f"Score={score:.0f}/100.")


# =============================================================================
# Fonction utilitaire : Accord inter-techniques
# =============================================================================

def compute_technique_agreement(scores: List[float], threshold: float = 40.0) -> Dict:
    """
    Calcule le niveau d'accord entre les techniques.
    
    Quand plusieurs techniques indépendantes signalent une anomalie,
    la confiance globale augmente (principe de convergence multi-signal,
    validé par Deepfake-Eval-2024).
    
    Args:
        scores: Liste des scores individuels des techniques (0-100)
        threshold: Seuil au-dessus duquel une technique est considérée "positive"
    
    Returns:
        Dict avec le nombre d'accords, le taux, et un bonus de confiance
    """
    positive_count = sum(1 for s in scores if s >= threshold)
    total = len(scores)
    agreement_rate = positive_count / total if total > 0 else 0
    
    # Bonus de confiance basé sur l'accord
    if agreement_rate >= 0.7:
        confidence_bonus = 15
        level = "Très fort"
    elif agreement_rate >= 0.5:
        confidence_bonus = 10
        level = "Fort"
    elif agreement_rate >= 0.3:
        confidence_bonus = 5
        level = "Modéré"
    else:
        confidence_bonus = 0
        level = "Faible"
    
    return {
        'positive_count': positive_count,
        'total': total,
        'agreement_rate': float(agreement_rate),
        'confidence_bonus': confidence_bonus,
        'level': level
    }
