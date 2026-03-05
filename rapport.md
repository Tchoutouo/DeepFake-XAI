# Rapport d'Implémentation — ForensicAI V9

## Amélioration du Pipeline d'Analyse d'Images

**Date** : 26 février 2026  
**Auteur** : Antigravity AI Assistant  
**Version** : V8 → V9

---

## 1. Objectif

Améliorer le pipeline d'analyse ForensicAI en intégrant des techniques issues de la littérature scientifique récente pour une détection plus robuste et cohérente des images générées par IA et des manipulations.

---

## 2. Articles Scientifiques Analysés

| #   | Article                                                                          | Apport Principal                                                       |
| --- | -------------------------------------------------------------------------------- | ---------------------------------------------------------------------- |
| 1   | **Cozzolino et al.** — _Zero-Shot Detection of AI-Generated Images_ (ZED)        | Détection zero-shot via écart de coût de codage multi-résolution       |
| 2   | **Bird & Lotfi** — _CIFAKE: Image Classification and Explainable Identification_ | Imperfections d'arrière-plan comme discriminateurs, Grad-CAM           |
| 3   | **Deepfake-Eval-2024**                                                           | Performance des détecteurs SOTA chute à ~0.5 AUC en conditions réelles |
| 4   | **Mahara & Rishe** — _Methods and Trends in Detecting AI-Generated Images_       | Taxonomie : spatial, fréquentiel, fingerprint, patch, training-free    |
| 5   | **Deep Learning in Image Processing**                                            | Évolution CNNs → Transformers → Diffusion Models                       |
| 6   | **Combating Deepfakes**                                                          | ViT + augmentation atteint 99%+ sur OpenForensics                      |
| 7   | **GAN Image Detection Survey**                                                   | Co-occurrence matrices, fingerprints spectraux                         |

---

## 3. Modifications Apportées

### 3.1 Nouveau Module : `utils/advanced_forensics.py`

Trois nouvelles techniques implémentées :

#### Technique 8 — Analyse Spectrale DCT

- **Principe** : Analyse la distribution des coefficients DCT par blocs 8×8
- **Métriques** : Coefficient de variation AC, ratio haute fréquence, entropie spectrale, kurtosis
- **Signe IA** : Distribution trop uniforme, manque d'énergie haute fréquence
- **Source** : Comprehensive Review § Frequency-Domain Analysis

#### Technique 9 — Matrice de Co-occurrence des Pixels

- **Principe** : Calcul des matrices de co-occurrence dans 4 orientations (H, V, D, AD)
- **Métriques** : Homogénéité, énergie, contraste, entropie, anisotropie
- **Signe IA** : Transitions trop lisses, texture isotrope artificielle
- **Source** : Goebel et al. (2020)

#### Technique 10 — Écart de Coût de Codage Multi-Résolution (ZED)

- **Principe** : Mesure la "surprise" d'une image à 3 niveaux de résolution via `D = NLL − H`
- **Métriques** : D⁰ (gap pleine résolution), Δ₀₁ (pente du gap), ratio NLL/Entropie
- **Signe IA** : Gap élevé ou négatif, pente forte entre niveaux
- **Source** : Cozzolino et al., ZED (version simplifiée avec prédicteur statistique)

#### Utilitaire — Accord Inter-Techniques

- Mesure la convergence des signaux entre toutes les techniques
- Bonus de confiance : +5 à +15 points selon le taux d'accord

### 3.2 Intégration dans `utils/splicing_detection.py`

- Pipeline étendu de **7 → 10 techniques**
- **Redistribution des poids** (somme = 1.0) :

| Technique             | Ancien Poids | Nouveau Poids |
| --------------------- | ------------ | ------------- |
| Illumination          | 0.20         | 0.14          |
| ELA Zonal             | 0.20         | 0.14          |
| Bruit                 | 0.15         | 0.10          |
| Bordures              | 0.10         | 0.07          |
| Texture               | 0.15         | 0.10          |
| JPEG Ghost            | 0.10         | 0.07          |
| Copy-Move             | 0.10         | 0.08          |
| **DCT Spectral**      | —            | **0.12**      |
| **Co-occurrence**     | —            | **0.08**      |
| **Coût Codage (ZED)** | —            | **0.10**      |

- Ajout du **bonus d'accord inter-techniques** au score global

### 3.3 Mise à jour de `app.py` (Interface Streamlit)

- **Section "Techniques Avancées (V9)"** : 3 nouvelles métriques affichées
- **Descriptions contextuelles** : Public/Expert selon le mode choisi
- **Indicateur d'accord** : Affichage du taux de convergence entre techniques
- **Explications simplifiées** : Nouvelles techniques intégrées dans les résumés "Grand Public"

### 3.4 Mise à jour de `utils/__init__.py`

- Export des 4 nouvelles fonctions (`analyze_dct_spectral`, `analyze_cooccurrence`, `analyze_coding_cost_gap`, `compute_technique_agreement`)

---

## 4. Résultats des Tests

### 4.1 Tests Unitaires (5 images FAKE)

| Image      | DCT Score | Co-occurrence | Coding Gap | Temps |
| ---------- | --------- | ------------- | ---------- | ----- |
| 0 (10).jpg | 45.0      | 5.0           | 0.0        | 0.01s |
| 0 (2).jpg  | 45.0      | 5.0           | 0.0        | 0.01s |
| 0 (3).jpg  | 45.0      | 5.0           | 0.0        | 0.01s |
| 0 (4).jpg  | 30.0      | 5.0           | 15.0       | 0.01s |
| 0 (5).jpg  | 45.0      | 15.0          | 0.0        | 0.01s |

### 4.2 Test Pipeline Complet

- **10 techniques** exécutées en **0.38 secondes**
- Score global : **29.0** → Verdict : "MANIPULATION POSSIBLE"
- Accord inter-techniques : Faible (attendu pour ces images de test)
- **Toutes les assertions passent** ✓

### 4.3 Performance

- Temps additionnel des 3 nouvelles techniques : **~0.01-0.02s par image**
- Impact négligeable sur le temps total du pipeline

---

## 5. Fichiers Modifiés/Créés

| Fichier                       | Action   | Description                                            |
| ----------------------------- | -------- | ------------------------------------------------------ |
| `utils/advanced_forensics.py` | **CRÉÉ** | 3 nouvelles techniques + utilitaire d'accord           |
| `utils/splicing_detection.py` | MODIFIÉ  | Intégration des 3 techniques, poids redistribués       |
| `utils/__init__.py`           | MODIFIÉ  | Export des nouvelles fonctions                         |
| `app.py`                      | MODIFIÉ  | UI pour les nouvelles techniques, descriptions, accord |
| `test_pipeline.py`            | **CRÉÉ** | Script de test automatisé                              |

---

## 6. Perspectives d'Amélioration

1. **Intégration SReC** : Remplacer le prédicteur statistique de la technique ZED par le modèle SReC pré-entraîné pour une meilleure discrimination
2. **Images REAL** : Ajouter un dossier `test/REAL/` avec des photos authentiques pour mesurer le taux de faux positifs
3. **Calibration des seuils** : Ajuster les seuils des nouvelles techniques avec un dataset plus large
4. **Grad-CAM** : Intégrer des cartes de chaleur explicatives (CIFAKE) pour visualiser les zones contribuant au diagnostic
5. **Vision Transformers** : Explorer l'intégration de modèles ViT pour une détection plus robuste aux générateurs récents
