# 📋 Rapport Complet du Projet — ForensicAI V9

## Détecteur d'Images Générées par IA & Manipulations Numériques

**Date** : 3 mars 2026  
**Version** : V9 (évolution V7 → V8 → V9)  
**Technologie principale** : Python / Streamlit  
**Dépôt** : `c:\xampp\htdocs\rf-app`

---

## Table des Matières

1. [Présentation Générale](#1-présentation-générale)
2. [Contexte & Problématique](#2-contexte--problématique)
3. [Objectifs du Projet](#3-objectifs-du-projet)
4. [Périmètre et Livrables](#4-périmètre-et-livrables)
5. [Analyse des Besoins](#5-analyse-des-besoins)
6. [Revue de Littérature](#6-revue-de-littérature)
7. [Architecture Technique](#7-architecture-technique)
8. [Diagrammes UML](#8-diagrammes-uml)
9. [Description des Modules](#9-description-des-modules)
10. [Algorithmes & Techniques Forensiques](#10-algorithmes--techniques-forensiques)
11. [Interface Utilisateur](#11-interface-utilisateur)
12. [Gestion des Données](#12-gestion-des-données)
13. [Plan de Tests & Validation](#13-plan-de-tests--validation)
14. [Résultats & Performances](#14-résultats--performances)
15. [Gestion de Projet](#15-gestion-de-projet)
16. [Limites & Perspectives](#16-limites--perspectives)
17. [Conclusion](#17-conclusion)
18. [Annexes](#18-annexes)

---

## 1. Présentation Générale

**ForensicAI** est une application web d'analyse forensique d'images, développée en Python avec le framework Streamlit. Elle permet de distinguer les photographies authentiques des images générées par Intelligence Artificielle (IA), et de détecter les manipulations partielles (splicing, copy-move, retouche).

L'application combine **10 techniques d'analyse forensique** basées sur les mathématiques du signal (FFT, DCT, ELA, GLCM, etc.) et offre deux modes d'affichage : **Grand Public** (explications simplifiées) et **Expert** (métriques techniques détaillées).

### Fiche d'identité du projet

| Critère            | Détail                                         |
| ------------------ | ---------------------------------------------- |
| **Nom**            | ForensicAI V9                                  |
| **Type**           | Application web d'analyse forensique           |
| **Langage**        | Python 3.9+                                    |
| **Framework UI**   | Streamlit ≥ 1.30                               |
| **Lignes de code** | ~2 700 lignes (hors dépendances)               |
| **Modules**        | 5 modules Python + 1 script de test            |
| **Techniques**     | 10 techniques forensiques + recherche inversée |
| **Entrée**         | Images JPG, PNG, WebP                          |
| **Sortie**         | Verdict, scores, heatmaps, rapports visuels    |

---

## 2. Contexte & Problématique

### 2.1 Contexte

Avec l'explosion des modèles de génération d'images (DALL-E, Midjourney, Stable Diffusion, GANs), il devient de plus en plus difficile de distinguer visuellement une photographie authentique d'une image synthétique. Cette problématique touche :

- **Le journalisme** : vérification de l'authenticité des images d'actualité
- **La justice** : preuves photographiques manipulées
- **Les réseaux sociaux** : deepfakes et désinformation
- **Le commerce** : fausses images de produits

### 2.2 Problématique

> **Comment détecter de manière fiable et accessible les images générées par IA et les manipulations partielles d'images, sans recourir à des modèles de deep learning nécessitant un entraînement coûteux ?**

### 2.3 Hypothèse de travail

Les images générées par IA présentent des **signatures mathématiques invisibles** — dans le domaine fréquentiel (FFT, DCT), dans la structure du bruit numérique, et dans les propriétés statistiques des pixels — qui diffèrent fondamentalement de celles des photographies réelles capturées par un capteur optique.

---

## 3. Objectifs du Projet

### 3.1 Objectifs principaux

1. **Détecter les images générées par IA** via l'analyse de 5 signatures mathématiques fondamentales (moteur V7)
2. **Détecter les manipulations partielles** (splicing, copy-move) via 7 techniques de cohérence régionale (moteur V8)
3. **Ajouter des techniques avancées** inspirées de la littérature scientifique récente (moteur V9 : DCT, co-occurrence, ZED)
4. **Rechercher les images en ligne** via la recherche inversée (SerpApi/Google Lens)

### 3.2 Objectifs secondaires

- Fournir deux niveaux d'explication (Grand Public / Expert)
- Visualiser les résultats via des heatmaps et rapports graphiques
- Maintenir un temps d'analyse inférieur à 1 seconde par image
- Concevoir une architecture modulaire et extensible

---

## 4. Périmètre et Livrables

### 4.1 Périmètre

| Inclus                                      | Exclu                                   |
| ------------------------------------------- | --------------------------------------- |
| Analyse forensique par traitement du signal | Analyse par réseau de neurones entraîné |
| Détection IA (GAN, Diffusion)               | Détection vidéo deepfake                |
| Détection manipulation partielle (splicing) | Analyse de métadonnées EXIF             |
| Recherche inversée d'images via API         | Blockchain / certification d'image      |
| Interface web responsive                    | Application mobile native               |

### 4.2 Livrables

| #   | Livrable                   | Format        | Statut |
| --- | -------------------------- | ------------- | ------ |
| 1   | Application ForensicAI V9  | Code Python   | ✅     |
| 2   | Module Détection Splicing  | Module Python | ✅     |
| 3   | Module Techniques Avancées | Module Python | ✅     |
| 4   | Module Recherche Inversée  | Module Python | ✅     |
| 5   | Module Visualisation       | Module Python | ✅     |
| 6   | Suite de Tests             | Script Python | ✅     |
| 7   | Rapport d'implémentation   | Markdown      | ✅     |
| 8   | Présentation               | PowerPoint    | ✅     |

---

## 5. Analyse des Besoins

### 5.1 Besoins fonctionnels

| ID    | Besoin                                 | Priorité |
| ----- | -------------------------------------- | -------- |
| BF-01 | Uploader une image (JPG/PNG/WebP)      | Haute    |
| BF-02 | Analyser si l'image est générée par IA | Haute    |
| BF-03 | Détecter les zones manipulées          | Haute    |
| BF-04 | Afficher un verdict clair              | Haute    |
| BF-05 | Visualiser une carte de chaleur        | Moyenne  |
| BF-06 | Rechercher l'image sur Internet        | Moyenne  |
| BF-07 | Afficher des explications adaptées     | Moyenne  |
| BF-08 | Exporter un rapport visuel             | Basse    |

### 5.2 Besoins non fonctionnels

| ID     | Besoin        | Critère                      |
| ------ | ------------- | ---------------------------- |
| BNF-01 | Performance   | Analyse < 1s par image       |
| BNF-02 | Compatibilité | Navigateur web standard      |
| BNF-03 | Extensibilité | Architecture modulaire       |
| BNF-04 | Utilisabilité | Mode Grand Public accessible |
| BNF-05 | Fiabilité     | Réduction des faux positifs  |

---

## 6. Revue de Littérature

Le développement s'appuie sur **7 articles scientifiques** analysés :

| #   | Article                                        | Technique Intégrée                         |
| --- | ---------------------------------------------- | ------------------------------------------ |
| 1   | Cozzolino et al. — _Zero-Shot Detection (ZED)_ | Écart de coût de codage multi-résolution   |
| 2   | Bird & Lotfi — _CIFAKE_                        | Imperfections d'arrière-plan, Grad-CAM     |
| 3   | Deepfake-Eval-2024                             | Benchmark : AUC ~0.5 en conditions réelles |
| 4   | Mahara & Rishe — _Comprehensive Review_        | Taxonomie : spatial, fréquentiel, patch    |
| 5   | Deep Learning in Image Processing              | CNNs → Transformers → Diffusion            |
| 6   | Combating Deepfakes                            | ViT + augmentation (99%+ AUC)              |
| 7   | GAN Image Detection Survey                     | Co-occurrence matrices, fingerprints       |

### 6.1 Tableau Synthétique de l'État de l'Art

Le tableau ci-dessous synthétise les contributions, problèmes, solutions et limites des travaux scientifiques pertinents ayant guidé le développement de ForensicAI.

| **Auteurs & Année**                                       | **Idée Générale**                                                                                                                                                                 | **Problèmes Émis**                                                                                                                                                                                                    | **Solution Proposée**                                                                                                                                                                                                                        | **Limites de la Solution**                                                                                                                                                                                                              |
| --------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Cozzolino, Poggi, Nießner & Verdoliva** (2024)          | Détection _zero-shot_ d'images IA sans donnée synthétique d'entraînement, en mesurant la "surprise" statistique par rapport à un modèle d'images réelles.                         | • Détecteurs supervisés à ré-entraîner pour chaque nouveau générateur (DALL·E, Midjourney, SDXL) • Faible généralisation GAN↔Diffusion • Acquisition de données synthétiques coûteuse et biaisée                      | **ZED** : encodeur sans perte multi-résolution (SReC) prédisant la distribution de chaque pixel. L'écart NLL − Entropie sert de feature discriminante unique. AUC > 95% sur DALL·E, Midjourney, SDXL. Amélioration de +3.4% vs SOTA.         | • Dépendance au modèle SReC pré-entraîné • Feature unique → information limitée pour cas ambigus • Performances réduites sous forte compression JPEG • Ne détecte pas les manipulations partielles (splicing)                           |
| **Bird & Lotfi** (2024)                                   | Classification binaire (réel/IA) par CNN optimisé avec IA explicable (Grad-CAM) pour identifier les zones discriminantes invisibles à l'œil humain.                               | • Humains incapables de distinguer images IA des photos réelles • Manque de datasets comparant images réelles et synthétiques de mêmes catégories • Modèles de détection = "boîtes noires"                            | **CIFAKE** : dataset de 120 000 images (60k CIFAR-10 + 60k Stable Diffusion v1.4). CNN avec recherche d'hyperparamètres (36 topologies) → 92.98% précision. Grad-CAM révèle que le modèle se concentre sur les imperfections d'arrière-plan. | • Images 32×32 pixels uniquement (faible résolution) • Entraîné sur Stable Diffusion v1.4 seul • 92.98% insuffisant en conditions réelles • Pas de test de robustesse post-traitement (JPEG, resize)                                    |
| **Chandra, Murtfeldt, Qiu et al.** — TrueMedia.org (2024) | Benchmark multimodal de deepfakes _in-the-wild_ (vidéo, audio, image) collectés sur les réseaux sociaux en 2024.                                                                  | • Benchmarks académiques obsolètes et non représentatifs • AUC ≈ 1.0 sur datasets académiques mais échec en conditions réelles • Manque de diversité (langues, ethnies, types de manipulation)                        | **Deepfake-Eval-2024** : 45h vidéo, 56.5h audio, 1975 images, 52 langues, 88 sites sources. Évaluation de 9 modèles open-source + 22 commerciaux. AUC chute de 50% (vidéo), 48% (audio), 45% (image) vs benchmarks précédents.               | • Dataset plus petit que les benchmarks synthétiques • 6-9% de désaccord inter-annotateurs • Aucun modèle n'atteint ≥90% de précision humaine • Ne propose pas de nouveau détecteur                                                     |
| **Mahara & Rishe** (2025)                                 | Revue systématique et taxonomie complète des méthodes de détection d'images IA en 7 catégories : spatial, fréquentiel, fingerprint, patch, training-free, multimodal, commercial. | • Revues existantes focalisées sur les deepfakes, ignorant les avancées multimodales et training-free • Absence de cadre unifié de comparaison • Problème de généralisation cross-family, cross-category, cross-scene | Taxonomie en 7 catégories avec critères de généralisation. Analyse comparative sur UnivFD/GenImage. Recensement de 40+ méthodes. Identification des frameworks hybrides (training-free + raisonnement multimodal) comme direction future.    | • Revue descriptive sans nouveau modèle • Comparaison limitée aux métriques des articles sources • Méthodes MLLM nécessitent des ressources GPU considérables • Peu de méthodes satisfont les 3 critères de généralisation              |
| **Trigka & Dritsas** (2025)                               | Revue exhaustive de l'évolution du deep learning pour le traitement d'images : des CNNs aux ViT, GANs et modèles de diffusion.                                                    | • Dépendance aux grands datasets labellisés • Complexité computationnelle croissante • Interprétabilité insuffisante des modèles DL • Biais et problèmes éthiques de l'IA                                             | Synthèse des avancées architecturales (ResNet, DenseNet, YOLO, U-Net, ViT, GANs, Diffusion). Couverture des techniques d'optimisation : transfer learning, augmentation, régularisation, adversarial training, self-supervised learning.     | • Revue généraliste, pas ciblée sur la détection de faux • Pas de nouveau modèle proposé • Architectures émergentes (quantum, neuromorphic) restent spéculatives • Pas de comparaison quantitative sur benchmark commun                 |
| **Kumar & Narang** (2024)                                 | Détection de deepfakes par Vision Transformer (ViT) modifié, fine-tuné sur OpenForensics avec augmentation robuste.                                                               | • Deepfakes hyper-réalistes menacent vie privée et confiance numérique • Méthodes existantes manquent de généralisation • Déséquilibre des classes dégrade les performances                                           | Fine-tuning de google/vit-base-patch16-224 sur OpenForensics avec augmentation (flips, rotations, jittering). Suréchantillonnage stratifié. Résultats : ≥99.2% précision en 2 epochs. Inférence : 95 images/sec.                             | • Testé uniquement sur OpenForensics (un seul dataset) • Aucune évaluation cross-dataset ou cross-generator • 2 epochs → risque de sous-optimisation pour cas difficiles • Non vérifié sur deepfakes _in-the-wild_ récents (Sora, SDXL) |

---

## 7. Architecture Technique

### 7.1 Architecture Globale

L'application suit une **architecture modulaire en couches** :

```
┌──────────────────────────────────────────────────────┐
│                   Couche Présentation                 │
│              (Streamlit UI — app.py)                 │
├──────────────────────────────────────────────────────┤
│                   Couche Métier                       │
│  ┌────────────┐ ┌───────────┐ ┌──────────────────┐  │
│  │ V7 Core    │ │ V8 Splicing│ │ V9 Advanced      │  │
│  │ (app.py)   │ │ (splicing) │ │ (adv_forensics)  │  │
│  └────────────┘ └───────────┘ └──────────────────┘  │
├──────────────────────────────────────────────────────┤
│                   Couche Services                     │
│  ┌────────────────┐  ┌──────────────────────┐        │
│  │ Visualization  │  │ Reverse Search       │        │
│  │ (visualization)│  │ (reverse_search)     │        │
│  └────────────────┘  └──────────────────────┘        │
├──────────────────────────────────────────────────────┤
│                Couche Bibliothèques                   │
│  NumPy · OpenCV · SciPy · scikit-image · matplotlib  │
│  Pillow · Requests · SerpApi                         │
└──────────────────────────────────────────────────────┘
```

### 7.2 Structure des Fichiers

```
rf-app/
├── app.py                       # Point d'entrée + moteur V7 + UI Streamlit
├── requirements.txt             # Dépendances Python
├── .env / .env.example          # Configuration (clés API)
├── .gitignore                   # Exclusions Git
├── utils/
│   ├── __init__.py              # Exports du package
│   ├── splicing_detection.py    # Moteur V8 — 7 techniques manipulation
│   ├── advanced_forensics.py    # Moteur V9 — 3 techniques avancées
│   ├── reverse_search.py        # Recherche inversée d'images
│   └── visualization.py         # Visualisations (heatmaps, graphiques)
├── test_pipeline.py             # Tests automatisés du pipeline
├── extract_articles.py          # Extraction de texte des articles PDF
├── data/
│   ├── train/
│   │   ├── FAKE/                # Images générées pour entraînement
│   │   └── REAL/                # Images authentiques pour entraînement
│   └── test/
│       ├── FAKE/                # Images générées pour test
│       └── REAL/                # Images authentiques pour test
├── test/
│   └── FAKE/                    # Images de test supplémentaires
├── Articles/                    # 7 articles scientifiques (PDF)
├── rapport.md                   # Rapport d'implémentation V9
├── Presentation_ForensicAI.pptx # Présentation du projet
└── articles_summary.txt         # Résumés extraits des articles
```

### 7.3 Stack Technologique

```mermaid
graph TB
    subgraph Frontend["Couche Présentation"]
        ST["Streamlit 1.30+"]
        MPL["Matplotlib"]
    end

    subgraph Backend["Couche Traitement"]
        NP["NumPy"]
        CV["OpenCV"]
        SP["SciPy"]
        SK["scikit-image"]
        PIL["Pillow"]
    end

    subgraph External["Services Externes"]
        SERP["SerpApi"]
        IMGBB["ImgBB"]
    end

    ST --> NP
    ST --> MPL
    NP --> CV
    NP --> SP
    NP --> SK
    ST --> PIL
    ST --> SERP
    ST --> IMGBB
```

---

## 8. Diagrammes UML

### 8.1 Diagramme de Cas d'Utilisation

```mermaid
graph TB
    subgraph Système["ForensicAI V9"]
        UC1["Uploader une image"]
        UC2["Analyser authenticité IA"]
        UC3["Détecter manipulations"]
        UC4["Rechercher image en ligne"]
        UC5["Visualiser heatmap"]
        UC6["Consulter explications"]
        UC7["Exporter rapport visuel"]
        UC8["Configurer clé API"]
        UC9["Changer mode affichage"]
    end

    GP["👤 Grand Public"]
    EX["🔬 Expert"]
    API["🌐 SerpApi"]

    GP --> UC1
    GP --> UC2
    GP --> UC3
    GP --> UC4
    GP --> UC6
    GP --> UC9

    EX --> UC1
    EX --> UC2
    EX --> UC3
    EX --> UC4
    EX --> UC5
    EX --> UC6
    EX --> UC7
    EX --> UC8
    EX --> UC9

    UC4 --> API
```

### 8.2 Diagramme de Classes

```mermaid
classDiagram
    class AppPy {
        +analyze_color_richness(image_rgb) float
        +detect_jpeg_grid(image_gray) float
        +get_spectral_slope(image_gray) tuple
        +get_noise_correlation(image_rgb) tuple
        +compute_ela(image_rgb, quality) tuple
        +compute_local_entropy(image_gray, block_size) tuple
        +plot_spectral_analysis(image_gray, ...) Figure
        +get_simplified_explanation(results) dict
        +get_simplified_splicing_explanation(results) dict
        +analyze_image(image) dict
    }

    class SplicingDetection {
        -_divide_into_grid(image, grid_size) list
        +analyze_regional_illumination(image_rgb, grid_size) dict
        +detect_ela_inconsistency(image_rgb, grid_size, quality) dict
        +analyze_noise_coherence(image_rgb, grid_size) dict
        +detect_edge_artifacts(image_rgb, threshold) dict
        +analyze_texture_coherence(image_rgb, grid_size) dict
        +detect_jpeg_ghosts(image_rgb, quality_range) dict
        +detect_copy_move(image_rgb, min_matches) dict
        +analyze_splicing(image) dict
    }

    class AdvancedForensics {
        +analyze_dct_spectral(image_rgb, block_size) dict
        +analyze_cooccurrence(image_rgb) dict
        +analyze_coding_cost_gap(image_rgb) dict
        +compute_technique_agreement(scores, threshold) dict
        -_dct_description_public(score) str
        -_dct_description_expert(score, ...) str
        -_cooc_description_public(score) str
        -_cooc_description_expert(score, ...) str
        -_zed_description_public(score) str
        -_zed_description_expert(score, ...) str
    }

    class ReverseSearch {
        -_image_to_base64(image, max_size) str
        +reverse_image_search(image, api_key) dict
        +upload_image_temp(image) str
        +reverse_search_google_lens(image) dict
        +compare_with_online_source(original, online_url) dict
        +generate_search_report(results) str
    }

    class Visualization {
        +MANIPULATION_CMAP LinearSegmentedColormap
        +create_heatmap_overlay(image, heatmap, alpha, normalize) ndarray
        +create_region_grid_visualization(image, scores, ...) Figure
        +create_manipulation_report_figure(results) Figure
        +visualize_suspect_regions(image, suspect_regions, ...) Figure
        +create_comparison_figure(original, analysis_images, ...) Figure
        -_draw_gauge(ax, value, title) void
    }

    AppPy --> SplicingDetection : utilise
    AppPy --> ReverseSearch : utilise
    AppPy --> Visualization : utilise
    SplicingDetection --> AdvancedForensics : intègre
    SplicingDetection --> Visualization : utilise
```

### 8.3 Diagramme de Séquence — Analyse Forensique V7

```mermaid
sequenceDiagram
    actor U as Utilisateur
    participant UI as Streamlit UI
    participant V7 as Moteur V7
    participant FFT as get_spectral_slope
    participant BRT as get_noise_correlation
    participant ELA as compute_ela
    participant JPG as detect_jpeg_grid
    participant ENT as compute_local_entropy

    U->>UI: Upload image (JPG/PNG/WebP)
    U->>UI: Clic "Lancer Analyse V7"
    UI->>V7: analyze_image(image)

    par Calcul parallèle des 5 techniques
        V7->>FFT: get_spectral_slope(gray)
        FFT-->>V7: slope, radial_profile
        V7->>BRT: get_noise_correlation(rgb)
        BRT-->>V7: corr_rg, corr_rb, corr_gb
        V7->>ELA: compute_ela(rgb, quality=75)
        ELA-->>V7: ela_img, ela_std
        V7->>JPG: detect_jpeg_grid(gray)
        JPG-->>V7: jpeg_artifact
        V7->>ENT: compute_local_entropy(gray)
        ENT-->>V7: entropy_map, entropy_contrast
    end

    V7->>V7: Scoring (score_fake vs score_real)
    V7->>V7: Déterminer verdict
    V7-->>UI: results dict

    alt Mode Grand Public
        UI->>UI: get_simplified_explanation(results)
        UI-->>U: Conclusion simplifiée + indices
    else Mode Expert
        UI-->>U: Métriques détaillées + graphiques
    end
```

### 8.4 Diagramme de Séquence — Détection de Manipulation V8/V9

```mermaid
sequenceDiagram
    actor U as Utilisateur
    participant UI as Streamlit UI
    participant SP as analyze_splicing
    participant T1 as Illumination
    participant T2 as ELA Zonal
    participant T3 as Bruit
    participant T4 as Bordures
    participant T5 as Texture GLCM
    participant T6 as JPEG Ghosts
    participant T7 as Copy-Move
    participant T8 as DCT Spectral
    participant T9 as Co-occurrence
    participant T10 as ZED Coding Gap
    participant AGR as Accord Inter-Techniques

    U->>UI: Clic "Analyser Manipulations"
    UI->>SP: analyze_splicing(image)

    SP->>T1: analyze_regional_illumination()
    SP->>T2: detect_ela_inconsistency()
    SP->>T3: analyze_noise_coherence()
    SP->>T4: detect_edge_artifacts()
    SP->>T5: analyze_texture_coherence()
    SP->>T6: detect_jpeg_ghosts()
    SP->>T7: detect_copy_move()
    SP->>T8: analyze_dct_spectral()
    SP->>T9: analyze_cooccurrence()
    SP->>T10: analyze_coding_cost_gap()

    SP->>AGR: compute_technique_agreement(scores)
    AGR-->>SP: agreement_rate, bonus
    SP->>SP: Score global pondéré + bonus
    SP-->>UI: Résultats complets
    UI-->>U: Verdict + Heatmap + Scores
```

### 8.5 Diagramme d'Activité — Pipeline Complet

```mermaid
flowchart TD
    A([Début]) --> B[Upload Image]
    B --> C{Format valide ?}
    C -->|Non| D[Erreur : format non supporté]
    C -->|Oui| E[Afficher image]
    E --> F{Quel onglet ?}

    F -->|V7| G[Analyse Forensique V7]
    G --> G1[Pente Spectrale FFT]
    G --> G2[Corrélation Bruit R/G]
    G --> G3[Analyse ELA]
    G --> G4[Grille JPEG 8x8]
    G --> G5[Entropie Locale]
    G1 & G2 & G3 & G4 & G5 --> H[Calcul Score Net]
    H --> I{net_score >= 50 ?}
    I -->|Oui| J["🤖 IA GÉNÉRATIVE"]
    I -->|Non| K{net_score >= 30 ?}
    K -->|Oui| L["⚠️ PROBABLEMENT IA"]
    K -->|Non| M{net_score >= 15 ?}
    M -->|Oui| N["❓ INCERTAIN"]
    M -->|Non| O["📷 AUTHENTIQUE"]

    F -->|V8/V9| P[Détection Manipulation]
    P --> P1[7 Techniques V8]
    P --> P2[3 Techniques V9]
    P1 & P2 --> Q[Score Global Pondéré]
    Q --> R[Accord Inter-Techniques]
    R --> S{score >= 50 ?}
    S -->|Oui| T["🚨 MANIPULATION DÉTECTÉE"]
    S -->|Non| U{score >= 25 ?}
    U -->|Oui| V["⚠️ MANIPULATION POSSIBLE"]
    U -->|Non| W["✅ IMAGE COHÉRENTE"]

    F -->|Recherche| X[Recherche Inversée]
    X --> Y[Envoi à SerpApi]
    Y --> Z{Trouvée ?}
    Z -->|Oui| AA["🔴 Trouvée en ligne"]
    Z -->|Non| AB["✅ Non trouvée"]
```

### 8.6 Diagramme de Composants

```mermaid
graph TB
    subgraph UI["Interface Utilisateur"]
        TAB1["Onglet V7<br/>Analyse Forensique"]
        TAB2["Onglet V8/V9<br/>Détection Manipulation"]
        TAB3["Onglet Recherche<br/>Inversée"]
        SIDE["Sidebar<br/>Configuration"]
    end

    subgraph Core["Moteur d'Analyse"]
        V7["Moteur V7<br/>5 techniques"]
        V8["Moteur V8<br/>7 techniques"]
        V9["Moteur V9<br/>3 techniques"]
    end

    subgraph Services["Services"]
        VIZ["Visualisation<br/>Heatmaps, Gauges"]
        REV["Recherche Inversée<br/>SerpApi, Google Lens"]
    end

    subgraph Ext["Externes"]
        SERP["SerpApi"]
        IMGBB["ImgBB"]
    end

    TAB1 --> V7
    TAB2 --> V8
    TAB2 --> V9
    TAB3 --> REV

    V7 --> VIZ
    V8 --> VIZ
    V8 --> V9
    REV --> SERP
    REV --> IMGBB
```

### 8.7 Diagramme de Déploiement

```mermaid
graph TB
    subgraph Client["Navigateur Web"]
        BR["Chrome / Firefox / Edge"]
    end

    subgraph Serveur["Serveur Local"]
        ST["Streamlit Server<br/>Port 8501"]
        PY["Python 3.9+"]
        VENV["Environnement Virtuel<br/>(venv)"]
    end

    subgraph APIs["APIs Externes"]
        SA["SerpApi<br/>Recherche d'images"]
        IB["ImgBB<br/>Upload temporaire"]
    end

    BR -->|HTTP| ST
    ST --> PY
    PY --> VENV
    ST -->|HTTPS| SA
    ST -->|HTTPS| IB
```

### 8.8 Diagramme d'États — Cycle de vie d'une analyse

```mermaid
stateDiagram-v2
    [*] --> Attente : Lancement application
    Attente --> ImageChargee : Upload fichier
    ImageChargee --> AnalyseV7 : Clic Analyse V7
    ImageChargee --> AnalyseManipulation : Clic Analyse Manipulation
    ImageChargee --> RechercheInversee : Clic Recherche Web

    state AnalyseV7 {
        [*] --> CalculFFT
        CalculFFT --> CalculBruit
        CalculBruit --> CalculELA
        CalculELA --> CalculJPEG
        CalculJPEG --> CalculEntropie
        CalculEntropie --> Scoring
        Scoring --> VerdictV7
    }

    state AnalyseManipulation {
        [*] --> TechniquesV8
        TechniquesV8 --> TechniquesV9
        TechniquesV9 --> AccordInterTechniques
        AccordInterTechniques --> ScoreGlobal
        ScoreGlobal --> VerdictManipulation
    }

    state RechercheInversee {
        [*] --> EnvoiAPI
        EnvoiAPI --> AttenteReponse
        AttenteReponse --> ResultatsRecherche
    }

    AnalyseV7 --> ResultatAffiche
    AnalyseManipulation --> ResultatAffiche
    RechercheInversee --> ResultatAffiche
    ResultatAffiche --> ImageChargee : Nouvelle analyse
    ResultatAffiche --> Attente : Nouvelle image
```

---

## 9. Description des Modules

### 9.1 `app.py` — Point d'entrée (1 026 lignes)

**Rôle** : Moteur V7 (5 techniques fondamentales) + interface Streamlit complète.

| Fonction                                | Lignes  | Description                                 |
| --------------------------------------- | ------- | ------------------------------------------- |
| `analyze_color_richness()`              | 37-40   | Vérifie la saturation moyenne (HSV)         |
| `detect_jpeg_grid()`                    | 42-62   | Détecte les artefacts de blocs JPEG 8x8     |
| `get_spectral_slope()`                  | 64-90   | Analyse FFT avec loi de puissance 1/f       |
| `get_noise_correlation()`               | 92-108  | Corrélation du bruit inter-canaux R/G/B     |
| `compute_ela()`                         | 110-145 | Error Level Analysis avec amplification x10 |
| `compute_local_entropy()`               | 147-173 | Entropie locale par fenêtre glissante       |
| `plot_spectral_analysis()`              | 175-192 | Graphique log-log du profil spectral        |
| `get_simplified_explanation()`          | 194-248 | Explications Grand Public pour détection IA |
| `get_simplified_splicing_explanation()` | 250-305 | Explications Grand Public pour manipulation |
| `analyze_image()`                       | 307-500 | Pipeline principal V7 avec scoring          |

### 9.2 `utils/splicing_detection.py` — Moteur V8 (706 lignes)

**Rôle** : Détection de manipulations partielles via 7 techniques de cohérence régionale.

| Technique                     | Fonction                          | Principe                            |
| ----------------------------- | --------------------------------- | ----------------------------------- |
| T1 — Illumination Régionale   | `analyze_regional_illumination()` | Cohérence L*a*b\* par zones         |
| T2 — ELA Zonal                | `detect_ela_inconsistency()`      | Erreur de compression par régions   |
| T3 — Cohérence du Bruit       | `analyze_noise_coherence()`       | Patterns de bruit inter-zones       |
| T4 — Bordures Artificielles   | `detect_edge_artifacts()`         | Détection de transitions anormales  |
| T5 — Cohérence Texture (GLCM) | `analyze_texture_coherence()`     | Matrices de co-occurrence par zones |
| T6 — Fantômes JPEG            | `detect_jpeg_ghosts()`            | Compression multiple détectée       |
| T7 — Copy-Move                | `detect_copy_move()`              | Duplication par descripteurs ORB    |

**Pipeline principal** : `analyze_splicing()` — orchestre les 10 techniques (V8 + V9), pondère les scores, et calcule l'accord inter-techniques.

### 9.3 `utils/advanced_forensics.py` — Moteur V9 (599 lignes)

**Rôle** : 3 techniques issues de la littérature scientifique récente.

| Technique                  | Fonction                    | Source               | Métriques                                            |
| -------------------------- | --------------------------- | -------------------- | ---------------------------------------------------- |
| T8 — DCT Spectral          | `analyze_dct_spectral()`    | Comprehensive Review | CV des coefficients AC, ratio HF, entropie, kurtosis |
| T9 — Co-occurrence Pixels  | `analyze_cooccurrence()`    | Goebel et al. (2020) | Homogénéité, énergie, contraste, entropie GLCM       |
| T10 — Coût de Codage (ZED) | `analyze_coding_cost_gap()` | Cozzolino et al.     | D⁰, Δ₀₁, ratio NLL/Entropie                          |

**Utilitaire** : `compute_technique_agreement()` — calcule le taux de convergence entre techniques.

### 9.4 `utils/reverse_search.py` — Recherche Inversée (365 lignes)

**Rôle** : Recherche d'images similaires en ligne via SerpApi et Google Lens.

| Fonction                       | Description                                   |
| ------------------------------ | --------------------------------------------- |
| `reverse_image_search()`       | Recherche principale via SerpApi              |
| `upload_image_temp()`          | Upload temporaire sur ImgBB                   |
| `reverse_search_google_lens()` | Fallback via scraping Google Lens             |
| `compare_with_online_source()` | Comparaison SSIM avec source trouvée en ligne |
| `generate_search_report()`     | Rapport Markdown des résultats                |

### 9.5 `utils/visualization.py` — Visualisation (420 lignes)

**Rôle** : Fonctions de rendu graphique pour les résultats d'analyse.

| Fonction                              | Description                          |
| ------------------------------------- | ------------------------------------ |
| `create_heatmap_overlay()`            | Superposition heatmap sur l'image    |
| `create_region_grid_visualization()`  | Grille de scores par région          |
| `create_manipulation_report_figure()` | Figure multi-panneaux récapitulative |
| `visualize_suspect_regions()`         | Dessin des régions suspectes         |
| `create_comparison_figure()`          | Comparaison originale vs analyses    |
| `_draw_gauge()`                       | Indicateur visuel de type gauge      |

---

## 10. Algorithmes & Techniques Forensiques

### 10.1 Moteur V7 — Détection d'Images IA

#### Technique 1 : Pente Spectrale (FFT)

- **Principe** : Les images naturelles suivent une loi de puissance 1/f dans le domaine fréquentiel. Les images IA ont une pente trop plate.
- **Seuils** : `slope > -1.2` → suspect (+25 pts) | `slope < -2.5` → authentique (+25 pts)
- **Algorithme** : FFT 2D → profil radial moyen → régression log-log

#### Technique 2 : Corrélation du Bruit Chromatique

- **Principe** : Le bruit d'un capteur réel (matrice de Bayer) crée une corrélation imparfaite entre canaux R et G. Les images IA ont un bruit trop corrélé.
- **Seuils** : `corr_rg > 0.96` → suspect (+30 pts) | `0.2 < corr_rg < 0.92` → authentique (+20 pts)

#### Technique 3 : Error Level Analysis (ELA)

- **Principe** : Recompression JPEG à qualité 75, puis différence amplifiée x10 avec l'original.
- **Seuils** : `ela_std < 8` → suspect (+10 pts) | `ela_std > 40` → authentique (+20 pts)

#### Technique 4 : Grille JPEG 8x8

- **Principe** : Les photos JPEG réelles présentent des artefacts de blocs 8x8 caractéristiques.
- **Seuils** : `jpeg > 1.5` → authentique (+30 pts) | `jpeg > 0.5` → (+15 pts)

#### Technique 5 : Entropie Locale

- **Principe** : Analyse de la complexité texturale par fenêtre glissante (disque rayon 5).
- **Seuils** : `contrast < 0.25` → suspect (+10 pts) | `contrast > 1.5` → authentique (+25 pts)

### 10.2 Scoring V7

```
net_score = score_fake - score_real

Verdict:
  net_score >= 50  →  "🤖 IA GÉNÉRATIVE"
  net_score >= 30  →  "⚠️ PROBABLEMENT IA"
  net_score >= 15  →  "❓ INCERTAIN"
  net_score <  15  →  "📷 AUTHENTIQUE"

Confiance = clamp(50 + net_score, 0, 100)
```

### 10.3 Pondération V8/V9

| Technique         | Poids    |
| ----------------- | -------- |
| Illumination      | 0.14     |
| ELA Zonal         | 0.14     |
| Bruit             | 0.10     |
| Bordures          | 0.07     |
| Texture GLCM      | 0.10     |
| JPEG Ghost        | 0.07     |
| Copy-Move         | 0.08     |
| DCT Spectral      | 0.12     |
| Co-occurrence     | 0.08     |
| Coût Codage (ZED) | 0.10     |
| **Total**         | **1.00** |

---

## 11. Interface Utilisateur

### 11.1 Layout Streamlit

L'interface se compose de :

1. **Sidebar** : Configuration (mode Grand Public/Expert, clé API SerpApi, documentation des techniques)
2. **Zone principale** avec 3 onglets :
   - **🔬 Analyse Forensique V7** : verdict, métriques, graphiques FFT/ELA/Entropie/Bruit
   - **🔀 Détection Manipulation** : heatmap, scores par technique, régions suspectes
   - **🔍 Recherche Inversée** : résultats SerpApi, correspondances en ligne

### 11.2 Modes d'Affichage

| Fonctionnalité | Grand Public 🟢                 | Expert 🔬                         |
| -------------- | ------------------------------- | --------------------------------- |
| Verdict        | Phrase explicative simple       | Code verdict + scores numériques  |
| Métriques      | 3 indicateurs résumés           | 6+ métriques détaillées           |
| Graphiques     | Masqués par défaut              | Spectre FFT, ELA, Entropie, Bruit |
| Manipulation   | Explication en français courant | Scores techniques + descriptions  |
| Rapport visuel | Résumé simplifié                | Figure multi-panneaux complète    |

---

## 12. Gestion des Données

### 12.1 Données d'entrée

- **Formats acceptés** : JPG, JPEG, PNG, WebP
- **Taille** : Aucune limite imposée (redimensionnement interne si nécessaire)
- **Source** : Upload via le widget Streamlit `st.file_uploader`

### 12.2 Données de test

```
data/
├── train/
│   ├── FAKE/    # Images synthétiques (entraînement)
│   └── REAL/    # Photos authentiques (entraînement)
└── test/
    ├── FAKE/    # Images synthétiques (validation)
    └── REAL/    # Photos authentiques (validation)
```

### 12.3 Configuration

Variables d'environnement (`.env`) :

- `SERPAPI_KEY` : Clé API SerpApi pour la recherche inversée
- `IMGBB_KEY` : Clé API ImgBB pour l'upload temporaire

---

## 13. Plan de Tests & Validation

### 13.1 Tests automatisés (`test_pipeline.py`)

| Test                       | Description                          | Résultat |
| -------------------------- | ------------------------------------ | -------- |
| DCT Spectral               | Score entre 0 et 100, clés présentes | ✅       |
| Co-occurrence              | Score entre 0 et 100, clés présentes | ✅       |
| Coding Cost Gap            | Score entre 0 et 100, clés présentes | ✅       |
| Accord inter-techniques    | Calcul correct du taux               | ✅       |
| Descriptions public/expert | Présentes dans chaque résultat       | ✅       |
| Pipeline complet           | 10 techniques, verdict, accord       | ✅       |

### 13.2 Métriques de validation

- **Temps d'exécution** : < 0.4s pour le pipeline complet (10 techniques)
- **Nouvelles techniques seules** : ~0.01-0.02s par image
- **Assertions** : Toutes passent sur le jeu de test FAKE

### 13.3 Stratégie de test

1. **Tests unitaires** : Chaque technique testée individuellement sur 5 images FAKE
2. **Tests d'intégration** : Pipeline complet `analyze_splicing()` vérifié
3. **Tests de régression** : Vérification que les seuils V7 évitent les faux positifs
4. **Tests manuels** : Validation via l'interface Streamlit (Grand Public + Expert)

---

## 14. Résultats & Performances

### 14.1 Résultats sur images FAKE (5 images de test)

| Image      | DCT Score | Co-occurrence | Coding Gap | Temps Total |
| ---------- | --------- | ------------- | ---------- | ----------- |
| 0 (10).jpg | 45.0      | 5.0           | 0.0        | 0.01s       |
| 0 (2).jpg  | 45.0      | 5.0           | 0.0        | 0.01s       |
| 0 (3).jpg  | 45.0      | 5.0           | 0.0        | 0.01s       |
| 0 (4).jpg  | 30.0      | 5.0           | 15.0       | 0.01s       |
| 0 (5).jpg  | 45.0      | 15.0          | 0.0        | 0.01s       |

### 14.2 Pipeline complet

- **10 techniques** exécutées en **0.38s** en moyenne
- **Score global** : 29.0 → Verdict : "MANIPULATION POSSIBLE"
- **Impact des nouvelles techniques V9** : +0.01-0.02s (négligeable)

### 14.3 Performance système

| Métrique                 | Valeur        |
| ------------------------ | ------------- |
| Temps analyse V7         | < 0.2s        |
| Temps analyse V8/V9      | < 0.4s        |
| Temps recherche inversée | 2-5s (réseau) |
| Mémoire utilisée         | ~200 Mo       |
| Taille du bundle         | ~2 700 lignes |

---

## 15. Gestion de Projet

### 15.1 Méthodologie

Le projet suit une approche **itérative incrémentale** :

| Version | Focus                         | Techniques | Statut |
| ------- | ----------------------------- | ---------- | ------ |
| V7      | Détection IA (core)           | 5          | ✅     |
| V8      | Détection manipulation        | 7 (+ V7)   | ✅     |
| V9      | Techniques avancées (science) | 3 (+ V8)   | ✅     |

### 15.2 Évolution des versions

```mermaid
gantt
    title Évolution du Projet ForensicAI
    dateFormat YYYY-MM-DD

    section V7 - Core
    Moteur 5 techniques      :done, v7, 2026-02-01, 2026-02-15
    Interface Streamlit       :done, ui, 2026-02-10, 2026-02-18

    section V8 - Splicing
    Module splicing_detection :done, v8s, 2026-02-15, 2026-02-22
    Module reverse_search    :done, v8r, 2026-02-18, 2026-02-23
    Module visualization     :done, v8v, 2026-02-18, 2026-02-23

    section V9 - Science
    Revue littérature        :done, lit, 2026-02-20, 2026-02-24
    Module advanced_forensics :done, v9, 2026-02-24, 2026-02-26
    Intégration & tests      :done, int, 2026-02-25, 2026-02-26

    section Documentation
    Rapport & Présentation   :done, doc, 2026-02-26, 2026-03-03
```

### 15.3 Matrice de Traçabilité

| Besoin | Technique(s)                    | Module                  | Test            |
| ------ | ------------------------------- | ----------------------- | --------------- |
| BF-01  | File uploader Streamlit         | `app.py`                | Manuel          |
| BF-02  | FFT, Bruit, ELA, JPEG, Entropie | `app.py`                | `test_pipeline` |
| BF-03  | 10 techniques V8/V9             | `splicing_detection.py` | `test_pipeline` |
| BF-04  | Scoring + Verdicts              | `app.py`                | Manuel          |
| BF-05  | Heatmap overlay                 | `visualization.py`      | Manuel          |
| BF-06  | SerpApi, Google Lens            | `reverse_search.py`     | Manuel          |
| BF-07  | Mode Grand Public / Expert      | `app.py`                | Manuel          |
| BF-08  | Report figure                   | `visualization.py`      | Manuel          |

### 15.4 Gestion des Risques

| Risque                                 | Probabilité | Impact | Mitigation                             |
| -------------------------------------- | ----------- | ------ | -------------------------------------- |
| Faux positifs sur photos JPEG          | Élevée      | Élevé  | Seuils assouplis, contexte Scan/JPEG   |
| Nouvelles générations IA indétectables | Moyenne     | Élevé  | Architecture extensible, veille techno |
| Quota API SerpApi dépassé              | Moyenne     | Faible | Clé par défaut + fallback Google Lens  |
| Temps d'analyse trop long              | Faible      | Moyen  | Techniques < 0.02s chacune             |

---

## 16. Limites & Perspectives

### 16.1 Limites actuelles

1. **Pas de modèle de deep learning** : L'approche est purement statistique/mathématique
2. **Pas d'analyse EXIF** : Aucune vérification des métadonnées intégrées
3. **Dataset limité** : Peu d'images REAL dans le jeu de test
4. **Calibration à affiner** : Les seuils des techniques V9 nécessitent un plus grand dataset
5. **Pas de détection vidéo** : Uniquement des images fixes

### 16.2 Perspectives d'amélioration

1. **Intégration SReC** : Remplacer le prédicteur statistique ZED par le modèle SReC pré-entraîné
2. **Vision Transformers (ViT)** : Intégrer un modèle ViT pour détection plus robuste
3. **Grad-CAM** : Cartes explicatives des zones contribuant au diagnostic (CIFAKE)
4. **Analyse EXIF** : Vérification des métadonnées embarquées
5. **Dataset élargi** : Benchmark sur CIFAKE, OpenForensics, AutoSplice
6. **API REST** : Exposer le moteur d'analyse comme microservice
7. **Détection vidéo** : Extension aux deepfakes vidéo (frame-by-frame)

---

## 17. Conclusion

Le projet **ForensicAI V9** constitue une solution complète et fonctionnelle de détection d'images IA et de manipulations numériques, fondée sur :

- **10 techniques forensiques** couvrant les domaines spatial, fréquentiel, et statistique
- **Une architecture modulaire** permettant l'ajout facile de nouvelles techniques
- **Deux niveaux d'explication** rendant l'outil accessible au grand public comme aux experts
- **Une intégration avec la littérature scientifique** (7 articles analysés, 3 techniques inspirées)
- **Des performances optimales** (< 0.4s pour l'analyse complète)

L'approche choisie — des techniques mathématiques pures sans entraînement de réseau de neurones — offre l'avantage d'être **zero-shot** (fonctionne sans dataset d'entraînement) et **explicable** (chaque score est interprétable). Les perspectives d'intégration de modèles de deep learning permettront d'améliorer encore la robustesse face aux nouvelles générations d'images synthétiques.

---

## 18. Annexes

### Annexe A : Dépendances du projet

```
streamlit>=1.30.0
numpy>=1.24.0
matplotlib>=3.7.0
opencv-python>=4.8.0
scipy>=1.10.0
Pillow>=9.5.0
scikit-image>=0.21.0
python-dotenv>=1.0.0
requests>=2.31.0
google-search-results>=2.4.2
```

### Annexe B : Commandes d'installation et d'exécution

```bash
# Installation
python -m venv venv
source venv/bin/activate    # Linux/Mac
venv\Scripts\activate       # Windows
pip install -r requirements.txt

# Exécution
streamlit run app.py

# Tests
python test_pipeline.py
```

### Annexe C : Articles scientifiques de référence

1. Cozzolino et al. — _Zero-Shot Detection of AI-Generated Images_
2. Bird & Lotfi — _CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images_
3. _A Multi-Modal In-the-Wild Benchmark of Deepfakes Circulated in 2024_ (Deepfake-Eval-2024)
4. Mahara & Rishe — _Methods and Trends in Detecting AI-Generated Images: A Comprehensive Review_
5. _A Comprehensive Survey of Deep Learning Approaches in Image Processing_
6. _Combating Digitally Altered Images: Deepfake Detection_
7. _Methods and Trends in Detecting AI-Generated Images_ (version complémentaire)
