import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import cv2
from scipy.stats import linregress
from PIL import Image
from io import BytesIO
from skimage.filters.rank import entropy as skimage_entropy
from skimage.morphology import disk
from skimage import img_as_ubyte
import os

# Import des nouveaux modules V8
try:
    from utils.splicing_detection import analyze_splicing
    from utils.reverse_search import reverse_image_search, generate_search_report
    from utils.visualization import (
        create_heatmap_overlay, 
        create_manipulation_report_figure,
        create_region_grid_visualization,
        visualize_suspect_regions
    )
    V8_AVAILABLE = True
except ImportError as e:
    V8_AVAILABLE = False
    V8_ERROR = str(e)

# Configuration de la page
st.set_page_config(
    page_title="ForensicAI V8 - Détecteur d'Images IA & Manipulation",
    page_icon="🕵️‍♂️",
    layout="wide"
)

# --- FONCTIONS CORE (MOTEUR V7 - CORRIGÉ) ---

def analyze_color_richness(image_rgb):
    """Vérifie la saturation moyenne."""
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    return np.mean(hsv[:,:,1])

def detect_jpeg_grid(image_gray):
    """
    Technique 4: Détection de la Grille JPEG (Analyse de Blocs 8x8)
    Détecte les artefacts de compression JPEG présents dans les photos réelles.
    """
    h, w = image_gray.shape
    h8, w8 = (h//8)*8, (w//8)*8
    if h8 == 0 or w8 == 0: return 0
    
    crop = image_gray[:h8, :w8]
    blocks = crop.reshape(h8//8, 8, w8//8, 8)
    
    mean_top = np.mean(blocks[:, 0, :, :])
    mean_bottom = np.mean(blocks[:, 7, :, :])
    mean_left = np.mean(blocks[:, :, :, 0])
    mean_right = np.mean(blocks[:, :, :, 7])
    
    block_borders = (mean_top + mean_bottom + mean_left + mean_right) / 4.0
    block_center = np.mean(blocks[:, 3:5, :, 3:5])
    
    return abs(block_borders - block_center)

def get_spectral_slope(image_gray):
    """
    Technique 1: Analyse de la Pente Spectrale (Loi de Puissance 1/f)
    Les vraies photos suivent une décroissance 1/f naturelle.
    Les IA ont souvent une pente trop plate ou des cassures.
    """
    f = np.fft.fft2(image_gray)
    fshift = np.fft.fftshift(f)
    magnitude = np.abs(fshift)
    h, w = image_gray.shape
    
    # Calcul radial
    center_x, center_y = w // 2, h // 2
    y, x = np.ogrid[-center_y:h-center_y, -center_x:w-center_x]
    r = np.sqrt(x**2 + y**2).astype(int)
    tbin = np.bincount(r.ravel(), magnitude.ravel())
    nr = np.bincount(r.ravel())
    radial_profile = tbin / (nr + 1e-10)
    
    start, end = 10, min(h, w) // 8 
    if end <= start: end = start + 5
    
    slope, intercept, _, _, _ = linregress(
        np.log(np.arange(start, end)), 
        np.log(radial_profile[start:end] + 1e-10)
    )
    return slope, radial_profile, start, end, intercept

def get_noise_correlation(image_rgb):
    """
    Technique 2: Corrélation du Bruit Chromatique (CFA/Bayer)
    Dans un capteur réel, le bruit R et G est corrélé mais imparfait.
    """
    noise_maps = []
    for i in range(3):
        ch = image_rgb[:,:,i]
        blur = cv2.GaussianBlur(ch, (3,3), 0)
        noise = cv2.absdiff(ch, blur).astype(np.float32)
        noise_maps.append(noise)
    
    corr_rg = np.corrcoef(noise_maps[0].ravel(), noise_maps[1].ravel())[0, 1]
    corr_rb = np.corrcoef(noise_maps[0].ravel(), noise_maps[2].ravel())[0, 1]
    corr_gb = np.corrcoef(noise_maps[1].ravel(), noise_maps[2].ravel())[0, 1]
    
    return corr_rg, corr_rb, corr_gb, noise_maps

def compute_ela(image_rgb, quality=75):
    """
    Technique 3: Analyse Forensique de l'Erreur de Compression (ELA)
    CORRIGÉ: Utilise une qualité plus basse pour mieux détecter les différences.
    """
    # Compression JPEG temporaire à qualité BASSE pour amplifier les différences
    pil_img = Image.fromarray(image_rgb)
    buffer = BytesIO()
    pil_img.save(buffer, format='JPEG', quality=quality)
    buffer.seek(0)
    compressed = np.array(Image.open(buffer))
    
    # Calcul de la différence (ELA) avec amplification
    ela = cv2.absdiff(image_rgb, compressed)
    
    # AMPLIFICATION x10 pour mieux voir les différences
    ela_amplified = np.clip(ela.astype(np.float32) * 10, 0, 255).astype(np.uint8)
    ela_amplified = cv2.normalize(ela_amplified, None, 0, 255, cv2.NORM_MINMAX)
    
    # Statistiques de l'ELA (sur l'image amplifiée)
    ela_gray = cv2.cvtColor(ela_amplified, cv2.COLOR_RGB2GRAY)
    ela_std = np.std(ela_gray)
    ela_mean = np.mean(ela_gray)
    
    # Calcul de l'homogénéité (variance locale)
    kernel_size = 16
    h, w = ela_gray.shape
    local_vars = []
    for y in range(0, h - kernel_size, kernel_size):
        for x in range(0, w - kernel_size, kernel_size):
            block = ela_gray[y:y+kernel_size, x:x+kernel_size]
            local_vars.append(np.var(block))
    
    ela_homogeneity = np.std(local_vars) if local_vars else 0
    
    return ela_amplified, ela_std, ela_mean, ela_homogeneity

def compute_local_entropy(image_gray, block_size=32):
    """
    Technique 5: Analyse de l'Entropie et de la Complexité (Zero-Shot)
    """
    # Conversion pour skimage
    img_ubyte = img_as_ubyte(image_gray)
    
    # Calcul d'entropie par fenêtre glissante (disque de rayon 5)
    entropy_map = skimage_entropy(img_ubyte, disk(5))
    
    # Statistiques de contraste d'entropie
    h, w = entropy_map.shape
    blocks = []
    for y in range(0, h - block_size, block_size):
        for x in range(0, w - block_size, block_size):
            blocks.append(np.mean(entropy_map[y:y+block_size, x:x+block_size]))
    
    if len(blocks) > 1:
        entropy_contrast = np.std(blocks)
        entropy_range = np.max(blocks) - np.min(blocks)
    else:
        entropy_contrast = 0
        entropy_range = 0
    
    mean_entropy = np.mean(entropy_map)
    
    return entropy_map, entropy_contrast, mean_entropy, entropy_range

def plot_spectral_analysis(image_gray, slope, radial_profile, start, end, intercept):
    """Génère un graphique Log-Log de la pente spectrale."""
    fig, ax = plt.subplots(figsize=(8, 4))
    
    freqs = np.arange(start, end)
    ax.loglog(freqs, radial_profile[start:end], 'b-', linewidth=2, label='Profil radial')
    
    # Ligne de régression
    ref_line = np.exp(intercept + slope * np.log(freqs))
    ax.loglog(freqs, ref_line, 'r--', linewidth=2, label=f'Régression (pente: {slope:.2f})')
    
    ax.set_xlabel('Fréquence (log)', fontsize=12)
    ax.set_ylabel('Amplitude (log)', fontsize=12)
    ax.legend(loc='upper right')
    ax.set_title('Analyse Spectrale - Loi de Puissance 1/f', fontsize=14)
    ax.grid(True, alpha=0.3)
    
    return fig

def get_simplified_explanation(results):
    """
    Génère une explication simplifiée pour le grand public.
    """
    explanations = []
    
    # 1. Verdict Global Simplifié
    net_score = results["net_score"]
    metrics = results["metrics"]
    
    if net_score >= 30:
        main_summary = "Cette image a de très fortes chances d'avoir été générée par une Intelligence Artificielle."
        tone = "suspect"
    elif net_score >= 15:
        main_summary = "Il y a un doute sur cette image. Certains éléments ne semblent pas naturels."
        tone = "uncertain"
    elif net_score < 15:
        main_summary = "Cette image semble être une photographie authentique."
        tone = "authentic"
        
    # 2. Explications des indices (Traduction du jargon)
    
    # Pente spectrale (Structure des détails)
    slope = metrics['slope']
    if slope > -1.2:
        explanations.append("🔎 **Détails artificiels** : La structure interne de l'image est trop 'parfaite' ou lisse, ce qui est typique des images générées par ordinateur.")
    elif slope < -2.5:
        explanations.append("✅ **Structure naturelle** : Les détails fins de l'image correspondent à ce qu'on attend d'une vraie photo (optique réelle).")
        
    # Corrélation Bruit (Grain)
    corr = metrics['corr_rg']
    if corr > 0.96:
        explanations.append("🤖 **Absence de grain photo** : Le 'bruit' numérique (le petit grain visible quand on zoome) ne ressemble pas à celui créé par un capteur d'appareil photo.")
    elif corr < 0.2:
        explanations.append("⚠️ **Grain incohérent** : La texture de l'image est étrange, peut-être due à une génération artificielle.")
    else:
        explanations.append("✅ **Grain réaliste** : Le grain de l'image est cohérent avec un capteur d'appareil photo standard.")
        
    # ELA (Cohérence de compression)
    ela = metrics['ela_std']
    if ela > 40:
        explanations.append("✅ **Complexité naturelle** : L'image contient une richesse de détails typique d'une vraie scène.")
    elif ela < 8:
        explanations.append("🖌️ **Image trop lisse** : L'image manque de texture naturelle, comme un dessin ou une image de synthèse.")
        
    # Grille JPEG
    jpeg = metrics['jpeg']
    if jpeg > 0.5:
        explanations.append("📷 **Compression photo** : L'image présente les traces normales d'un fichier photo classique (JPEG).")

    return {
        "summary": main_summary,
        "details": explanations,
        "tone": tone
    }

def get_simplified_splicing_explanation(results):
    """
    Génère une explication simplifiée pour la détection de manipulations.
    """
    score = results['global_score']
    explanations = []
    
    if score >= 40:
        summary = "Attention : Cette image semble avoir été truquée ou modifiée."
    elif score >= 25:
        summary = "Doute : Il est possible que certaines parties de l'image aient été retouchées."
    else:
        summary = "L'image semble intègre (pas de modification majeure détectée)."
        
    # Détails
    techniques = results.get('technique_results', {})
    
    # Illumination
    if techniques.get('illumination', {}).get('coherence_score', 0) > 40:
        explanations.append("💡 **Lumière incohérente** : La direction ou l'intensité de la lumière semble changer d'une zone à l'autre, ce qui arrive quand on colle un objet dans une photo.")
        
    # Bruit
    if techniques.get('noise', {}).get('coherence_score', 0) > 40:
        explanations.append("🔎 **Collage suspect** : Le grain de l'image n'est pas le même partout, ce qui suggère que des éléments proviennent de sources différentes.")
        
    # Bordures
    if techniques.get('edges', {}).get('artifact_score', 0) > 30:
        explanations.append("✂️ **Contours anormaux** : Certains objets ont des contours trop nets ou flous, typiques d'un détourage.")
    
    # DCT Spectral (NOUVEAU)
    dct = techniques.get('dct_spectral', {})
    if dct.get('dct_score', 0) > 40:
        explanations.append(dct.get('description_public', "📊 **Fréquences suspectes** : Les détails fins de l'image ne sont pas naturels."))
    
    # Co-occurrence (NOUVEAU)
    cooc = techniques.get('cooccurrence', {})
    if cooc.get('cooccurrence_score', 0) > 40:
        explanations.append(cooc.get('description_public', "🔲 **Transitions anormales** : Les transitions entre pixels adjacents sont anormalement lisses."))
    
    # Coding Cost Gap (NOUVEAU)
    ccg = techniques.get('coding_gap', {})
    if ccg.get('coding_gap_score', 0) > 40:
        explanations.append(ccg.get('description_public', "🧮 **Image surprenante** : L'image diffère statistiquement de ce qu'on attend d'une photo réelle."))
    
    # Accord inter-techniques
    agreement = results.get('technique_agreement', {})
    if agreement.get('agreement_rate', 0) >= 0.5:
        explanations.append(f"🤝 **Convergence forte** : {agreement.get('positive_count', 0)} techniques sur {agreement.get('total', 0)} signalent des anomalies, ce qui renforce la confiance du diagnostic.")

    if not explanations and score >= 25:
        explanations.append("⚠️ Plusieurs petites anomalies mathématiques suggèrent une manipulation.")
        
    return {
        "summary": summary,
        "details": explanations
    }

def analyze_image(image):
    """
    Pipeline principal V7 - CORRIGÉ pour réduire les faux positifs.
    
    Changements clés:
    - Seuils plus tolérants (corrélation 0.95, pente -1.2)
    - Meilleure pondération de la grille JPEG
    - ELA corrigé avec amplification x10
    - Scoring plus équilibré
    """
    # Conversion explicite
    img_rgb = np.array(image.convert('RGB'))
    img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    
    # 1. Calculs des 5 techniques
    corr_rg, corr_rb, corr_gb, noise_maps = get_noise_correlation(img_rgb)
    slope, radial_profile, start, end, intercept = get_spectral_slope(img_gray)
    sat_level = analyze_color_richness(img_rgb)
    jpeg_artifact = detect_jpeg_grid(img_gray)
    ela_img, ela_std, ela_mean, ela_homogeneity = compute_ela(img_rgb)
    entropy_map, entropy_contrast, mean_entropy, entropy_range = compute_local_entropy(img_gray)
    
    # 2. Logique de Décision V7 - CORRIGÉE
    score_fake = 0
    score_real = 0
    reasons = []
    is_scan_suspected = False
    is_heavily_compressed = False
    
    # --- Contexte Scan/Compression ---
    if sat_level < 20:
        is_scan_suspected = True
        reasons.append("ℹ️ **CONTEXTE** : Image N&B ou très désaturée détectée.")
        
    # GRILLE JPEG - Indicateur de compression (mais pas obligatoire pour photo réelle)
    if jpeg_artifact > 1.5:
        is_heavily_compressed = True
        score_real += 30
        reasons.append(f"✅ **Grille JPEG** : Structure 8x8 forte ({jpeg_artifact:.1f}) = Photo compressée.")
    elif jpeg_artifact > 0.5:
        score_real += 15
        reasons.append(f"✅ **Grille JPEG** : Structure légère ({jpeg_artifact:.1f}).")
    elif jpeg_artifact > 0.2:
        # Grille faible mais présente - photo haute qualité
        score_real += 5
        reasons.append(f"➡️ **Grille JPEG** : Structure très légère ({jpeg_artifact:.1f}), photo haute qualité.")
    else:
        # Pas de grille = NEUTRE (pas de pénalité, pourrait être PNG haute qualité)
        reasons.append(f"ℹ️ **Grille JPEG** : Aucune structure ({jpeg_artifact:.1f}), format haute qualité ou PNG.")
        
    # --- Technique 1: Pente Spectrale (SEUILS ASSOUPLIS) ---
    # Ancien: -1.5, Nouveau: -1.2 (beaucoup de photos réelles sont entre -1.5 et -1.2)
    if slope > -1.2:
        if is_scan_suspected or is_heavily_compressed:
            reasons.append(f"⚠️ **Spectre** : Pente plate ({slope:.2f}), mais contexte Scan/JPEG détecté.")
        else:
            score_fake += 25  # Réduit de 35 à 25
            reasons.append(f"🚨 **Spectre** : Pente très plate ({slope:.2f} > -1.2) = Micro-détails artificiels.")
    elif slope > -1.5:
        # Zone grise - ne pas pénaliser fortement
        reasons.append(f"➡️ **Spectre** : Pente légèrement plate ({slope:.2f}), acceptable pour photo accentuée.")
    elif slope < -2.5:
        score_real += 25
        reasons.append(f"✅ **Spectre** : Pente très naturelle ({slope:.2f}) = Optique confirmée.")
    else:
        score_real += 10
        reasons.append(f"✅ **Spectre** : Pente normale ({slope:.2f}).")
            
    # --- Technique 2: Corrélation Bruit (SEUILS ASSOUPLIS) ---
    # Ancien: 0.92, Nouveau: 0.96 (certaines photos réelles ont une corrélation élevée)
    if corr_rg > 0.96:
        if is_scan_suspected or is_heavily_compressed:
            score_real += 5
            reasons.append(f"✅ **Bruit** : Corrélation élevée acceptée (contexte Scan/JPEG) ({corr_rg:.3f}).")
        else:
            score_fake += 30  # Réduit de 40 à 30
            reasons.append(f"🚨 **Bruit** : Corrélation R/G très excessive ({corr_rg:.3f} > 0.96) = Bruit synthétique.")
    elif corr_rg > 0.92:
        # Zone d'avertissement, pas de pénalité forte
        if is_heavily_compressed:
            reasons.append(f"➡️ **Bruit** : Corrélation élevée ({corr_rg:.3f}), normal pour JPEG compressé.")
        else:
            score_fake += 10
            reasons.append(f"⚠️ **Bruit** : Corrélation R/G élevée ({corr_rg:.3f}), à surveiller.")
    elif corr_rg < 0.2:
        score_fake += 15
        reasons.append(f"⚠️ **Bruit** : Corrélation très faible ({corr_rg:.3f}) = Artefact de génération.")
    else:
        score_real += 20  # Augmenté de 15 à 20
        reasons.append(f"✅ **Bruit** : Corrélation R/G normale ({corr_rg:.3f}) = Signature capteur Bayer.")
    
    # --- Technique 3: ELA (SEUILS AJUSTÉS) ---
    # Les images déjà JPEG ont un ELA plus bas, c'est normal
    if is_heavily_compressed:
        # Pour les JPEG, l'ELA bas est NORMAL
        if ela_std > 20:
            score_real += 15
            reasons.append(f"✅ **ELA** : Variation visible malgré compression ({ela_std:.1f}).")
        else:
            reasons.append(f"➡️ **ELA** : Erreur faible ({ela_std:.1f}), normal pour JPEG déjà compressé.")
    else:
        # Pour les autres formats, l'ELA est un indicateur secondaire
        if ela_std < 8:
            # Seulement TRÈS bas = suspect
            score_fake += 10
            reasons.append(f"⚠️ **ELA** : Variation très faible ({ela_std:.1f} < 8).")
        elif ela_std > 40:
            score_real += 20
            reasons.append(f"✅ **ELA** : Variation élevée ({ela_std:.1f}) = Structure complexe.")
        elif ela_std > 15:
            score_real += 10
            reasons.append(f"✅ **ELA** : Variation normale ({ela_std:.1f}).")
        else:
            # Zone 8-15 = neutre
            reasons.append(f"➡️ **ELA** : Variation modérée ({ela_std:.1f}).")
        
    # --- Technique 5: Entropie (SEUILS ASSOUPLIS V8) ---
    # Beaucoup de photos réelles ont un contraste d'entropie modéré
    if entropy_contrast < 0.25:
        score_fake += 10  # Seulement si TRÈS bas
        reasons.append(f"⚠️ **Entropie** : Contraste très faible ({entropy_contrast:.2f}).")
    elif entropy_contrast < 0.4:
        # Zone neutre - pas de pénalité
        score_real += 5  # Petit bonus pour ne pas pénaliser
        reasons.append(f"➡️ **Entropie** : Contraste modéré ({entropy_contrast:.2f}).")
    elif entropy_contrast > 1.5:
        score_real += 25
        reasons.append(f"✅ **Entropie** : Contraste élevé ({entropy_contrast:.2f}) = Texture riche.")
    else:
        score_real += 15  # Augmenté de 10 à 15
        reasons.append(f"✅ **Entropie** : Contraste normal ({entropy_contrast:.2f}).")
    
    # 3. Score Final et Verdict (CALCUL CORRIGÉ)
    net_score = score_fake - score_real
    
    # Normalisation du score de confiance
    # Net score peut aller de -100 à +100 environ
    confidence = min(100, max(0, 50 + net_score))
    
    # Verdict avec seuils plus stricts pour déclarer "IA"
    if net_score >= 50:
        verdict = "🤖 IA GÉNÉRATIVE"
        color = "error"
    elif net_score >= 30:
        verdict = "⚠️ PROBABLEMENT IA"
        color = "warning"
    elif net_score >= 15:
        verdict = "❓ INCERTAIN"
        color = "warning"
    elif is_scan_suspected:
        verdict = "📄 AUTHENTIQUE (SCAN/RETOUCHÉ)"
        color = "info"
    else:
        # Net score < 15 = AUTHENTIQUE
        verdict = "📷 AUTHENTIQUE (PHOTO)"
        color = "success"
        
    return {
        "verdict": verdict,
        "color": color,
        "confidence": confidence,
        "score_fake": score_fake,
        "score_real": score_real,
        "net_score": net_score,
        "metrics": {
            "corr_rg": corr_rg,
            "corr_rb": corr_rb,
            "corr_gb": corr_gb,
            "slope": slope,
            "sat": sat_level,
            "jpeg": jpeg_artifact,
            "ela_std": ela_std,
            "ela_mean": ela_mean,
            "ela_homogeneity": ela_homogeneity,
            "entropy_contrast": entropy_contrast,
            "mean_entropy": mean_entropy,
            "entropy_range": entropy_range
        },
        "reasons": reasons,
        "images": {
            "rgb": img_rgb,
            "gray": img_gray,
            "ela": ela_img,
            "entropy_map": entropy_map,
            "noise_r": noise_maps[0],
            "noise_g": noise_maps[1]
        },
        "spectral": {
            "radial_profile": radial_profile,
            "start": start,
            "end": end,
            "intercept": intercept
        }
    }

# --- INTERFACE STREAMLIT V8 ---

st.title("🕵️‍♂️ ForensicAI : Détecteur d'Images V8")
st.markdown("""
Cette application analyse les **signatures mathématiques invisibles** pour distinguer 
les vraies photos des images générées par IA et détecter les **manipulations partielles**.

**V8** : Détection de splicing (collage IA/réel) + Recherche inversée d'images.
""")

# Sidebar pour les explications
with st.sidebar:
    st.header("🔬 Configuration")
    
    # Choix du mode d'affichage
    display_mode = st.radio(
        "Niveau d'explications :",
        ["Grand Public 🟢", "Expert 🔬"],
        help="Le mode 'Grand Public' simplifie le jargon technique."
    )
    
    st.markdown("---")
    
    # Configuration API pour recherche inversée
    with st.expander("🔍 Recherche Inversée", expanded=False):
        st.markdown("""
        Pour activer la recherche inversée d'images, vous avez besoin d'une clé API SerpApi.
        
        [Obtenir une clé gratuite](https://serpapi.com) (100 recherches/mois)
        """)
        
        # Clé par défaut (configurée dans le code) ou depuis l'input
        default_key = '008814989595dca7e4679339c11506d93a3660eb67242b495428d6a1e2272362'
        serpapi_key_input = st.text_input(
            "Clé API SerpApi (optionnel)",
            type="password",
            value='',
            help="Laissez vide pour utiliser la clé par défaut"
        )
        
        # Utiliser l'input si fourni, sinon la clé par défaut
        if serpapi_key_input:
            st.session_state['serpapi_key'] = serpapi_key_input
            st.success("✅ Clé personnalisée configurée")
        else:
            st.session_state['serpapi_key'] = default_key
            st.success("✅ Clé API par défaut active")
    
    st.markdown("---")
    st.header("📖 Techniques d'Analyse")
    
    with st.expander("🔬 V7 - Détection IA", expanded=False):
        st.markdown("""
        **5 techniques forensiques :**
        1. 📈 Pente Spectrale (FFT)
        2. 🎨 Corrélation Bruit R/G
        3. 💾 Analyse ELA
        4. 📐 Grille JPEG 8x8
        5. 📊 Entropie Locale
        """)
    
    with st.expander("🔀 V8 - Détection Manipulation", expanded=False):
        st.markdown("""
        **7 nouvelles techniques :**
        1. 💡 Illumination Régionale
        2. 💾 ELA Zonal
        3. 🔊 Cohérence du Bruit
        4. ✂️ Bordures Artificielles
        5. 🧵 Cohérence Texture
        6. 👻 Fantômes JPEG
        7. 📋 Copy-Move
        """)
    
    st.markdown("---")
    st.markdown("**Version 8.0** - Splicing Detection")
    
    if not V8_AVAILABLE:
        st.error(f"⚠️ Module V8 non disponible: {V8_ERROR}")

# Upload
uploaded_file = st.file_uploader(
    "Choisissez une image (JPG, PNG, WebP)...", 
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    
    # Tabs principaux
    if V8_AVAILABLE:
        tab_main, tab_splicing, tab_reverse = st.tabs([
            "🔬 Analyse Forensique V7",
            "🔀 Détection Manipulation",
            "🔍 Recherche Inversée"
        ])
    else:
        tab_main = st.container()
        tab_splicing = None
        tab_reverse = None
    
    # ==================== TAB 1: ANALYSE V7 ====================
    with tab_main:
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.image(image, caption="Image analysée", use_container_width=True)
            
        with col2:
            if st.button("🚀 Lancer l'Analyse Forensique V7", type="primary", use_container_width=True, key="analyze_v7"):
                with st.spinner("Calcul des 5 signatures mathématiques..."):
                    results = analyze_image(image)
                    st.session_state['results_v7'] = results
                    
                    if display_mode == "Grand Public 🟢":
                        # === AFFICHAGE SIMPLIFIÉ ===
                        simple_analysis = get_simplified_explanation(results)
                        
                        st.markdown(f"### 💡 Conclusion")
                        if simple_analysis['tone'] == 'suspect':
                            st.error(simple_analysis['summary'])
                        elif simple_analysis['tone'] == 'uncertain':
                            st.warning(simple_analysis['summary'])
                        else:
                            st.success(simple_analysis['summary'])
                            
                        st.markdown("#### 🕵️ Ce que nous avons observé :")
                        for explanation in simple_analysis['details']:
                            st.markdown(f"- {explanation}")
                            
                        with st.expander("Voir les données techniques (Pour les curieux)"):
                             # Afficher quand même les métriques clés en petit
                             c1, c2, c3 = st.columns(3)
                             c1.metric("Score IA", f"{results['confidence']}%")
                             c2.metric("Cohérence", "Faible" if simple_analysis['tone'] == 'suspect' else "Bonne")
                             c3.metric("Type", "Synthétique" if results['score_fake'] > results['score_real'] else "Photo")

                    else:
                        # === AFFICHAGE EXPERT (ORIGINAL) ===
                        # Verdict Principal
                        if results["color"] == "error":
                            st.error(f"## {results['verdict']}")
                        elif results["color"] == "warning":
                            st.warning(f"## {results['verdict']}")
                        elif results["color"] == "info":
                            st.info(f"## {results['verdict']}")
                        else:
                            st.success(f"## {results['verdict']}")
                        
                        # Scores détaillés
                        st.caption(f"Score Fake: {results['score_fake']} | Score Real: {results['score_real']} | Net: {results['net_score']}")
                        
                        # Barre de confiance
                        st.progress(results["confidence"] / 100)
                        st.caption(f"Score de suspicion IA : {results['confidence']}%")
                        
                        # Métriques Clés
                        st.markdown("### 📊 Métriques Clés")
                        m = results["metrics"]
                        
                        c1, c2, c3 = st.columns(3)
                        c1.metric(
                            "Corrélation R/G", 
                            f"{m['corr_rg']:.3f}", 
                            delta="Suspect" if m['corr_rg'] > 0.96 else ("Élevé" if m['corr_rg'] > 0.92 else "Normal"),
                            delta_color="inverse" if m['corr_rg'] > 0.92 else "normal"
                        )
                        c2.metric(
                            "Pente Spectrale", 
                            f"{m['slope']:.2f}", 
                            delta="Suspect" if m['slope'] > -1.2 else ("Limite" if m['slope'] > -1.5 else "Normal"),
                            delta_color="inverse" if m['slope'] > -1.5 else "normal"
                        )
                        c3.metric(
                            "Contraste Entropie", 
                            f"{m['entropy_contrast']:.2f}", 
                            delta="Suspect" if m['entropy_contrast'] < 0.3 else ("Modéré" if m['entropy_contrast'] < 0.6 else "Normal"),
                            delta_color="inverse" if m['entropy_contrast'] < 0.6 else "normal"
                        )
                        
                        c4, c5, c6 = st.columns(3)
                        c4.metric("ELA Std", f"{m['ela_std']:.1f}", help="Dépend du format source")
                        c5.metric("Grille JPEG", f"{m['jpeg']:.1f}", help="> 1.5 = Photo réelle")
                        c6.metric("Saturation", f"{m['sat']:.1f}", help="< 20 = N&B/Scan")

        
        # Section des preuves détaillées V7
        if st.session_state.get('results_v7'):
            results = st.session_state['results_v7']
            
            st.markdown("---")
            
            # Rapport d'expertise
            st.subheader("📝 Rapport d'Expertise V7")
            for reason in results.get("reasons", []):
                st.markdown(reason)
            
            # Visualisations
            st.markdown("---")
            st.subheader("🔬 Preuves Visuelles")
            
            tab1, tab2, tab3, tab4 = st.tabs([
                "📈 Spectre FFT", 
                "🎨 Analyse ELA", 
                "📊 Carte Entropie",
                "🔍 Structure Bruit"
            ])
            
            with tab1:
                fig = plot_spectral_analysis(
                    results["images"]["gray"],
                    results["metrics"]["slope"],
                    results["spectral"]["radial_profile"],
                    results["spectral"]["start"],
                    results["spectral"]["end"],
                    results["spectral"]["intercept"]
                )
                st.pyplot(fig)
                st.caption("Une pente < -1.5 indique une décroissance naturelle (photo réelle).")
            
            with tab2:
                fig, ax = plt.subplots(figsize=(10, 5))
                ax.imshow(results["images"]["ela"])
                ax.set_title(f"Error Level Analysis (ELA) - Std: {results['metrics']['ela_std']:.1f}")
                ax.axis('off')
                st.pyplot(fig)
                st.caption("Un ELA uniforme sur une image PNG peut indiquer une IA. Sur JPEG, c'est normal.")
            
            with tab3:
                fig, ax = plt.subplots(figsize=(10, 5))
                im = ax.imshow(results["images"]["entropy_map"], cmap='viridis')
                ax.set_title(f"Carte d'Entropie Locale - Contraste: {results['metrics']['entropy_contrast']:.2f}")
                ax.axis('off')
                plt.colorbar(im, ax=ax, label='Entropie')
                st.pyplot(fig)
                st.caption("Des zones très différenciées (bleu/jaune) indiquent une photo réelle.")
            
            with tab4:
                fig, axes = plt.subplots(1, 2, figsize=(12, 4))
                
                noise = cv2.absdiff(
                    results["images"]["rgb"], 
                    cv2.GaussianBlur(results["images"]["rgb"], (3,3), 0)
                )
                noise = cv2.normalize(noise, None, 0, 255, cv2.NORM_MINMAX)
                
                axes[0].imshow(noise)
                axes[0].set_title("Bruit Résiduel RGB")
                axes[0].axis('off')
                
                # Différence R-G
                diff_rg = cv2.absdiff(
                    results["images"]["noise_r"].astype(np.uint8),
                    results["images"]["noise_g"].astype(np.uint8)
                )
                diff_rg = cv2.normalize(diff_rg, None, 0, 255, cv2.NORM_MINMAX)
                axes[1].imshow(diff_rg, cmap='hot')
                axes[1].set_title(f"Différence Bruit R-G (Corr: {results['metrics']['corr_rg']:.3f})")
                axes[1].axis('off')
                
                if display_mode == "Grand Public 🟢":
                    # Pour le mode simple, on n'affiche pas les graphes complexes par défaut, sauf demande
                    pass
                else:
                    st.pyplot(fig)
                    st.caption("Si le bruit est identique sur R et G (image noire), c'est suspect.")

    
    # ==================== TAB 2: DÉTECTION MANIPULATION V8 ====================
    if V8_AVAILABLE and tab_splicing is not None:
        with tab_splicing:
            st.subheader("🔀 Détection de Manipulation / Splicing")
            st.markdown("""
            Cette analyse détecte les images **partiellement générées** :
            - Photo réelle + objet généré par IA
            - Photo réelle + autre image collée
            - Zones clonées (copy-move)
            """)
            
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.image(image, caption="Image à analyser", use_container_width=True)
            
            with col2:
                if st.button("🔀 Analyser les Manipulations", type="primary", use_container_width=True, key="analyze_splicing"):
                    with st.spinner("Analyse des 7 techniques de détection de manipulation..."):
                        splicing_results = analyze_splicing(image)
                        st.session_state['splicing_results'] = splicing_results
                        
                        # Verdict
                        if splicing_results["color"] == "error":
                            st.error(f"## {splicing_results['verdict']}")
                        elif splicing_results["color"] == "warning":
                            st.warning(f"## {splicing_results['verdict']}")
                        else:
                            st.success(f"## {splicing_results['verdict']}")
                        
                        # Score global
                        st.metric(
                            "Score de Manipulation",
                            f"{splicing_results['global_score']:.1f}%",
                            help="0% = Image cohérente, 100% = Manipulation certaine"
                        )
                        st.progress(splicing_results['global_score'] / 100)
            
            # Résultats détaillés
            if st.session_state.get('splicing_results'):
                splicing_results = st.session_state['splicing_results']
                
                st.markdown("---")
                
                # Carte de chaleur
                st.subheader("🗺️ Carte des Zones Suspectes")
                
                col1, col2 = st.columns([1, 1])
                
                with col1:
                    # Heatmap overlay
                    overlay = create_heatmap_overlay(
                        splicing_results['image_rgb'],
                        splicing_results['combined_heatmap'],
                        alpha=0.4
                    )
                    st.image(overlay, caption="Zones suspectes (rouge = suspect)", use_container_width=True)
                
                with col2:
                    # Grid visualization
                    fig = create_region_grid_visualization(
                        splicing_results['image_rgb'],
                        splicing_results['combined_heatmap']
                    )
                    st.pyplot(fig)
                
                st.markdown("---")
                
                # Scores par technique
                st.subheader("📊 Scores par Technique")
                
                technique_results = splicing_results.get('technique_results', {})
                
                # Ligne 1: 4 techniques principales
                cols = st.columns(4)
                
                score_mapping = {
                    'illumination': ('💡 Illumination', 'coherence_score'),
                    'ela_zonal': ('💾 ELA Zonal', 'inconsistency_score'),
                    'noise': ('🔊 Bruit', 'coherence_score'),
                    'texture': ('🧵 Texture', 'coherence_score'),
                }
                
                for i, (key, (name, score_key)) in enumerate(score_mapping.items()):
                    if key in technique_results:
                        score = technique_results[key].get(score_key, 0)
                        with cols[i % 4]:
                            delta_text = "OK" if score < 25 else ("Suspect" if score < 50 else "Alerte")
                            st.metric(name, f"{score:.1f}", delta=delta_text, delta_color="inverse" if score > 30 else "normal")
                
                # Ligne 2: 3 techniques classiques
                cols2 = st.columns(3)
                score_mapping2 = {
                    'edges': ('✂️ Bordures', 'artifact_score'),
                    'jpeg_ghosts': ('👻 JPEG Ghost', 'ghost_score'),
                    'copy_move': ('📋 Copy-Move', 'copy_move_score'),
                }
                
                for i, (key, (name, score_key)) in enumerate(score_mapping2.items()):
                    if key in technique_results:
                        score = technique_results[key].get(score_key, 0)
                        with cols2[i % 3]:
                            delta_text = "OK" if score < 25 else ("Suspect" if score < 50 else "Alerte")
                            st.metric(name, f"{score:.1f}", delta=delta_text, delta_color="inverse" if score > 30 else "normal")
                
                # Ligne 3: 3 nouvelles techniques avancées (V9)
                st.markdown("#### 🔬 Techniques Avancées (V9)")
                cols3 = st.columns(3)
                score_mapping3 = {
                    'dct_spectral': ('📊 DCT Spectral', 'dct_score'),
                    'cooccurrence': ('🔲 Co-occurrence', 'cooccurrence_score'),
                    'coding_gap': ('🧮 Coût Codage (ZED)', 'coding_gap_score'),
                }
                
                for i, (key, (name, score_key)) in enumerate(score_mapping3.items()):
                    if key in technique_results:
                        score = technique_results[key].get(score_key, 0)
                        with cols3[i % 3]:
                            delta_text = "OK" if score < 25 else ("Suspect" if score < 50 else "Alerte")
                            st.metric(name, f"{score:.1f}", delta=delta_text, delta_color="inverse" if score > 30 else "normal")
                            # Afficher la description selon le niveau
                            if display_mode == "Grand Public 🟢":
                                desc_key = 'description_public'
                            else:
                                desc_key = 'description_expert'
                            desc = technique_results[key].get(desc_key, '')
                            if desc:
                                st.caption(desc)
                
                # Accord inter-techniques
                agreement = splicing_results.get('technique_agreement', {})
                if agreement:
                    ag_rate = agreement.get('agreement_rate', 0)
                    ag_count = agreement.get('positive_count', 0)
                    ag_total = agreement.get('total', 0)
                    ag_level = agreement.get('level', 'N/A')
                    
                    if ag_rate >= 0.3:
                        st.info(f"🤝 **Accord inter-techniques** : {ag_count}/{ag_total} techniques signalent des anomalies — Convergence: **{ag_level}** ({ag_rate*100:.0f}%)")
                    else:
                        st.success(f"🤝 **Accord inter-techniques** : Seulement {ag_count}/{ag_total} techniques signalent des anomalies — Convergence: **{ag_level}**")
                
                st.markdown("---")
                
                # Régions suspectes
                suspect_regions = splicing_results.get('suspect_regions', [])
                if suspect_regions:
                    st.subheader(f"⚠️ Régions Suspectes Détectées ({len(suspect_regions)})")
                    
                    for i, region in enumerate(suspect_regions[:10], 1):
                        technique = region.get('technique', 'Inconnu')
                        reason = region.get('reason', 'Non spécifié')
                        z_score = region.get('z_score', 0)
                        
                        with st.expander(f"Région {i}: {technique}", expanded=False):
                            st.markdown(f"**Raison**: {reason}")
                            st.markdown(f"**Score Z**: {z_score:.2f}")
                            if 'bounds' in region:
                                st.markdown(f"**Position**: {region['bounds']}")
                else:
                    st.success("✅ Aucune région suspecte détectée")
                
                # Rapport complet
                st.markdown("---")
                
                if display_mode == "Grand Public 🟢":
                    simple_splicing = get_simplified_splicing_explanation(splicing_results)
                    st.markdown("### 💡 Analyse Simplifiée")
                    if splicing_results['global_score'] >= 40:
                         st.error(simple_splicing['summary'])
                    else:
                         st.info(simple_splicing['summary'])
                         
                    for detail in simple_splicing['details']:
                        st.markdown(f"- {detail}")
                        
                with st.expander("📄 Rapport Visuel Complet & Technique", expanded=(display_mode == "Expert 🔬")):
                    fig = create_manipulation_report_figure(splicing_results)
                    st.pyplot(fig)

    
    # ==================== TAB 3: RECHERCHE INVERSÉE ====================
    if V8_AVAILABLE and tab_reverse is not None:
        with tab_reverse:
            st.subheader("🔍 Recherche Inversée d'Images")
            st.markdown("""
            Vérifiez si cette image existe déjà sur Internet pour :
            - Trouver la source originale
            - Détecter si l'image a été modifiée
            - Vérifier son authenticité
            """)
            
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.image(image, caption="Image à rechercher", use_container_width=True)
            
            with col2:
                # Récupérer la clé API depuis session_state ou utiliser la clé par défaut
                api_key = st.session_state.get('serpapi_key', '008814989595dca7e4679339c11506d93a3660eb67242b495428d6a1e2272362')
                
                st.info(f"🔑 Clé API: {'Configurée' if api_key else 'Non configurée'}")
                
                if st.button("🔍 Rechercher sur le Web", type="primary", use_container_width=True, key="reverse_search"):
                    with st.spinner("Recherche en cours sur Google Images..."):
                        search_results = reverse_image_search(image, api_key)
                        st.session_state['search_results'] = search_results
                
                # Afficher les résultats
                if st.session_state.get('search_results'):
                    search_results = st.session_state['search_results']
                    
                    if search_results.get('success'):
                        if search_results.get('found_online'):
                            st.error("## 🔴 Image trouvée en ligne!")
                            
                            # Correspondances exactes
                            exact = search_results.get('exact_matches', [])
                            if exact:
                                st.markdown("### 📌 Correspondances exactes")
                                for match in exact[:3]:
                                    st.markdown(f"- [{match.get('source', 'Source')}]({match.get('link', '#')})")
                            
                            # Images similaires
                            similar = search_results.get('similar_images', [])
                            if similar:
                                st.markdown("### 🔗 Images similaires")
                                for img in similar[:5]:
                                    st.markdown(f"- {img.get('title', 'Sans titre')} - [{img.get('source', 'Source')}]({img.get('link', '#')})")
                            
                            # Lien vers Google
                            if search_results.get('search_url'):
                                st.markdown(f"[🔗 Voir tous les résultats sur Google]({search_results['search_url']})")
                        else:
                            st.success("## ✅ Aucune correspondance trouvée")
                            st.markdown("Cette image ne semble pas exister ailleurs sur le web.")
                    else:
                        st.error(f"❌ Erreur: {search_results.get('error', 'Erreur inconnue')}")
            
            # Section d'aide
            st.markdown("---")
            with st.expander("ℹ️ Comment interpréter les résultats ?", expanded=False):
                st.markdown("""
                **🔴 Image trouvée en ligne:**
                - L'image ou une version très similaire existe déjà sur Internet
                - Vérifiez les sources pour trouver l'original
                - Comparez les dates de publication
                
                **✅ Aucune correspondance:**
                - L'image n'a pas été trouvée sur les moteurs de recherche
                - Cela ne garantit pas qu'elle est authentique
                - Elle pourrait être nouvelle ou non indexée
                
                **💡 Conseils:**
                - Combinez avec l'analyse V7 et la détection de manipulation
                - Vérifiez les métadonnées EXIF de l'image
                - Recherchez sur plusieurs moteurs (Google, TinEye, Yandex)
                """)