"""
ForensicAI V8 - Module de Recherche Inversée d'Images
=====================================================

Ce module intègre la recherche inversée d'images via SerpApi 
et d'autres méthodes.
"""

import os
import requests
import base64
from PIL import Image
from io import BytesIO
from typing import Dict, List, Optional
import numpy as np
from skimage.metrics import structural_similarity as ssim
import cv2


def _image_to_base64(image: Image.Image, max_size: int = 800) -> str:
    """
    Convertit une image PIL en base64 pour l'upload.
    
    Args:
        image: Image PIL
        max_size: Taille maximale (redimensionne si nécessaire)
    
    Returns:
        String base64 de l'image
    """
    # Redimensionner si nécessaire
    if max(image.size) > max_size:
        ratio = max_size / max(image.size)
        new_size = (int(image.size[0] * ratio), int(image.size[1] * ratio))
        image = image.resize(new_size, Image.Resampling.LANCZOS)
    
    # Convertir en JPEG base64
    buffer = BytesIO()
    image.convert('RGB').save(buffer, format='JPEG', quality=85)
    buffer.seek(0)
    
    return base64.b64encode(buffer.read()).decode('utf-8')


def reverse_image_search(image: Image.Image, api_key: Optional[str] = None) -> Dict:
    """
    Effectue une recherche inversée d'images via SerpApi.
    
    Args:
        image: Image PIL à rechercher
        api_key: Clé API SerpApi (optionnel, utilise env var sinon)
    
    Returns:
        Dict avec résultats de recherche:
        {
            "success": bool,
            "found_online": bool,
            "exact_matches": list,
            "similar_images": list,
            "sources": list,
            "search_url": str | None,
            "error": str | None
        }
    """
    # Récupérer la clé API
    if api_key is None:
        api_key = os.environ.get('SERPAPI_KEY', '008814989595dca7e4679339c11506d93a3660eb67242b495428d6a1e2272362')
    
    if not api_key:
        return {
            "success": False,
            "found_online": False,
            "exact_matches": [],
            "similar_images": [],
            "sources": [],
            "search_url": None,
            "error": "Clé API SerpApi non configurée. Ajoutez SERPAPI_KEY dans les variables d'environnement."
        }
    
    try:
        # Convertir l'image en base64
        img_base64 = _image_to_base64(image)
        
        # Upload vers un service temporaire (imgbb comme exemple)
        # Note: En production, utiliser un service plus robuste
        upload_url = upload_image_temp(image)
        
        if not upload_url:
            return {
                "success": False,
                "found_online": False,
                "exact_matches": [],
                "similar_images": [],
                "sources": [],
                "search_url": None,
                "error": "Impossible d'uploader l'image temporairement"
            }
        
        # Appel SerpApi Google Reverse Image
        params = {
            "engine": "google_reverse_image",
            "image_url": upload_url,
            "api_key": api_key
        }
        
        response = requests.get("https://serpapi.com/search", params=params, timeout=1200)
        
        if response.status_code != 200:
            return {
                "success": False,
                "found_online": False,
                "exact_matches": [],
                "similar_images": [],
                "sources": [],
                "search_url": None,
                "error": f"Erreur API: {response.status_code}"
            }
        
        data = response.json()
        
        # Parser les résultats
        exact_matches = []
        similar_images = []
        sources = []
        
        # Images correspondantes
        if "image_results" in data:
            for result in data["image_results"][:10]:
                similar_images.append({
                    "title": result.get("title", ""),
                    "link": result.get("link", ""),
                    "source": result.get("source", ""),
                    "thumbnail": result.get("thumbnail", "")
                })
        
        # Sources textuelles
        if "inline_images" in data:
            for img in data["inline_images"][:5]:
                exact_matches.append({
                    "source": img.get("source", ""),
                    "link": img.get("link", ""),
                    "original": img.get("original", "")
                })
        
        # Informations de recherche
        if "search_metadata" in data:
            search_url = data["search_metadata"].get("google_url", "")
        else:
            search_url = None
        
        found_online = len(exact_matches) > 0 or len(similar_images) > 0
        
        return {
            "success": True,
            "found_online": found_online,
            "exact_matches": exact_matches,
            "similar_images": similar_images,
            "sources": sources,
            "search_url": search_url,
            "error": None
        }
        
    except requests.exceptions.Timeout:
        return {
            "success": False,
            "found_online": False,
            "exact_matches": [],
            "similar_images": [],
            "sources": [],
            "search_url": None,
            "error": "Timeout lors de la recherche"
        }
    except Exception as e:
        return {
            "success": False,
            "found_online": False,
            "exact_matches": [],
            "similar_images": [],
            "sources": [],
            "search_url": None,
            "error": str(e)
        }


def upload_image_temp(image: Image.Image) -> Optional[str]:
    """
    Upload temporaire de l'image pour la recherche inversée.
    Utilise imgbb.com comme service gratuit.
    
    Args:
        image: Image PIL
    
    Returns:
        URL de l'image uploadée ou None si échec
    """
    try:
        # Convertir en base64
        buffer = BytesIO()
        image.convert('RGB').save(buffer, format='JPEG', quality=85)
        buffer.seek(0)
        img_base64 = base64.b64encode(buffer.read()).decode('utf-8')
        
        # API imgbb (clé gratuite publique pour les tests)
        # Note: En production, obtenir une vraie clé sur imgbb.com
        imgbb_key = os.environ.get('IMGBB_KEY', '5726f1b3fa7d59d218ae90b7e876789e')
        
        if not imgbb_key:
            # Mode dégradé: retourner None
            return None
        
        response = requests.post(
            "https://api.imgbb.com/1/upload",
            data={
                "key": imgbb_key,
                "image": img_base64,
                "expiration": 600  # 10 minutes
            },
            timeout=15
        )
        
        if response.status_code == 200:
            data = response.json()
            if data.get("success"):
                return data["data"]["url"]
        
        return None
        
    except Exception:
        return None


def reverse_search_google_lens(image: Image.Image) -> Dict:
    """
    Recherche inversée alternative via scraping Google Lens.
    
    Note: Cette méthode est moins fiable et peut être bloquée.
    Utilisée comme fallback si SerpApi n'est pas disponible.
    
    Args:
        image: Image PIL
    
    Returns:
        Dict avec résultats basiques
    """
    # Cette fonction nécessiterait du scraping ou Selenium
    # Pour l'instant, retourne un placeholder
    return {
        "success": False,
        "found_online": False,
        "message": "Recherche Google Lens non implémentée. Utilisez SerpApi.",
        "exact_matches": [],
        "similar_images": []
    }


def compare_with_online_source(original: Image.Image, online_url: str) -> Dict:
    """
    Compare l'image uploadée avec une source trouvée en ligne.
    
    Args:
        original: Image PIL originale
        online_url: URL de l'image à comparer
    
    Returns:
        Dict avec score de similitude et analyse
    """
    try:
        # Télécharger l'image en ligne
        response = requests.get(online_url, timeout=30)
        if response.status_code != 200:
            return {
                "success": False,
                "similarity": 0,
                "error": "Impossible de télécharger l'image"
            }
        
        online_image = Image.open(BytesIO(response.content))
        
        # Redimensionner aux mêmes dimensions
        size = (256, 256)
        original_resized = original.convert('RGB').resize(size, Image.Resampling.LANCZOS)
        online_resized = online_image.convert('RGB').resize(size, Image.Resampling.LANCZOS)
        
        # Conversion en numpy
        original_np = np.array(original_resized)
        online_np = np.array(online_resized)
        
        # Conversion en niveaux de gris pour SSIM
        original_gray = cv2.cvtColor(original_np, cv2.COLOR_RGB2GRAY)
        online_gray = cv2.cvtColor(online_np, cv2.COLOR_RGB2GRAY)
        
        # Calcul SSIM
        similarity_score, _ = ssim(original_gray, online_gray, full=True)
        similarity_percentage = similarity_score * 100
        
        # Différence de pixels
        diff = cv2.absdiff(original_np, online_np)
        diff_score = 100 - (np.mean(diff) / 255 * 100)
        
        # Score combiné
        combined_score = (similarity_percentage * 0.7 + diff_score * 0.3)
        
        # Verdict
        if combined_score > 95:
            verdict = "Image identique"
        elif combined_score > 80:
            verdict = "Très similaire (même source probable)"
        elif combined_score > 60:
            verdict = "Similaire (modification possible)"
        else:
            verdict = "Images différentes"
        
        return {
            "success": True,
            "similarity": combined_score,
            "ssim_score": similarity_percentage,
            "pixel_diff_score": diff_score,
            "verdict": verdict,
            "error": None
        }
        
    except Exception as e:
        return {
            "success": False,
            "similarity": 0,
            "error": str(e)
        }


def generate_search_report(results: Dict) -> str:
    """
    Génère un rapport textuel des résultats de recherche.
    
    Args:
        results: Résultats de reverse_image_search
    
    Returns:
        Rapport formaté en markdown
    """
    if not results["success"]:
        return f"❌ **Recherche échouée**: {results.get('error', 'Erreur inconnue')}"
    
    report = []
    
    if results["found_online"]:
        report.append("## 🔍 Image trouvée en ligne!\n")
        
        if results["exact_matches"]:
            report.append("### Correspondances exactes:")
            for i, match in enumerate(results["exact_matches"][:3], 1):
                report.append(f"{i}. [{match.get('source', 'Source inconnue')}]({match.get('link', '#')})")
        
        if results["similar_images"]:
            report.append("\n### Images similaires:")
            for i, img in enumerate(results["similar_images"][:5], 1):
                report.append(f"{i}. {img.get('title', 'Sans titre')} - {img.get('source', '')}")
        
        if results["search_url"]:
            report.append(f"\n[🔗 Voir tous les résultats sur Google]({results['search_url']})")
    else:
        report.append("## ✅ Aucune correspondance trouvée\n")
        report.append("Cette image ne semble pas exister ailleurs sur le web.")
    
    return "\n".join(report)
