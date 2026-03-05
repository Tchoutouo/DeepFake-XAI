"""
Test rapide du pipeline V9 - Techniques avancées
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PIL import Image
import numpy as np
import time

def test_advanced_techniques():
    """Test les 3 nouvelles techniques sur une image de test."""
    from utils.advanced_forensics import analyze_dct_spectral, analyze_cooccurrence, analyze_coding_cost_gap, compute_technique_agreement
    
    # Charger une image de test
    test_dir = os.path.join(os.path.dirname(__file__), 'test', 'FAKE')
    test_files = [f for f in os.listdir(test_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    if not test_files:
        print("ERREUR: Aucune image de test trouvée dans test/FAKE/")
        return False
    
    # Tester sur les 5 premières images
    num_test = min(5, len(test_files))
    print(f"=== Test du pipeline V9 sur {num_test} images FAKE ===\n")
    
    all_ok = True
    for idx, fname in enumerate(test_files[:num_test]):
        fpath = os.path.join(test_dir, fname)
        print(f"--- Image {idx+1}/{num_test}: {fname} ---")
        
        try:
            img = Image.open(fpath).convert('RGB')
            img_rgb = np.array(img)
            
            # Test 1: DCT Spectral
            t0 = time.time()
            dct_result = analyze_dct_spectral(img_rgb)
            t_dct = time.time() - t0
            assert 'dct_score' in dct_result, "Clé 'dct_score' manquante"
            assert 0 <= dct_result['dct_score'] <= 100, f"Score DCT hors bornes: {dct_result['dct_score']}"
            print(f"  [OK] DCT Spectral: score={dct_result['dct_score']:.1f} ({t_dct:.2f}s)")
            
            # Test 2: Co-occurrence
            t0 = time.time()
            cooc_result = analyze_cooccurrence(img_rgb)
            t_cooc = time.time() - t0
            assert 'cooccurrence_score' in cooc_result, "Clé 'cooccurrence_score' manquante"
            assert 0 <= cooc_result['cooccurrence_score'] <= 100, f"Score co-occ hors bornes: {cooc_result['cooccurrence_score']}"
            print(f"  [OK] Co-occurrence: score={cooc_result['cooccurrence_score']:.1f} ({t_cooc:.2f}s)")
            
            # Test 3: Coding Cost Gap
            t0 = time.time()
            ccg_result = analyze_coding_cost_gap(img_rgb)
            t_ccg = time.time() - t0
            assert 'coding_gap_score' in ccg_result, "Clé 'coding_gap_score' manquante"
            assert 0 <= ccg_result['coding_gap_score'] <= 100, f"Score CCG hors bornes: {ccg_result['coding_gap_score']}"
            print(f"  [OK] Coding Cost Gap: score={ccg_result['coding_gap_score']:.1f} ({t_ccg:.2f}s)")
            
            # Test: Accord
            scores = [dct_result['dct_score'], cooc_result['cooccurrence_score'], ccg_result['coding_gap_score']]
            agreement = compute_technique_agreement(scores)
            print(f"  [OK] Accord: {agreement['positive_count']}/{agreement['total']} ({agreement['level']})")
            
            # Test descriptions
            for key in ['description_public', 'description_expert']:
                assert key in dct_result, f"Clé '{key}' manquante dans DCT"
                assert key in cooc_result, f"Clé '{key}' manquante dans co-occurrence"
                assert key in ccg_result, f"Clé '{key}' manquante dans CCG"
            print(f"  [OK] Descriptions public/expert présentes")
            
            print(f"  Temps total nouvelles techniques: {t_dct+t_cooc+t_ccg:.2f}s\n")
            
        except Exception as e:
            print(f"  [ERREUR] {e}")
            all_ok = False
    
    # Test pipeline complet V8+V9
    print("=== Test pipeline complet (analyze_splicing) ===")
    try:
        from utils.splicing_detection import analyze_splicing
        fpath = os.path.join(test_dir, test_files[0])
        img = Image.open(fpath)
        
        t0 = time.time()
        result = analyze_splicing(img)
        t_total = time.time() - t0
        
        assert 'global_score' in result
        assert 'technique_results' in result
        assert 'technique_agreement' in result
        assert 'dct_spectral' in result['technique_results']
        assert 'cooccurrence' in result['technique_results']
        assert 'coding_gap' in result['technique_results']
        
        print(f"  [OK] Pipeline complet: score global={result['global_score']:.1f}, verdict={result['verdict']}")
        print(f"  [OK] 10 techniques exécutées en {t_total:.2f}s")
        print(f"  [OK] Accord: {result['technique_agreement']['level']}")
        
    except Exception as e:
        print(f"  [ERREUR] Pipeline complet: {e}")
        import traceback
        traceback.print_exc()
        all_ok = False
    
    print(f"\n{'='*50}")
    print(f"RÉSULTAT: {'TOUS LES TESTS OK ✅' if all_ok else 'CERTAINS TESTS ONT ÉCHOUÉ ❌'}")
    return all_ok


if __name__ == '__main__':
    success = test_advanced_techniques()
    sys.exit(0 if success else 1)
