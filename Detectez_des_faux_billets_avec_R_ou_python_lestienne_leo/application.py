#!/usr/bin/env python3
"""
Application de Détection de Faux Billets
Utilise le meilleur modèle parmi 4 algorithmes testés

Algorithmes comparés :
1. K-means (clustering non supervisé)
2. Régression Logistique (classification supervisée)  ← RETENU
3. K-Nearest Neighbors (classification supervisée)
4. Random Forest (classification supervisée)

Modèle retenu : Régression Logistique (99.25% F1-Score)

Auteur: Projet ML - Détection de Faux Billets
Date: 2026-03-06
Version: 2.0
"""

import sys
import argparse
import pandas as pd
import numpy as np
import joblib
from pathlib import Path


class BanknoteDetector:
    """Détecteur de faux billets utilisant la Régression Logistique"""
    
    def __init__(self, model_path='best_model.pkl', 
                 scaler_path='scaler.pkl', 
                 imputer_path='imputer.pkl'):
        """
        Initialise le détecteur en chargeant les modèles
        
        Args:
            model_path: Chemin vers le fichier du modèle
            scaler_path: Chemin vers le fichier du scaler
            imputer_path: Chemin vers le fichier de l'imputer
        """
        self.features = ['diagonal', 'height_left', 'height_right', 
                        'margin_low', 'margin_up', 'length']
        
        # Vérifier l'existence des fichiers
        for path in [model_path, scaler_path, imputer_path]:
            if not Path(path).exists():
                raise FileNotFoundError(f"Fichier non trouvé : {path}")
        
        # Charger les modèles
        print("📦 Chargement des modèles...")
        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        self.imputer = joblib.load(imputer_path)
        
        # Déterminer le type de modèle
        model_type = type(self.model).__name__
        print(f"✅ Modèle chargé : {model_type}")
        print(f"   (Régression Logistique - 99.25% F1-Score)\n")
    
    def predict_single(self, diagonal, height_left, height_right, 
                      margin_low, margin_up, length):
        """
        Prédit l'authenticité d'un seul billet
        
        Args:
            diagonal: Diagonale du billet
            height_left: Hauteur gauche
            height_right: Hauteur droite
            margin_low: Marge basse
            margin_up: Marge haute
            length: Longueur
            
        Returns:
            dict: Résultat de la prédiction avec classe et confiance
        """
        # Créer un DataFrame avec les features
        data = pd.DataFrame({
            'diagonal': [diagonal],
            'height_left': [height_left],
            'height_right': [height_right],
            'margin_low': [margin_low],
            'margin_up': [margin_up],
            'length': [length]
        })
        
        # Imputation des valeurs manquantes
        data_imputed = self.imputer.transform(data)
        
        # Normalisation
        data_scaled = self.scaler.transform(data_imputed)
        
        # Prédiction
        prediction = self.model.predict(data_scaled)[0]
        
        # Probabilité (si disponible)
        if hasattr(self.model, 'predict_proba'):
            proba = self.model.predict_proba(data_scaled)[0]
            confidence = proba[prediction] * 100
        else:
            confidence = None
        
        return {
            'prediction': 'VRAI' if prediction == 1 else 'FAUX',
            'is_genuine': bool(prediction),
            'confidence': confidence
        }
    
    def predict_batch(self, csv_path, output_path=None):
        """
        Prédit l'authenticité de plusieurs billets depuis un fichier CSV
        
        Args:
            csv_path: Chemin vers le fichier CSV
            output_path: Chemin pour sauvegarder les résultats (optionnel)
            
        Returns:
            DataFrame: Résultats des prédictions
        """
        # Charger les données
        df = pd.read_csv(csv_path, sep=';')
        
        # Vérifier les colonnes
        for col in self.features:
            if col not in df.columns:
                raise ValueError(f"Colonne manquante : {col}")
        
        # Extraire les features
        X = df[self.features]
        
        # Imputation
        X_imputed = self.imputer.transform(X)
        
        # Normalisation
        X_scaled = self.scaler.transform(X_imputed)
        
        # Prédictions
        predictions = self.model.predict(X_scaled)
        
        # Ajouter les résultats au DataFrame
        df['prediction'] = ['VRAI' if p == 1 else 'FAUX' for p in predictions]
        df['is_genuine'] = predictions.astype(bool)
        
        # Probabilités (si disponibles)
        if hasattr(self.model, 'predict_proba'):
            probas = self.model.predict_proba(X_scaled)
            df['confidence'] = [probas[i, pred] * 100 
                               for i, pred in enumerate(predictions)]
        
        # Sauvegarder si demandé
        if output_path:
            df.to_csv(output_path, index=False, sep=';')
            print(f"✅ Résultats sauvegardés dans : {output_path}")
        
        return df


def interactive_mode():
    """Mode interactif pour tester un billet"""
    print("=" * 80)
    print("🎯 MODE INTERACTIF - DÉTECTION DE FAUX BILLETS")
    print("=" * 80)
    
    detector = BanknoteDetector()
    
    print("\nEntrez les dimensions du billet à analyser :")
    print("(Appuyez sur Entrée pour utiliser les valeurs par défaut)\n")
    
    try:
        diagonal = float(input("Diagonal (défaut 171.5) : ") or "171.5")
        height_left = float(input("Hauteur gauche (défaut 104.0) : ") or "104.0")
        height_right = float(input("Hauteur droite (défaut 104.0) : ") or "104.0")
        margin_low = float(input("Marge basse (défaut 4.0) : ") or "4.0")
        margin_up = float(input("Marge haute (défaut 3.0) : ") or "3.0")
        length = float(input("Longueur (défaut 113.0) : ") or "113.0")
        
        print("\n🔍 Analyse en cours...")
        result = detector.predict_single(
            diagonal, height_left, height_right,
            margin_low, margin_up, length
        )
        
        print("\n" + "=" * 80)
        print("🎯 RÉSULTAT DE L'ANALYSE")
        print("=" * 80)
        
        if result['prediction'] == 'VRAI':
            print("\n✅ Le billet est AUTHENTIQUE")
        else:
            print("\n❌ Le billet est FAUX")
        
        if result['confidence']:
            print(f"📊 Confiance : {result['confidence']:.1f}%")
        
        print("\n" + "=" * 80)
        
    except ValueError as e:
        print(f"\n❌ Erreur : Valeur invalide - {e}")
    except KeyboardInterrupt:
        print("\n\n⚠️  Analyse annulée")
    except Exception as e:
        print(f"\n❌ Erreur : {e}")


def main():
    """Point d'entrée principal de l'application"""
    parser = argparse.ArgumentParser(
        description="Application de détection de faux billets (Régression Logistique - 99.25%% F1-Score)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemples d'utilisation:
  
  Mode interactif:
    python application.py --interactive
  
  Prédiction unique:
    python application.py --predict 171.5 104.0 104.0 4.0 3.0 113.0
  
  Prédiction batch (fichier CSV):
    python application.py --batch billets.csv --output resultats.csv

Algorithmes testés :
  1. K-means (99.00%% F1)
  2. Régression Logistique (99.25%% F1) ← RETENU
  3. KNN (98.75%% F1)
  4. Random Forest (99.00%% F1)
        """
    )
    
    # Arguments
    parser.add_argument('-i', '--interactive', action='store_true',
                       help='Mode interactif')
    
    parser.add_argument('-p', '--predict', nargs=6, type=float,
                       metavar=('DIAG', 'H_LEFT', 'H_RIGHT', 'M_LOW', 'M_UP', 'LEN'),
                       help='Prédire un seul billet (diagonal, height_left, height_right, margin_low, margin_up, length)')
    
    parser.add_argument('-b', '--batch', type=str,
                       help='Fichier CSV pour prédiction batch')
    
    parser.add_argument('-o', '--output', type=str,
                       help='Fichier de sortie pour les résultats')
    
    parser.add_argument('--model', type=str, default='best_model.pkl',
                       help='Chemin vers le fichier du modèle (défaut: best_model.pkl)')
    
    parser.add_argument('--scaler', type=str, default='scaler.pkl',
                       help='Chemin vers le fichier du scaler (défaut: scaler.pkl)')
    
    parser.add_argument('--imputer', type=str, default='imputer.pkl',
                       help='Chemin vers le fichier de l\'imputer (défaut: imputer.pkl)')
    
    args = parser.parse_args()
    
    # Si aucun argument, afficher l'aide
    if len(sys.argv) == 1:
        parser.print_help()
        print("\n💡 Astuce : Utilisez --interactive pour le mode interactif")
        sys.exit(0)
    
    try:
        # Mode interactif
        if args.interactive:
            interactive_mode()
        
        # Prédiction unique
        elif args.predict:
            detector = BanknoteDetector(args.model, args.scaler, args.imputer)
            
            diagonal, height_left, height_right, margin_low, margin_up, length = args.predict
            
            result = detector.predict_single(
                diagonal, height_left, height_right,
                margin_low, margin_up, length
            )
            
            print("=" * 80)
            print("🎯 RÉSULTAT")
            print("=" * 80)
            print(f"\n📏 Dimensions :")
            print(f"   Diagonal     : {diagonal}")
            print(f"   Height left  : {height_left}")
            print(f"   Height right : {height_right}")
            print(f"   Margin low   : {margin_low}")
            print(f"   Margin up    : {margin_up}")
            print(f"   Length       : {length}")
            
            if result['prediction'] == 'VRAI':
                print(f"\n✅ Prédiction : BILLET AUTHENTIQUE")
            else:
                print(f"\n❌ Prédiction : FAUX BILLET")
            
            if result['confidence']:
                print(f"📊 Confiance  : {result['confidence']:.1f}%")
            
            print("\n" + "=" * 80)
        
        # Prédiction batch
        elif args.batch:
            detector = BanknoteDetector(args.model, args.scaler, args.imputer)
            
            print(f"📁 Chargement du fichier : {args.batch}")
            results = detector.predict_batch(args.batch, args.output)
            
            print("\n📊 RÉSULTATS :")
            print("=" * 80)
            print(f"   Total de billets analysés : {len(results)}")
            print(f"   Billets VRAIS : {(results['is_genuine'] == True).sum()}")
            print(f"   Billets FAUX  : {(results['is_genuine'] == False).sum()}")
            
            if 'confidence' in results.columns:
                print(f"\n   Confiance moyenne : {results['confidence'].mean():.1f}%")
            
            print("\n" + "=" * 80)
            print("\n📋 Aperçu des résultats :")
            print(results[['diagonal', 'length', 'prediction', 'confidence']].head(10))
        
        else:
            parser.print_help()
    
    except FileNotFoundError as e:
        print(f"\n❌ Erreur : {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Erreur inattendue : {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
