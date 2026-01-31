#!/usr/bin/env python3
"""
Traffic Analyzer - Application principale
Analyse de trafic routier avec YOLO11 et Supervision
"""
import sys
import tkinter as tk

def main():
    """Point d'entrée principal de l'application."""
    print(f"[INFO] Démarrage Traffic Analyzer v2.1 (YOLO11) avec Python {sys.version}")
    
    try:
        print("[INFO] Import de l'interface graphique...")
        from src.gui import TrafficApp
        print("[INFO] Import réussi.")
    except Exception as e:
        print(f"[ERREUR] Échec de l'import: {e}")
        print("\nVérifiez que toutes les dépendances sont installées:")
        print("  pip install -r requirements.txt")
        sys.exit(1)
    
    try:
        print("[INFO] Initialisation de l'interface...")
        root = tk.Tk()
        app = TrafficApp(root)
        print("[INFO] Lancement de l'application...")
        root.mainloop()
        print("[INFO] Application fermée.")
    except KeyboardInterrupt:
        print("\n[INFO] Arrêt par l'utilisateur.")
        sys.exit(0)
    except Exception as e:
        print(f"[ERREUR] Erreur fatale: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
