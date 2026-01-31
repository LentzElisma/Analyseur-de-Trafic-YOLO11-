# Traffic Analyzer - Système d'Analyse de Trafic Routier

##  Description

Traffic Analyzer est une application de bureau développée en Python pour l'analyse automatique du trafic routier à partir de flux vidéo. Elle utilise YOLO11 pour la détection d'objets, ByteTrack pour le suivi multi-objets, et Supervision pour les annotations et visualisations avancées.

### Fonctionnalités principales

- **Détection automatique** des véhicules (voitures, motos, bus, camions)
- **Suivi multi-objets** (Multi-Object Tracking) avec IDs persistants
- **Comptage bidirectionnel** via des lignes de comptage personnalisables
- **Heatmaps** pour visualiser les zones de forte densité
- **Statistiques en temps réel** par ligne de comptage
- **Export JSON** des données d'analyse
- **Interface graphique intuitive** avec Tkinter

##  Installation

### Prérequis

- Python 3.9 ou supérieur
- pip (gestionnaire de paquets Python)
- Système d'exploitation: Windows, macOS ou Linux

### Étapes d'installation

1. **Cloner ou télécharger le projet**
   ```bash
   cd "chemin/vers/le/projet"
   ```

2. **Créer un environnement virtuel** (recommandé)
   ```bash
   python -m venv .venv
   ```

3. **Activer l'environnement virtuel**
   
   - **macOS/Linux:**
     ```bash
     source .venv/bin/activate
     ```
   
   - **Windows:**
     ```cmd
     .venv\Scripts\activate
     ```

4. **Installer les dépendances**
   ```bash
   pip install -r requirements.txt
   ```
   
   Cette commande installe:
   - `ultralytics` - Framework YOLO11
   - `supervision` - Outils d'annotation et tracking
   - `opencv-python` - Traitement vidéo
   - `numpy` - Calculs numériques
   - `matplotlib` - Graphiques (pour export)
   - `pillow` - Traitement d'images

5. **Vérifier l'installation**
   ```bash
   python -c "import cv2, supervision, ultralytics; print('Installation OK')"
   ```

##  Utilisation

### Lancement de l'application

```bash
python main.py
```

### Guide d'utilisation étape par étape

#### 1. Charger une vidéo
- Cliquez sur **"Charger Vidéo"**
- Sélectionnez un fichier vidéo (formats supportés: .mp4, .avi, .mov, .mkv)
- La première frame s'affiche automatiquement

#### 2. Définir les lignes de comptage

Les lignes permettent de compter les véhicules qui les traversent.

- Cliquez sur **"Ajouter Ligne"**
- Le curseur se transforme en croix
- **Cliquez sur deux points** pour tracer une ligne:
  - Point 1: Début de la ligne
  - Point 2: Fin de la ligne
- Entrez un **nom** pour la ligne (ex: "Route Principale")
- Choisissez le **type**:
  - **Entrée (In)**: Comptage dans le sens de la ligne (vert)
  - **Sortie (Out)**: Comptage inverse (rouge)
- La ligne apparaît sur la vidéo avec son nom

**Conseils:**
- Placez les lignes perpendiculairement au flux de trafic
- Évitez les zones d'occlusion (arbres, poteaux)
- Utilisez des noms descriptifs (ex: "Voie Nord", "Sortie Autoroute")

#### 3. Gérer les lignes

- **Supprimer une ligne**: Sélectionnez-la dans la liste et cliquez sur " Supprimer Ligne"
- Les lignes sont sauvegardées tant que l'application est ouverte

#### 4. Configurer l'affichage

- **Annotations**: Affiche/masque les boîtes de détection, IDs et traces
- **Heatmap**: Active/désactive la carte de chaleur

#### 5. Lancer l'analyse

- Cliquez sur **"Démarrer"**
- L'application traite la vidéo frame par frame
- Les statistiques se mettent à jour toutes les 10 frames
- Utilisez **"Pause"** pour suspendre temporairement
- Le bouton devient **"Terminé"** à la fin

#### 6. Consulter les statistiques

Le panneau de statistiques affiche en temps réel:
```
Route Principale (in): In=15 | Out=3 | Total=18
Sortie Autoroute (out): In=2 | Out=12 | Total=14
============================================================
TOTAL GÉNÉRAL: In=17 | Out=15 | Total=32
```

#### 7. Exporter les résultats

- Cliquez sur **"Exporter JSON"**
- Choisissez l'emplacement du fichier
- Le fichier JSON contient:
  - Informations de la vidéo
  - Statistiques par ligne
  - Résumé global

**Format JSON:**
```json
{
  "video_file": "traffic.mp4",
  "video_info": {
    "width": 1920,
    "height": 1080,
    "fps": 30,
    "total_frames": 3600
  },
  "lines": {
    "Route Principale": {
      "type": "in",
      "in": 15,
      "out": 3,
      "total": 18
    }
  },
  "summary": {
    "total_lines": 2,
    "total_vehicles_in": 17,
    "total_vehicles_out": 15,
    "total_vehicles": 32
  }
}
```

##  Architecture du Projet

```
Projet/
├── main.py                 # Point d'entrée
├── requirements.txt        # Dépendances Python
├── yolo11n.pt             # Modèle YOLO (téléchargé auto)
├── src/
│   ├── gui.py             # Interface graphique Tkinter
│   ├── tracker.py         # Logique de tracking et détection
│   └── __pycache__/       # Cache Python
└── README.md              # Ce fichier
```

### Modules principaux

#### `main.py`
Point d'entrée de l'application. Gère l'initialisation et le lancement de l'interface graphique.

#### `src/gui.py` - Interface Graphique
- **TrafficApp**: Classe principale de l'interface
- Gestion des événements utilisateur
- Affichage vidéo avec Tkinter/PIL
- Thread séparé pour le traitement vidéo (évite le gel de l'UI)

#### `src/tracker.py` - Moteur d'Analyse
- **VideoTracker**: Classe gérant la détection et le tracking
- Intégration YOLO11 + ByteTrack
- Gestion des lignes de comptage
- Annotations et visualisations

## Architecture du Projet

### La vidéo ne charge pas

- Vérifiez que le format est supporté (.mp4, .avi, .mov, .mkv)
- Essayez de convertir la vidéo avec VLC ou FFmpeg
- Vérifiez que le fichier n'est pas corrompu

### Performance lente

- **Réduire la résolution** de la vidéo avant traitement
- **Fermer les autres applications** pour libérer de la RAM
- **GPU**: YOLO11n utilise automatiquement CUDA si disponible

### Détections incorrectes

- **Ajuster le seuil de confiance** dans `tracker.py`:
  ```python
  self.tracker = sv.ByteTrack(track_thresh=0.4)  # Augmenter
  ```



