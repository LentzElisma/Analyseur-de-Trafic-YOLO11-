import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog
import cv2
from PIL import Image, ImageTk
import supervision as sv
from src.tracker import VideoTracker
import threading
import time
import json

class TrafficApp:
    def __init__(self, root):
        print("[DEBUG TrafficApp] __init__ démarré")
        self.root = root
        self.root.title("Traffic Analyzer - YOLO & Supervision")
        self.root.geometry("1400x900")
        
        print("[DEBUG TrafficApp] Initialisation de VideoTracker...")
        self.tracker = VideoTracker()
        print("[DEBUG TrafficApp] VideoTracker initialisé.")
        
        self.video_path = None
        self.cap = None
        self.is_running = False
        self.video_info = None
        self.current_frame = None
        self.raw_frame = None
        
        # État du dessin
        self.drawing_mode = False
        self.current_line_start = None
        
        # État du calcul de l'image moyenne
        self.mean_image_computing = False
        self.mean_image_animation_id = None
        
        print("[DEBUG TrafficApp] Configuration UI...")
        self._setup_ui()
        print("[DEBUG TrafficApp] UI configurée.")

    def _setup_ui(self):
        # Panneau de contrôle (Gauche)
        control_panel = tk.Frame(self.root, width=300, bg="#2c3e50")
        control_panel.pack(side=tk.LEFT, fill=tk.Y)
        control_panel.pack_propagate(False)
        
        # Titre
        tk.Label(
            control_panel, 
            text="Traffic Analyser", 
            font=("Arial", 16, "bold"), 
            bg="#2c3e50",
            fg="white"
        ).pack(pady=15)
        
        # Section Vidéo
        self._create_section(control_panel, "Vidéo")
        tk.Button(
            control_panel, 
            text="Charger Vidéo", 
            command=self.load_video, 
            width=25,
            bg="#3498db",
            fg="black",
            highlightbackground="#3498db",
            relief=tk.RAISED,
            font=("Arial", 10, "bold")
        ).pack(pady=5)
        
        # Section Lignes
        self._create_section(control_panel, "Gestion des Lignes")
        self.btn_add_line = tk.Button(
            control_panel, 
            text="Ajouter Ligne", 
            command=self.toggle_draw_mode, 
            width=25,
            bg="#27ae60",
            fg="black",
            highlightbackground="#27ae60",
            relief=tk.RAISED,
            font=("Arial", 10, "bold")
        )
        self.btn_add_line.pack(pady=5)
        
        # Listbox avec scrollbar
        listbox_frame = tk.Frame(control_panel, bg="#2c3e50")
        listbox_frame.pack(pady=5, padx=10, fill=tk.BOTH, expand=False)
        
        scrollbar = tk.Scrollbar(listbox_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.listbox_lines = tk.Listbox(
            listbox_frame, 
            height=8,
            yscrollcommand=scrollbar.set,
            font=("Arial", 9)
        )
        self.listbox_lines.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.config(command=self.listbox_lines.yview)
        
        tk.Button(
            control_panel, 
            text="Supprimer Ligne", 
            command=self.delete_line, 
            width=25,
            bg="#e74c3c",
            fg="black",
            highlightbackground="#e74c3c",
            relief=tk.RAISED,
            font=("Arial", 10, "bold")
        ).pack(pady=5)
        
        # Section Affichage
        self._create_section(control_panel, "Affichage")
        
        self.btn_toggle_video = tk.Button(
            control_panel, 
            text="Masquer Vidéo", 
            command=self.toggle_video, 
            width=25,
            bg="#95a5a6",
            fg="black",
            highlightbackground="#95a5a6",
            relief=tk.RAISED,
            font=("Arial", 10)
        )
        self.btn_toggle_video.pack(pady=5)
        
        self.btn_toggle_mean = tk.Button(
            control_panel, 
            text="Utiliser Image Moyenne", 
            command=self.toggle_mean_image, 
            width=25,
            bg="#7f8c8d",
            fg="black",
            highlightbackground="#7f8c8d",
            relief=tk.RAISED,
            font=("Arial", 10)
        )
        self.btn_toggle_mean.pack(pady=5)
        
        self.btn_toggle_annot = tk.Button(
            control_panel, 
            text="Masquer Annotations", 
            command=self.toggle_annotations, 
            width=25,
            bg="#9b59b6",
            fg="black",
            highlightbackground="#9b59b6",
            relief=tk.RAISED,
            font=("Arial", 10)
        )
        self.btn_toggle_annot.pack(pady=5)
        
        self.btn_toggle_heatmap = tk.Button(
            control_panel, 
            text="Activer Heatmap", 
            command=self.toggle_heatmap, 
            width=25,
            bg="#e67e22",
            fg="black",
            highlightbackground="#e67e22",
            relief=tk.RAISED,
            font=("Arial", 10)
        )
        self.btn_toggle_heatmap.pack(pady=5)
        
        # Section Exécution
        self._create_section(control_panel, "Exécution")
        self.btn_start = tk.Button(
            control_panel, 
            text="Démarrer", 
            command=self.toggle_processing, 
            state=tk.DISABLED, 
            width=25,
            bg="#16a085",
            fg="black",
            highlightbackground="#16a085",
            relief=tk.RAISED,
            font=("Arial", 11, "bold")
        )
        self.btn_start.pack(pady=5)
        
        # Section Export
        self._create_section(control_panel, "Export")
        tk.Button(
            control_panel, 
            text="Exporter JSON", 
            command=self.export_data, 
            width=25,
            bg="#34495e",
            fg="black",
            highlightbackground="#34495e",
            relief=tk.RAISED,
            font=("Arial", 10, "bold")
        ).pack(pady=5)

        # Zone Droite (Vidéo + Stats)
        right_panel = tk.Frame(self.root, bg="#ecf0f1")
        right_panel.pack(side=tk.RIGHT, expand=True, fill=tk.BOTH)
        
        # Zone Stats (en haut)
        stats_frame = tk.Frame(right_panel, bg="#34495e", height=120)
        stats_frame.pack(side=tk.TOP, fill=tk.X)
        stats_frame.pack_propagate(False)
        
        tk.Label(
            stats_frame,
            text="Statistiques en temps réel",
            font=("Arial", 14, "bold"),
            bg="#34495e",
            fg="white"
        ).pack(pady=10)
        
        self.stats_text = tk.Text(
            stats_frame,
            height=4,
            bg="#2c3e50",
            fg="#ecf0f1",
            font=("Courier", 10),
            relief=tk.FLAT,
            padx=10,
            pady=5
        )
        self.stats_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))
        self.stats_text.config(state=tk.DISABLED)
        
        # Zone Vidéo (en bas)
        video_frame = tk.Frame(right_panel, bg="black")
        video_frame.pack(side=tk.BOTTOM, expand=True, fill=tk.BOTH)
        
        self.video_panel = tk.Label(
            video_frame, 
            text="Aucune vidéo chargée\n\nCliquez sur 'Charger Vidéo' pour commencer", 
            bg="black", 
            fg="white",
            font=("Arial", 14),
            anchor=tk.CENTER
        )
        self.video_panel.pack(expand=True, fill=tk.BOTH)
        
        # Bindings souris
        self.video_panel.bind("<Button-1>", self.on_click)
    
    def _create_section(self, parent, title):
        tk.Label(
            parent,
            text=title,
            font=("Arial", 12, "bold"),
            bg="#2c3e50",
            fg="#ecf0f1"
        ).pack(pady=(15, 5))

    def load_video(self):
        path = filedialog.askopenfilename(
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv")]
        )
        if not path:
            return
            
        self.video_path = path
        self.cap = cv2.VideoCapture(path)
        
        if not self.cap.isOpened():
            messagebox.showerror("Erreur", "Impossible d'ouvrir la vidéo.")
            return
        
        # Lire la première frame pour l'affichage
        ret, frame = self.cap.read()
        if ret:
            self.current_frame = frame
            self.raw_frame = frame
            width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = int(self.cap.get(cv2.CAP_PROP_FPS))
            total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            self.video_info = sv.VideoInfo(width=width, height=height, fps=fps, total_frames=total_frames)
            
            self.tracker.init_video(self.video_info)
            
            # Calculer l'image moyenne de la vidéo
            self.tracker.compute_mean_image(path, sample_rate=30)
            
            self.show_frame(frame)
            self.btn_start.config(state=tk.NORMAL)
            
            # Reset au début
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            
            messagebox.showinfo(
                "Vidéo chargée",
                f"Vidéo: {path.split('/')[-1]}\n"
                f"Résolution: {width}x{height}\n"
                f"FPS: {fps}\n"
                f"Frames: {total_frames}"
            )
            
    def show_frame(self, frame):
        # Redimensionner pour l'affichage si trop grand
        h, w = frame.shape[:2]
        display_h = 650
        scale = display_h / h if h > display_h else 1.0
        display_w = int(w * scale)
        display_h = int(h * scale)
        
        frame_resized = cv2.resize(frame, (display_w, display_h))
        frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        imgtk = ImageTk.PhotoImage(image=img)
        
        self.video_panel.imgtk = imgtk
        self.video_panel.configure(image=imgtk, text="")
        self.video_panel.scale = scale  # Sauvegarder l'échelle pour les clics

    def update_stats_display(self):
        stats = self.tracker.get_stats()
        if not stats:
            text = "Aucune ligne définie. Ajoutez des lignes de comptage."
        else:
            lines = []
            total_in = 0
            total_out = 0
            
            for name, data in stats.items():
                line_type = data['type']
                count = data['count']
                
                # Ajouter au total correspondant
                if line_type == 'in':
                    total_in += count
                    lines.append(f"{name} (ENTRÉE): {count} véhicules")
                else:
                    total_out += count
                    lines.append(f"{name} (SORTIE): {count} véhicules")
            
            lines.append(f"\n{'='*60}")
            lines.append(f"TOTAL ENTRÉES: {total_in} véhicules")
            lines.append(f"TOTAL SORTIES: {total_out} véhicules")
            lines.append(f"BILAN NET: {total_in - total_out} véhicules")
            text = "\n".join(lines)
        
        self.stats_text.config(state=tk.NORMAL)
        self.stats_text.delete(1.0, tk.END)
        self.stats_text.insert(1.0, text)
        self.stats_text.config(state=tk.DISABLED)

    def toggle_draw_mode(self):
        """Active/désactive le mode dessin de ligne."""
        self.drawing_mode = not self.drawing_mode
        if self.drawing_mode:
            self.btn_add_line.config(
                text="❌ Annuler Dessin", 
                bg="#e74c3c",
                fg="black",
                highlightbackground="#e74c3c"
            )
            self.root.config(cursor="cross")
            messagebox.showinfo(
                "Mode Dessin",
                "Cliquez sur deux points pour tracer une ligne.\n"
                "Point 1: Début de la ligne\n"
                "Point 2: Fin de la ligne"
            )
        else:
            self.btn_add_line.config(
                text="➕ Ajouter Ligne", 
                bg="#27ae60",
                fg="black",
                highlightbackground="#27ae60"
            )
            self.root.config(cursor="")
            self.current_line_start = None

    def on_click(self, event):
        if not self.drawing_mode or not self.video_path:
            return
            
        if not hasattr(self, 'current_frame') or self.current_frame is None:
            return
            
        h_orig, w_orig = self.current_frame.shape[:2]
        
        if hasattr(self.video_panel, 'scale'):
            scale = self.video_panel.scale
        else:
            display_h = 650
            scale = display_h / h_orig if h_orig > display_h else 1.0
        
        x = int(event.x / scale)
        y = int(event.y / scale)
        
        x = max(0, min(x, w_orig - 1))
        y = max(0, min(y, h_orig - 1))
        
        if self.current_line_start is None:
            self.current_line_start = (x, y)
            print(f"[DEBUG] Premier point cliqué: écran({event.x}, {event.y}) -> vidéo({x}, {y}) | scale={scale:.3f}")
            
            temp_frame = self.current_frame.copy()
            temp_frame = self.tracker.draw_lines_on_frame(temp_frame)
            cv2.circle(temp_frame, (x, y), 8, (0, 0, 255), -1)
            cv2.circle(temp_frame, (x, y), 12, (0, 0, 255), 2)
            self.show_frame(temp_frame)
        else:
            start = self.current_line_start
            end = (x, y)
            print(f"[DEBUG] Second point cliqué: écran({event.x}, {event.y}) -> vidéo({x}, {y})")
            print(f"[DEBUG] Ligne créée: {start} -> {end}")
            
            name = simpledialog.askstring(
                "Nom de la ligne", 
                "Entrez un nom pour cette ligne (ex: 'Route Principale'):"
            )
            if name:
                # Demander le type de ligne
                is_entry = messagebox.askyesno(
                    "Type de ligne", 
                    "Est-ce une ligne d'ENTRÉE ?\n\n"
                    "Oui = Entrée (In)\n"
                    "Non = Sortie (Out)"
                )
                line_type = "in" if is_entry else "out"
                
                self.tracker.add_line(name, start, end, line_type)
                self.listbox_lines.insert(tk.END, f"{name} ({line_type})")
                
                # Dessiner TOUTES les lignes sur la frame courante
                temp_frame = self.raw_frame.copy()
                temp_frame = self.tracker.draw_lines_on_frame(temp_frame)
                self.show_frame(temp_frame)
                
                self.update_stats_display()
            
            self.current_line_start = None
            self.toggle_draw_mode()  # Quitter le mode dessin

    def delete_line(self):
        selection = self.listbox_lines.curselection()
        if not selection:
            messagebox.showwarning("Attention", "Veuillez sélectionner une ligne à supprimer.")
            return
            
        line_text = self.listbox_lines.get(selection[0])
        # Extraire le nom (avant le premier espace ou parenthèse)
        name = line_text.split(" (")[0]
        
        self.tracker.remove_line(name)
        self.listbox_lines.delete(selection[0])
        
        # Rafraîchir l'affichage
        if self.raw_frame is not None:
            temp_frame = self.raw_frame.copy()
            temp_frame = self.tracker.draw_lines_on_frame(temp_frame)
            self.show_frame(temp_frame)
        
        self.update_stats_display()

    def toggle_annotations(self):
        if self.tracker:
            self.tracker.show_annotations = not self.tracker.show_annotations
            text = "Masquer Annotations" if self.tracker.show_annotations else "Afficher Annotations"
            self.btn_toggle_annot.config(text=text)
            self.refresh_view()

    def toggle_video(self):
        if self.tracker:
            self.tracker.show_video = not self.tracker.show_video
            text = "Masquer Vidéo" if self.tracker.show_video else "Afficher Vidéo"
            self.btn_toggle_video.config(text=text)
            self.refresh_view()
    
    def toggle_mean_image(self):
        if not self.tracker:
            return
            
        # Si le calcul est en cours, ne rien faire
        if self.mean_image_computing:
            messagebox.showinfo(
                "En cours",
                "Le calcul de l'image moyenne est déjà en cours...\n"
                "Veuillez patienter."
            )
            return
            
        # Si l'image moyenne n'est pas encore calculée
        if self.tracker.mean_image is None:
            if not self.video_path:
                messagebox.showwarning("Attention", "Aucune vidéo chargée.")
                return
            
            # Lancer le calcul en arrière-plan
            self.mean_image_computing = True
            self.start_mean_image_animation()
            
            def compute_in_background():
                try:
                    self.tracker.compute_mean_image(self.video_path, sample_rate=30)
                    # Planifier la mise à jour de l'UI dans le thread principal
                    self.root.after(0, self.on_mean_image_computed)
                except Exception as e:
                    # En cas d'erreur, planifier l'affichage dans le thread principal
                    self.root.after(0, lambda: self.on_mean_image_error(str(e)))
            
            threading.Thread(target=compute_in_background, daemon=True).start()
        else:
            # Basculer l'utilisation de l'image moyenne
            self.tracker.use_mean_image = not self.tracker.use_mean_image
            text = "Image Moyenne: OFF" if not self.tracker.use_mean_image else "Image Moyenne: ON"
            self.btn_toggle_mean.config(text=text)
            self.refresh_view()

    def toggle_heatmap(self):
        if self.tracker:
            self.tracker.show_heatmap = not self.tracker.show_heatmap
            text = "Masquer Heatmap" if self.tracker.show_heatmap else "Activer Heatmap"
            self.btn_toggle_heatmap.config(text=text)
            self.refresh_view()

    def start_mean_image_animation(self):
        self.animate_mean_image_button(0)
    
    def animate_mean_image_button(self, step):
        if not self.mean_image_computing:
            return
        
        frames = ["⏳", "⌛", "⏳", "⌛"]
        frame_char = frames[step % len(frames)]
        self.btn_toggle_mean.config(text=f"{frame_char} Calcul en cours...")
        
        # Planifier la prochaine étape de l'animation
        self.mean_image_animation_id = self.root.after(250, lambda: self.animate_mean_image_button(step + 1))
    
    def stop_mean_image_animation(self):
        if self.mean_image_animation_id:
            self.root.after_cancel(self.mean_image_animation_id)
            self.mean_image_animation_id = None
    
    def on_mean_image_computed(self):
        self.mean_image_computing = False
        self.stop_mean_image_animation()
        
        if self.tracker.mean_image is not None:
            # Activer automatiquement l'image moyenne
            self.tracker.use_mean_image = True
            self.btn_toggle_mean.config(text="Image Moyenne: ON")
            self.refresh_view()
            messagebox.showinfo("Succès", "Image moyenne calculée avec succès !")
        else:
            self.btn_toggle_mean.config(text="Utiliser Image Moyenne")
            messagebox.showerror("Erreur", "Impossible de calculer l'image moyenne.")
    
    def on_mean_image_error(self, error_msg):
        self.mean_image_computing = False
        self.stop_mean_image_animation()
        self.btn_toggle_mean.config(text="Utiliser Image Moyenne")
        messagebox.showerror("Erreur", f"Erreur lors du calcul:\n{error_msg}")
    
    def refresh_view(self):
        if not self.is_running and self.raw_frame is not None:
            annotated = self.tracker.redraw_last_frame(self.raw_frame)
            self.show_frame(annotated)

    def toggle_processing(self):
        if self.is_running:
            self.is_running = False
            self.btn_start.config(text="Reprendre", bg="#16a085", fg="black", highlightbackground="#16a085")
        else:
            if self.cap is None:
                messagebox.showwarning("Attention", "Veuillez d'abord charger une vidéo.")
                return
                
            self.is_running = True
            self.btn_start.config(text="Pause", bg="#e67e22", fg="black", highlightbackground="#e67e22")
            threading.Thread(target=self.process_loop, daemon=True).start()

    def process_loop(self):
        frame_count = 0
        while self.is_running and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                self.is_running = False
                # Update UI dans le thread principal
                self.root.after(0, lambda: self.btn_start.config(text="Terminé", bg="#27ae60", fg="black", highlightbackground="#27ae60"))
                self.root.after(0, lambda: messagebox.showinfo(
                    "Traitement terminé",
                    "Le traitement de la vidéo est terminé.\n"
                    "Vous pouvez exporter les statistiques."
                ))
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                break
                
            self.raw_frame = frame  # Sauvegarde pour redessin en pause
            
            # Traitement Tracker
            annotated_frame = self.tracker.process_frame(frame)
            self.current_frame = annotated_frame  # Update current frame ref
            
            # Mise à jour GUI (dans le thread principal)
            self.root.after(0, self.show_frame, annotated_frame)
            
            # Mise à jour stats toutes les 10 frames
            frame_count += 1
            if frame_count % 10 == 0:
                self.root.after(0, self.update_stats_display)
            
            # Petit yield pour le thread
            time.sleep(0.001)

    def export_data(self):
        stats = self.tracker.get_stats()
        if not stats:
            messagebox.showwarning("Vide", "Aucune donnée à exporter.")
            return
        
        filename = filedialog.asksaveasfilename(
            defaultextension=".json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        if filename:
            try:
                # Ajouter des métadonnées
                export_data = {
                    "video_file": self.video_path.split('/')[-1] if self.video_path else "Unknown",
                    "video_info": {
                        "width": self.video_info.width if self.video_info else 0,
                        "height": self.video_info.height if self.video_info else 0,
                        "fps": self.video_info.fps if self.video_info else 0,
                        "total_frames": self.video_info.total_frames if self.video_info else 0
                    },
                    "lines": stats,
                    "summary": {
                        "total_lines": len(stats),
                        "total_in": sum(s['count'] for s in stats.values() if s['type'] == 'in'),
                        "total_out": sum(s['count'] for s in stats.values() if s['type'] == 'out'),
                        "net_balance": sum(s['count'] if s['type'] == 'in' else -s['count'] for s in stats.values())
                    }
                }
                
                with open(filename, 'w', encoding='utf-8') as f:
                    json.dump(export_data, f, indent=4, ensure_ascii=False)
                messagebox.showinfo("Succès", f"Données exportées vers:\n{filename}")
            except Exception as e:
                messagebox.showerror("Erreur", f"Erreur lors de l'export: {e}")
