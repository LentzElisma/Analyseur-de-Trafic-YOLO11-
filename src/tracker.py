import cv2
import numpy as np
from ultralytics import YOLO
import supervision as sv

class VideoTracker:
    def __init__(self, model_path='yolo11n.pt'):
        print(f"[DEBUG VideoTracker] Initialisation avec modèle: {model_path}")
        
        self.model_path = model_path
        self.model = None
        self.tracker = None
        self.box_annotator = None
        self.label_annotator = None
        self.trace_annotator = None
        self.heatmap_annotator = None
        
        # Flags d'affichage
        self.show_annotations = True
        self.show_heatmap = False
        self.show_video = True  
        self.use_mean_image = False 
        self.mean_image = None 
        self.last_detections = None
        
        self.line_zones = {}  
        self.line_types = {}
        self.line_zone_annotators = {} 
        
        # Historique des trajectoires pour comptage intelligent
        self.track_history = {}  # Map track_id -> list of (x, y) positions
        self.track_counted = {}  # Map (track_id, line_name) -> True si déjà compté
        self.line_counters = {}  # Map line_name -> {'in': count, 'out': count}
        
        # Charger le modèle YOLO
        print("[DEBUG VideoTracker] Chargement YOLO...")
        try:
            self.model = YOLO(model_path)
            print("[DEBUG VideoTracker] Modèle YOLO chargé.")
        except Exception as e:
            print(f"[ERROR VideoTracker] Erreur chargement YOLO: {e}")
            raise
            
        # Configuration Supervision
        print("[DEBUG VideoTracker] Configuration Supervision...")
        try:
            self.tracker = sv.ByteTrack(
                track_activation_threshold=0.25,
                lost_track_buffer=30,
                minimum_matching_threshold=0.8,
                frame_rate=30
            )
            self.box_annotator = sv.BoxAnnotator(thickness=2)
            self.label_annotator = sv.LabelAnnotator(text_thickness=1, text_scale=0.5)
            self.trace_annotator = sv.TraceAnnotator(thickness=2, trace_length=50)
            self.heatmap_annotator = sv.HeatMapAnnotator()
            print("[DEBUG VideoTracker] Supervision configuré.")
        except Exception as e:
            print(f"[ERROR VideoTracker] Erreur init Supervision: {e}")
            raise

    def init_video(self, video_info):
        """Initialise le tracker avec les informations de la vidéo."""
        if self.tracker:
            # Reset tracker avec le frame rate correct
            self.tracker = sv.ByteTrack(
                track_activation_threshold=0.25,
                lost_track_buffer=30,
                minimum_matching_threshold=0.8,
                frame_rate=video_info.fps
            )
    
    def compute_mean_image(self, video_path, sample_rate=30):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None
        
        frames_sum = None
        count = 0
        frame_idx = 0
        
        print("[INFO] Calcul de l'image moyenne...")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Échantillonner
            if frame_idx % sample_rate == 0:
                if frames_sum is None:
                    frames_sum = frame.astype(np.float64)
                else:
                    frames_sum += frame.astype(np.float64)
                count += 1
            
            frame_idx += 1
        
        cap.release()
        
        if count > 0:
            mean_image = (frames_sum / count).astype(np.uint8)
            self.mean_image = mean_image
            print(f"[INFO] Image moyenne calculée à partir de {count} frames")
            return mean_image
        
        return None

    def segments_intersect(self, p1, p2, p3, p4):
        def ccw(A, B, C):
            return (C[1] - A[1]) * (B[0] - A[0]) > (B[1] - A[1]) * (C[0] - A[0])
        
        return ccw(p1, p3, p4) != ccw(p2, p3, p4) and ccw(p1, p2, p3) != ccw(p1, p2, p4)
    
    def which_side(self, point, line_start, line_end):
        return ((line_end[0] - line_start[0]) * (point[1] - line_start[1]) - 
                (line_end[1] - line_start[1]) * (point[0] - line_start[0]))

    def add_line(self, name, start, end, line_type="in"):
        start_pt = sv.Point(start[0], start[1])
        end_pt = sv.Point(end[0], end[1])
        
        line_zone = sv.LineZone(start=start_pt, end=end_pt)
        line_zone_annotator = sv.LineZoneAnnotator(
            thickness=2,
            text_thickness=2,
            text_scale=0.6
        )
        
        self.line_zones[name] = line_zone
        self.line_zone_annotators[name] = line_zone_annotator
        self.line_types[name] = line_type
        self.line_counters[name] = {'in': 0, 'out': 0}
        print(f"[DEBUG VideoTracker] Ligne '{name}' ({line_type}) ajoutée.")

    def remove_line(self, name):
        if name in self.line_zones:
            del self.line_zones[name]
            del self.line_zone_annotators[name]
            if name in self.line_types:
                del self.line_types[name]
            if name in self.line_counters:
                del self.line_counters[name]
            # Nettoyer les track_counted pour cette ligne
            keys_to_remove = [k for k in self.track_counted.keys() if k[1] == name]
            for k in keys_to_remove:
                del self.track_counted[k]
            print(f"[DEBUG VideoTracker] Ligne '{name}' supprimée.")

    def process_frame(self, frame):
        if not self.model or not self.tracker:
            return frame

        # Inference YOLO
        results = self.model(frame, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(results)
        
        # Filtrer uniquement les véhicules (classes COCO: car, motorcycle, bus, truck)
        # Classes COCO: 2=car, 3=motorcycle, 5=bus, 7=truck
        vehicle_classes = [2, 3, 5, 7]
        mask = np.isin(detections.class_id, vehicle_classes)
        detections = detections[mask]
        
        # Tracking
        detections = self.tracker.update_with_detections(detections)
        self.last_detections = detections
        
        # Mise à jour de l'historique des trajectoires et comptage intelligent
        if detections.tracker_id is not None:
            for idx in range(len(detections)):
                track_id = int(detections.tracker_id[idx])
                # Position centrale de la bounding box
                bbox = detections.xyxy[idx]
                center_x = (bbox[0] + bbox[2]) / 2
                center_y = (bbox[1] + bbox[3]) / 2
                position = (center_x, center_y)
                
                if track_id not in self.track_history:
                    self.track_history[track_id] = []
                
                self.track_history[track_id].append(position)
                
                if len(self.track_history[track_id]) > 100:
                    self.track_history[track_id].pop(0)
                
                if len(self.track_history[track_id]) >= 2:
                    prev_pos = self.track_history[track_id][-2]
                    curr_pos = self.track_history[track_id][-1]
                    
                    for line_name, zone in self.line_zones.items():
                        line_start = zone.vector.start.as_xy_int_tuple()
                        line_end = zone.vector.end.as_xy_int_tuple()
                        
                        if self.segments_intersect(prev_pos, curr_pos, line_start, line_end):
                            count_key = (track_id, line_name)
                            if count_key not in self.track_counted:
                                side_before = self.which_side(prev_pos, line_start, line_end)
                                side_after = self.which_side(curr_pos, line_start, line_end)
                                
                                if side_before < 0 and side_after > 0:
                                    self.line_counters[line_name]['in'] += 1
                                    print(f"[DEBUG] Track #{track_id} traverse ligne '{line_name}' (IN) - Total: {self.line_counters[line_name]['in'] + self.line_counters[line_name]['out']}")
                                elif side_before > 0 and side_after < 0:
                                    self.line_counters[line_name]['out'] += 1
                                    print(f"[DEBUG] Track #{track_id} traverse ligne '{line_name}' (OUT) - Total: {self.line_counters[line_name]['in'] + self.line_counters[line_name]['out']}")
                                
                                self.track_counted[count_key] = True
        
        if detections.tracker_id is not None:
            active_ids = set(int(tid) for tid in detections.tracker_id)
            inactive_ids = set(self.track_history.keys()) - active_ids
            for track_id in inactive_ids:
                if track_id in self.track_history and len(self.track_history[track_id]) > 0:
                    self.track_history[track_id].pop(0)
                    if len(self.track_history[track_id]) == 0:
                        del self.track_history[track_id]
            
        return self.annotate_frame(frame, detections)

    def annotate_frame(self, frame, detections):
        if self.use_mean_image and self.mean_image is not None:
            annotated_frame = self.mean_image.copy()
        elif not self.show_video:
            annotated_frame = np.zeros_like(frame)
        else:
            annotated_frame = frame.copy()
        
        if self.show_heatmap and len(detections) > 0:
            if self.show_video and not self.use_mean_image:
                annotated_frame = self.heatmap_annotator.annotate(
                    scene=annotated_frame, 
                    detections=detections
                )
            else:
                annotated_frame = self.heatmap_annotator.annotate(
                    scene=annotated_frame, 
                    detections=detections
                )
        
        if self.show_annotations and len(detections) > 0:
            annotated_frame = self.trace_annotator.annotate(
                scene=annotated_frame, 
                detections=detections
            )
        
            annotated_frame = self.box_annotator.annotate(
                scene=annotated_frame, 
                detections=detections
            )
            
            if detections.tracker_id is not None and len(detections.tracker_id) > 0:
                labels = []
                for idx in range(len(detections)):
                    class_id = detections.class_id[idx]
                    tracker_id = detections.tracker_id[idx]
                    confidence = detections.confidence[idx]
                    class_name = self.model.names[class_id]
                    labels.append(f"#{tracker_id} {class_name} {confidence:0.2f}")
                
                annotated_frame = self.label_annotator.annotate(
                    scene=annotated_frame, 
                    detections=detections, 
                    labels=labels
                )
        
        for name, zone in self.line_zones.items():
            start = zone.vector.start.as_xy_int_tuple()
            end = zone.vector.end.as_xy_int_tuple()
            l_type = self.line_types.get(name, "in")
            
            color = (0, 255, 0) if l_type == "in" else (0, 0, 255)
            
            counters = self.line_counters.get(name, {'in': 0, 'out': 0})
            count = counters['in'] + counters['out']
            label = f"{name}: {count}"
            
            cv2.line(annotated_frame, start, end, color, 4)
            
            mid_x = (start[0] + end[0]) // 2
            mid_y = (start[1] + end[1]) // 2
            
            text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
            bg_x1 = mid_x - text_size[0] // 2 - 5
            bg_y1 = mid_y - text_size[1] - 10
            bg_x2 = mid_x + text_size[0] // 2 + 5
            bg_y2 = mid_y + 5
            cv2.rectangle(annotated_frame, (bg_x1, bg_y1), (bg_x2, bg_y2), (0, 0, 0), -1)
            
            # Texte
            cv2.putText(
                annotated_frame, 
                label, 
                (mid_x - text_size[0] // 2, mid_y), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.8, 
                color, 
                2
            )
            
        return annotated_frame

    def redraw_last_frame(self, frame):
        if self.last_detections is None:
            return self.draw_lines_on_frame(frame)
        return self.annotate_frame(frame, self.last_detections)

    def draw_lines_on_frame(self, frame):
        temp_frame = frame.copy()
        for name, zone in self.line_zones.items():
            # On récupère les coordonnées via le vecteur de la zone
            start = zone.vector.start.as_xy_int_tuple()
            end = zone.vector.end.as_xy_int_tuple()
            l_type = self.line_types.get(name, "in")
            color = (0, 255, 0) if l_type == "in" else (0, 0, 255)
            
            # Compter TOUTES les traversées
            count = zone.in_count + zone.out_count
            label = f"{name} ({l_type.upper()}): {count}"
            
            cv2.line(temp_frame, start, end, color, 3)
            cv2.putText(
                temp_frame, 
                label, 
                start, 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.7, 
                color, 
                2
            )
        return temp_frame

    def get_stats(self):
        stats = {}
        for name in self.line_zones.keys():
            line_type = self.line_types.get(name, 'in')
            counters = self.line_counters.get(name, {'in': 0, 'out': 0})
            # Compter TOUTES les traversées peu importe le sens
            count = counters['in'] + counters['out']
            
            stats[name] = {
                'type': line_type,
                'count': count
            }
        return stats