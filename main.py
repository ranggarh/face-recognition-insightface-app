import tkinter as tk
from tkinter import ttk, messagebox, simpledialog
import cv2
import numpy as np
import json
import os
from PIL import Image, ImageTk
from insightface.app import FaceAnalysis
import threading


class FaceRecognitionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Face Recognition System - RetinaFace + ArcFace")
        self.root.geometry("1400x800")
        self.root.resizable(True, True)
        
        # Database
        self.db_path = 'database.json'
        self.database = self.load_database()
        self.threshold = 0.35
        
        # Video state
        self.video_running = False
        self.video_source = 0
        self.cap = None
        
        # Recognition state
        self.recognition_mode = False
        
        # Registration state
        self.registration_mode = False
        self.registration_name = ""
        self.registration_samples = []
        self.registration_target = 3
        
        # Setup UI
        self.setup_ui()
        
        # Initialize FaceAnalysis
        self.init_face_analysis()
        
    def init_face_analysis(self):
        """Initialize InsightFace models"""
        self.status_label.config(text="Status: Loading models...")
        self.root.update()
        
        self.face_app = FaceAnalysis(providers=['CPUExecutionProvider'])
        self.face_app.prepare(ctx_id=0, det_size=(640, 640))
        
        self.status_label.config(text="Status: Ready")
        
    def setup_ui(self):
        """Setup GUI layout"""
        # Main container
        main_frame = tk.Frame(self.root, bg='#2b2b2b')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Left panel - Video display
        left_frame = tk.Frame(main_frame, bg='#2b2b2b')
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        # Video container dengan background hitam
        video_container = tk.Frame(left_frame, bg='#000000')
        video_container.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        # Video label dengan anchor center
        self.video_label = tk.Label(video_container, bg='#000000', text="Video Feed", 
                                     fg='white', font=('Arial', 16))
        self.video_label.place(relx=0.5, rely=0.5, anchor='center')
        
        # Video source frame
        source_frame = tk.LabelFrame(left_frame, text="Video Source", 
                                     bg='#2b2b2b', fg='white', font=('Arial', 10, 'bold'))
        source_frame.pack(fill=tk.X, pady=(0, 10))
        
        tk.Label(source_frame, text="Source:", bg='#2b2b2b', fg='white').grid(
            row=0, column=0, padx=5, pady=5, sticky='w')
        
        self.source_var = tk.StringVar(value="webcam_0")
        source_combo = ttk.Combobox(source_frame, textvariable=self.source_var, 
                                    state='readonly', width=15)
        source_combo['values'] = ('webcam_0', 'webcam_1', 'rtsp')
        source_combo.grid(row=0, column=1, padx=5, pady=5, sticky='ew')
        source_combo.bind('<<ComboboxSelected>>', self.on_source_change)
        
        tk.Label(source_frame, text="RTSP URL:", bg='#2b2b2b', fg='white').grid(
            row=1, column=0, padx=5, pady=5, sticky='w')
        
        self.rtsp_entry = tk.Entry(source_frame, width=40, state='disabled')
        self.rtsp_entry.insert(0, "rtsp://admin:1234@192.168.1.10:554/stream1")
        self.rtsp_entry.grid(row=1, column=1, padx=5, pady=5, sticky='ew')
        
        source_frame.columnconfigure(1, weight=1)
        
        # Video control buttons
        control_frame = tk.Frame(left_frame, bg='#2b2b2b')
        control_frame.pack(fill=tk.X)
        
        self.start_video_btn = tk.Button(control_frame, text="▶ Start Video", 
                                         command=self.start_video,
                                         bg='#4CAF50', fg='white', font=('Arial', 10, 'bold'),
                                         padx=20, pady=10)
        self.start_video_btn.pack(side=tk.LEFT, padx=5)
        
        self.stop_video_btn = tk.Button(control_frame, text="⏹ Stop Video", 
                                        command=self.stop_video,
                                        bg='#f44336', fg='white', font=('Arial', 10, 'bold'),
                                        padx=20, pady=10, state='disabled')
        self.stop_video_btn.pack(side=tk.LEFT, padx=5)
        
        # Right panel - Controls
        right_frame = tk.Frame(main_frame, bg='#2b2b2b', width=400)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, padx=(10, 0))
        right_frame.pack_propagate(False)
        
        # Registration section
        reg_frame = tk.LabelFrame(right_frame, text="Face Registration", 
                                  bg='#2b2b2b', fg='white', font=('Arial', 11, 'bold'))
        reg_frame.pack(fill=tk.X, pady=(0, 15))
        
        tk.Label(reg_frame, text="Name:", bg='#2b2b2b', fg='white').grid(
            row=0, column=0, padx=10, pady=5, sticky='w')
        
        self.name_entry = tk.Entry(reg_frame, width=25, font=('Arial', 10))
        self.name_entry.grid(row=0, column=1, padx=10, pady=5, sticky='ew')
        
        tk.Label(reg_frame, text="Samples:", bg='#2b2b2b', fg='white').grid(
            row=1, column=0, padx=10, pady=5, sticky='w')
        
        self.samples_var = tk.IntVar(value=3)
        samples_spin = tk.Spinbox(reg_frame, from_=1, to=10, textvariable=self.samples_var,
                                  width=10, font=('Arial', 10))
        samples_spin.grid(row=1, column=1, padx=10, pady=5, sticky='w')
        
        self.register_btn = tk.Button(reg_frame, text="📸 Start Registration", 
                                      command=self.start_registration,
                                      bg='#2196F3', fg='white', font=('Arial', 10, 'bold'),
                                      pady=8)
        self.register_btn.grid(row=2, column=0, columnspan=2, padx=10, pady=10, sticky='ew')
        
        self.capture_btn = tk.Button(reg_frame, text="📷 Capture Sample", 
                                     command=self.capture_sample,
                                     bg='#FF9800', fg='white', font=('Arial', 10, 'bold'),
                                     pady=8, state='disabled')
        self.capture_btn.grid(row=3, column=0, columnspan=2, padx=10, pady=5, sticky='ew')
        
        self.reg_status_label = tk.Label(reg_frame, text="Status: Ready", 
                                         bg='#2b2b2b', fg='#4CAF50', font=('Arial', 9))
        self.reg_status_label.grid(row=4, column=0, columnspan=2, padx=10, pady=5)
        
        reg_frame.columnconfigure(1, weight=1)
        
        # Recognition section
        recog_frame = tk.LabelFrame(right_frame, text="Face Recognition", 
                                    bg='#2b2b2b', fg='white', font=('Arial', 11, 'bold'))
        recog_frame.pack(fill=tk.X, pady=(0, 15))
        
        tk.Label(recog_frame, text="Threshold:", bg='#2b2b2b', fg='white').grid(
            row=0, column=0, padx=10, pady=5, sticky='w')
        
        self.threshold_var = tk.DoubleVar(value=0.35)
        threshold_scale = tk.Scale(recog_frame, from_=0.0, to=1.0, resolution=0.05,
                                   orient=tk.HORIZONTAL, variable=self.threshold_var,
                                   bg='#2b2b2b', fg='white', highlightthickness=0,
                                   command=self.update_threshold)
        threshold_scale.grid(row=0, column=1, padx=10, pady=5, sticky='ew')
        
        tk.Label(recog_frame, textvariable=self.threshold_var, 
                bg='#2b2b2b', fg='white', font=('Arial', 10, 'bold')).grid(
            row=0, column=2, padx=5, pady=5)
        
        self.recognition_btn = tk.Button(recog_frame, text="🎯 Start Recognition", 
                                        command=self.toggle_recognition,
                                        bg='#9C27B0', fg='white', font=('Arial', 10, 'bold'),
                                        pady=8)
        self.recognition_btn.grid(row=1, column=0, columnspan=3, padx=10, pady=10, sticky='ew')
        
        recog_frame.columnconfigure(1, weight=1)
        
        # Database section
        db_frame = tk.LabelFrame(right_frame, text="Database", 
                                bg='#2b2b2b', fg='white', font=('Arial', 11, 'bold'))
        db_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 15))
        
        # Listbox with scrollbar
        list_frame = tk.Frame(db_frame, bg='#2b2b2b')
        list_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        scrollbar = tk.Scrollbar(list_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.db_listbox = tk.Listbox(list_frame, yscrollcommand=scrollbar.set,
                                     bg='#1a1a1a', fg='white', font=('Arial', 10),
                                     selectmode=tk.SINGLE)
        self.db_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.config(command=self.db_listbox.yview)
                
        # Database buttons
        db_btn_frame = tk.Frame(db_frame, bg='#2b2b2b')
        db_btn_frame.pack(fill=tk.X, padx=10, pady=(0, 10))
        
        tk.Button(db_btn_frame, text="🗑️ Delete", command=self.delete_person,
                 bg='#f44336', fg='white', font=('Arial', 9, 'bold'),
                 pady=5).pack(side=tk.LEFT, padx=5, expand=True, fill=tk.X)
        
        tk.Button(db_btn_frame, text="🔄 Refresh", command=self.update_database_list,
                 bg='#607D8B', fg='white', font=('Arial', 9, 'bold'),
                 pady=5).pack(side=tk.LEFT, padx=5, expand=True, fill=tk.X)
        
        # Status bar
        status_frame = tk.Frame(self.root, bg='#1a1a1a', height=30)
        status_frame.pack(side=tk.BOTTOM, fill=tk.X)
        
        self.status_label = tk.Label(status_frame, text="Status: Initializing...", 
                                     bg='#1a1a1a', fg='#4CAF50', 
                                     font=('Arial', 10), anchor='w')
        self.status_label.pack(side=tk.LEFT, padx=10)
        
        self.fps_label = tk.Label(status_frame, text="FPS: 0", 
                                  bg='#1a1a1a', fg='white', 
                                  font=('Arial', 10), anchor='e')
        self.fps_label.pack(side=tk.RIGHT, padx=10)

        self.update_database_list()

    
    def on_source_change(self, event=None):
        """Handle video source change"""
        if self.source_var.get() == "rtsp":
            self.rtsp_entry.config(state='normal')
        else:
            self.rtsp_entry.config(state='disabled')
    
    def start_video(self):
        """Start video capture"""
        if self.video_running:
            return
        
        # Get video source
        source = self.source_var.get()
        if source == "webcam_0":
            self.video_source = 0
        elif source == "webcam_1":
            self.video_source = 1
        elif source == "rtsp":
            self.video_source = self.rtsp_entry.get().strip()
            if not self.video_source:
                messagebox.showwarning("Error", "Please enter RTSP URL")
                return
        
        # Open video capture
        self.cap = cv2.VideoCapture(self.video_source)
        
        # Optimize for RTSP
        if isinstance(self.video_source, str) and self.video_source.startswith('rtsp'):
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Cannot open video source")
            return
        
        self.video_running = True
        self.start_video_btn.config(state='disabled')
        self.stop_video_btn.config(state='normal')
        self.status_label.config(text="Status: Video running")
        
        # Start video thread
        self.video_thread = threading.Thread(target=self.update_frame, daemon=True)
        self.video_thread.start()
    
    def stop_video(self):
        """Stop video capture"""
        self.video_running = False
        self.recognition_mode = False
        self.registration_mode = False
        
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        
        self.video_label.config(image='', text='Video Feed')
        self.start_video_btn.config(state='normal')
        self.stop_video_btn.config(state='disabled')
        self.recognition_btn.config(text="🎯 Start Recognition")
        self.status_label.config(text="Status: Video stopped")
    
    def update_frame(self):
        """Update video frame (runs in separate thread)"""
        import time
        prev_time = time.time()
        
        while self.video_running:
            ret, frame = self.cap.read()
            if not ret:
                continue
            
            # Detect faces
            faces = self.face_app.get(frame)
            
            # Process frame
            display_frame = self.process_frame(frame, faces)
            
            # Calculate FPS
            curr_time = time.time()
            fps = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
            prev_time = curr_time
            
            # Update UI (must be done in main thread)
            self.root.after(0, self.display_frame, display_frame, fps)
            
            time.sleep(0.01)  # Small delay to reduce CPU usage
    
    def process_frame(self, frame, faces):
        """Process frame and draw overlays"""
        display_frame = frame.copy()
        
        # Registration mode
        if self.registration_mode:
            for face in faces:
                bbox = face.bbox.astype(int)
                cv2.rectangle(display_frame, (bbox[0], bbox[1]), 
                            (bbox[2], bbox[3]), (255, 255, 0), 3)
                
                # Draw info
                cv2.putText(display_frame, "Ready to capture", 
                           (bbox[0], bbox[1] - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            
            # Store faces for capture
            self.current_faces = faces
        
        # Recognition mode
        elif self.recognition_mode:
            for face in faces:
                bbox = face.bbox.astype(int)
                embedding = face.normed_embedding
                
                # Recognize face
                name, confidence = self.recognize_face(embedding)
                
                if name:
                    color = (0, 255, 0)  # Green
                    label = f"{name}: {confidence:.2f}"
                else:
                    color = (0, 0, 255)  # Red
                    label = f"Unknown: {confidence:.2f}"
                
                # Draw bounding box
                cv2.rectangle(display_frame, (bbox[0], bbox[1]), 
                            (bbox[2], bbox[3]), color, 3)
                
                # Draw label with background
                (text_width, text_height), _ = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                cv2.rectangle(display_frame, (bbox[0], bbox[1] - text_height - 10),
                            (bbox[0] + text_width, bbox[1]), color, -1)
                cv2.putText(display_frame, label, (bbox[0], bbox[1] - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Normal mode - just show face detection
        else:
            for face in faces:
                bbox = face.bbox.astype(int)
                cv2.rectangle(display_frame, (bbox[0], bbox[1]), 
                            (bbox[2], bbox[3]), (255, 255, 255), 2)
        
        return display_frame
    
    def display_frame(self, frame, fps):
        """Display frame in GUI (must be called from main thread)"""
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Get container size
        container = self.video_label.master
        container_width = container.winfo_width()
        container_height = container.winfo_height()
        
        if container_width > 1 and container_height > 1:
            # Get original frame dimensions
            h, w = frame_rgb.shape[:2]
            
            # Calculate aspect ratios
            frame_aspect = w / h
            container_aspect = container_width / container_height
            
            # Calculate new dimensions maintaining aspect ratio
            if frame_aspect > container_aspect:
                # Frame is wider than container - fit to width
                new_width = container_width
                new_height = int(container_width / frame_aspect)
            else:
                # Frame is taller than container - fit to height
                new_height = container_height
                new_width = int(container_height * frame_aspect)
            
            # Resize with maintained aspect ratio
            frame_rgb = cv2.resize(frame_rgb, (new_width, new_height), 
                                  interpolation=cv2.INTER_LINEAR)
        
        # Convert to PIL Image
        img = Image.fromarray(frame_rgb)
        imgtk = ImageTk.PhotoImage(image=img)
        
        # Update label
        self.video_label.imgtk = imgtk
        self.video_label.config(image=imgtk)
        
        # Update FPS
        self.fps_label.config(text=f"FPS: {fps:.1f}")
    
    def start_registration(self):
        """Start face registration"""
        name = self.name_entry.get().strip()
        if not name:
            messagebox.showwarning("Error", "Please enter a name")
            return
        
        if not self.video_running:
            messagebox.showwarning("Error", "Please start video first")
            return
        
        # Set registration mode
        self.registration_mode = True
        self.registration_name = name
        self.registration_samples = []
        self.registration_target = self.samples_var.get()
        self.current_faces = []
        
        # Update UI
        self.register_btn.config(state='disabled')
        self.capture_btn.config(state='normal')
        self.name_entry.config(state='disabled')
        
        self.update_registration_status()
        self.status_label.config(text=f"Status: Registering {name}...")
    
    def capture_sample(self):
        """Capture one sample during registration"""
        if not self.registration_mode:
            return
        
        if not hasattr(self, 'current_faces') or len(self.current_faces) == 0:
            messagebox.showwarning("Error", "No face detected! Please position your face in front of camera.")
            return
        
        # Get embedding from first detected face
        face = self.current_faces[0]
        embedding = face.normed_embedding
        self.registration_samples.append(embedding)
        
        self.update_registration_status()
        
        # Check if done
        if len(self.registration_samples) >= self.registration_target:
            self.finish_registration()
    
    def update_registration_status(self):
        """Update registration status label"""
        captured = len(self.registration_samples)
        target = self.registration_target
        self.reg_status_label.config(
            text=f"Status: Captured {captured}/{target} samples",
            fg='#FF9800' if captured < target else '#4CAF50')
    
    def finish_registration(self):
        """Finish registration and save to database"""
        if len(self.registration_samples) > 0:
            # Average all embeddings
            avg_embedding = np.mean(self.registration_samples, axis=0)
            # Re-normalize
            avg_embedding = avg_embedding / np.linalg.norm(avg_embedding)
            
            # Save to database
            self.database[self.registration_name] = avg_embedding
            self.save_database()
            self.update_database_list()
            
            messagebox.showinfo("Success", 
                f"✓ {self.registration_name} registered successfully with {len(self.registration_samples)} samples!")
        
        # Reset registration mode
        self.registration_mode = False
        self.register_btn.config(state='normal')
        self.capture_btn.config(state='disabled')
        self.name_entry.config(state='normal')
        self.name_entry.delete(0, tk.END)
        self.reg_status_label.config(text="Status: Ready", fg='#4CAF50')
        self.status_label.config(text="Status: Registration completed")
    
    def toggle_recognition(self):
        """Toggle recognition mode"""
        if not self.video_running:
            messagebox.showwarning("Error", "Please start video first")
            return
        
        if len(self.database) == 0:
            messagebox.showwarning("Error", "Database is empty! Please register faces first.")
            return
        
        self.recognition_mode = not self.recognition_mode
        
        if self.recognition_mode:
            self.recognition_btn.config(text="⏹ Stop Recognition", bg='#f44336')
            self.status_label.config(text="Status: Recognition active")
        else:
            self.recognition_btn.config(text="🎯 Start Recognition", bg='#9C27B0')
            self.status_label.config(text="Status: Recognition stopped")
    
    def recognize_face(self, embedding):
        """Recognize face using cosine similarity"""
        if len(self.database) == 0:
            return None, 0
        
        max_similarity = 0
        best_match = None
        
        for name, db_embedding in self.database.items():
            # Cosine similarity
            similarity = np.dot(embedding, db_embedding) / (
                np.linalg.norm(embedding) * np.linalg.norm(db_embedding))
            
            if similarity > max_similarity:
                max_similarity = similarity
                best_match = name
        
        # Check threshold
        if max_similarity >= self.threshold:
            return best_match, max_similarity
        else:
            return None, max_similarity
    
    def update_threshold(self, value):
        """Update recognition threshold"""
        self.threshold = float(value)
    
    def update_database_list(self):
        """Update database listbox"""
        self.db_listbox.delete(0, tk.END)
        for i, name in enumerate(self.database.keys(), 1):
            self.db_listbox.insert(tk.END, f"{i}. {name}")
        
        # Update status
        count = len(self.database)
        self.status_label.config(text=f"Status: {count} face(s) in database")
    
    def delete_person(self):
        """Delete selected person from database"""
        selection = self.db_listbox.curselection()
        if not selection:
            messagebox.showwarning("Error", "Please select a person to delete")
            return
        
        # Get name
        item_text = self.db_listbox.get(selection[0])
        name = item_text.split('. ', 1)[1]
        
        # Confirm
        if messagebox.askyesno("Confirm Delete", f"Delete {name} from database?"):
            del self.database[name]
            self.save_database()
            self.update_database_list()
            self.status_label.config(text=f"Status: {name} deleted")
    
    def load_database(self):
        """Load database from JSON"""
        if os.path.exists(self.db_path):
            with open(self.db_path, 'r') as f:
                data = json.load(f)
                return {name: np.array(emb) for name, emb in data.items()}
        return {}
    
    def save_database(self):
        """Save database to JSON"""
        data = {name: emb.tolist() for name, emb in self.database.items()}
        with open(self.db_path, 'w') as f:
            json.dump(data, f, indent=4)
    
    def on_closing(self):
        """Handle window close"""
        self.stop_video()
        self.root.destroy()


def main():
    root = tk.Tk()
    app = FaceRecognitionApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()


if __name__ == "__main__":
    main()