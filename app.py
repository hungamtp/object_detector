import tkinter as tk
from tkinter import filedialog
import cv2
from PIL import Image, ImageTk
from detector import ShowcaseDetector

class App:
    def __init__(self, root):
        self.root = root
        self.root.title("YOLOv8 Object Counting Showcase")

        self.detector = ShowcaseDetector()
        self.cap = None
        self.running = False

        self.video_label = tk.Label(root)
        self.video_label.pack()

        control_frame = tk.Frame(root)
        control_frame.pack(pady=10)

        tk.Button(control_frame, text="Open Video", command=self.open_video).pack(side=tk.LEFT, padx=5)
        tk.Button(control_frame, text="Start", command=self.start).pack(side=tk.LEFT, padx=5)
        tk.Button(control_frame, text="Reset Count", command=self.reset_count).pack(side=tk.LEFT, padx=5)

        self.count_label = tk.Label(root, text="Count: 0", font=("Arial", 16))
        self.count_label.pack(pady=5)

    def open_video(self):
        path = filedialog.askopenfilename(
            filetypes=[("Video Files", "*.mp4 *.avi *.mov")]
        )
        if path:
            self.cap = cv2.VideoCapture(path)
            self.running = False
            self.detector.reset()

    def start(self):
        if self.cap is not None:
            self.running = True
            self.update_frame()

    def reset_count(self):
        self.detector.reset()
        self.count_label.config(text="Count: 0")

    def update_frame(self):
        if not self.running or self.cap is None:
            return

        ret, frame = self.cap.read()
        if not ret:
            self.running = False
            return

        frame, count = self.detector.process_frame(frame)
        self.count_label.config(text=f"Count: {count}")

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (800, 500))
        img = Image.fromarray(frame)
        imgtk = ImageTk.PhotoImage(image=img)

        self.video_label.imgtk = imgtk
        self.video_label.config(image=imgtk)

        self.root.after(30, self.update_frame)

root = tk.Tk()
app = App(root)
root.mainloop()