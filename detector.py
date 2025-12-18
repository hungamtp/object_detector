from ultralytics import YOLO
import cv2
import os
os.environ["YOLO_VERBOSE"] = "False"

TARGET_CLASS_ID = 24  # backpack (COCO)

class ShowcaseDetector:
    def __init__(self):
        self.model = YOLO("yolov8n.pt")
        self.model.to("cpu")
        self.counted_ids = set()

    def process_frame(self, frame):
        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=0.4,
            verbose=False
        )

        if results[0].boxes.id is not None:
            for box, obj_id, cls in zip(
                results[0].boxes.xyxy,
                results[0].boxes.id,
                results[0].boxes.cls
            ):
                if int(cls) == TARGET_CLASS_ID:
                    self.counted_ids.add(int(obj_id))

                    x1, y1, x2, y2 = map(int, box)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        frame,
                        f"ID {int(obj_id)}",
                        (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        2
                    )

        count = len(self.counted_ids)

        cv2.putText(
            frame,
            f"Backpack Count: {count}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            3
        )

        return frame, count

    def reset(self):
        self.counted_ids.clear()