
import cv2
import time
import queue
import threading
import ollama

from ultralytics import YOLO


# CONFIGURATION
CAMERA_ID = 0
YOLO_FPS = 10
OLLAMA_COOLDOWN = 10

MODEL_NAME = "lfm3-omni"


# SHARED DATA
frame_queue = queue.Queue(maxsize=1)
event_queue = queue.Queue(maxsize=1)
result_queue = queue.Queue(maxsize=5)
display_queue = queue.Queue(maxsize=1)

running = threading.Event()
running.set()


# UTILITY: Replace old item in a queue
def put_latest(q, item):

    try:
        q.put_nowait(item)

    except queue.Full:

        try:
            q.get_nowait()
        except queue.Empty:
            pass

        try:
            q.put_nowait(item)
        except queue.Full:
            pass


# THREAD 1: CAMERA
def camera_worker():

    #cap = cv2.VideoCapture(CAMERA_ID)
    RTSP_URL = "rtsp://192.168.1.19/live/ch00_1"

    cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)

    if not cap.isOpened():
        result_queue.put({"error": "Camera unavailable"})
        running.clear()
        return

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    while running.is_set():

        ret, frame = cap.read()

        if not ret:
            continue

        put_latest(frame_queue, frame)

    cap.release()


# THREAD 2: YOLO
def yolo_worker():

    model = YOLO("yolo26n.pt")

    interval = 1.0 / YOLO_FPS
    last_analysis = 0

    while running.is_set():

        try:
            frame = frame_queue.get(timeout=0.5)
        except queue.Empty:
            continue

        now = time.perf_counter()

        if now - last_analysis < interval:
            continue

        last_analysis = now

        results = model(
            frame,
            imgsz=640,
            conf=0.35,
            classes=[0, 2],  # Person and car
            verbose=False
        )

        detections = results[0].boxes

        persons = [
            box for box in detections
            if int(box.cls[0]) == 0
        ]

        # Annotated image with boxes and labels
        annotated_frame = results[0].plot()

        # Send annotated frame to display
        put_latest(display_queue, annotated_frame)

        # Trigger Ollama only when people are detected
        if persons:

            print(f"[YOLO] Personas detectadas: {len(persons)}")

            event = {
                "frame": frame.copy(),
                "timestamp": time.time(),
                "persons": len(persons)
            }

            put_latest(event_queue, event)


# THREAD 3: OLLAMA

def ollama_worker():

    last_analysis = 0

    while running.is_set():

        try:
            event = event_queue.get(timeout=0.5)
        except queue.Empty:
            continue

        now = time.time()

        if now - last_analysis < OLLAMA_COOLDOWN:
            print("[OLLAMA] Evento descartado por cooldown")
            continue

        last_analysis = now

        try:

            print("[OLLAMA] Codificando imagen...")

            success, encoded_image = cv2.imencode(
                ".jpg",
                event["frame"]
            )

            if not success:
                print("[OLLAMA] Error codificando imagen")
                continue

            image_bytes = encoded_image.tobytes()

            print("[OLLAMA] Consultando modelo...")

            response = ollama.chat(
                model=MODEL_NAME,
                messages=[
                    {
                        "role": "user",
                        "content": (
                            "Describe brevemente la escena. "
                            "¿Hay alguna situación que pueda "
                            "representar un riesgo para el vehículo?"
                        ),
                        "images": [image_bytes]
                    }
                ]
            )

            answer = response.message.content

            print("\n========== RESPUESTA OLLAMA ==========")
            print(answer)
            print("======================================\n")

            result_queue.put({
                "timestamp": event["timestamp"],
                "response": answer
            })

        except Exception as error:

            print("[OLLAMA ERROR]", repr(error))

            result_queue.put({
                "error": str(error)
            })



# START THREADS
threads = [
    threading.Thread(target=camera_worker, daemon=True),
    threading.Thread(target=yolo_worker, daemon=True),
    threading.Thread(target=ollama_worker, daemon=True)
]

for thread in threads:
    thread.start()


# MAIN THREAD: VIDEO DISPLAY
try:

    while running.is_set():

        try:
            display_frame = display_queue.get(timeout=0.1)

            cv2.imshow(
                "YOLO Monitoring",
                display_frame
            )

        except queue.Empty:
            pass

        while True:

            try:
                result = result_queue.get_nowait()
                print("RESULT:", result)

            except queue.Empty:
                break

        if cv2.waitKey(1) & 0xFF == 27:
            break

finally:

    running.clear()

    for thread in threads:
        thread.join(timeout=2)

    cv2.destroyAllWindows()
