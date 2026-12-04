"""
CODE 2 - MAIN
AI Fruit & Vegetable Nutrition Estimator
Arduino Serial Trigger Version (CLIP zero-shot, no dataset needed)

Run train_model.py once first (builds model/clip_labels.pt).

Arduino sends "0" -> capture webcam image and analyze

Keyboard (click the camera window first):
    g     -> enter portion size in grams
    n     -> enter number of pieces
    1-5   -> select another prediction
    q/ESC -> quit

Install:
    pip install opencv-python pillow transformers torch pyserial
"""

import time

import cv2
import serial
import serial.tools.list_ports
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

# ============================================================
# SETTINGS
# ============================================================

SERIAL_PORT = "COM17"     # set to None to auto-detect the Arduino
BAUD_RATE = 9600
CAMERA_INDEX = 0
MIN_CONFIDENCE = 0.15     # below this, result is treated as "not sure"
LABELS_PATH = "model/clip_labels.pt"

# ============================================================
# NUTRITION DATA  (per 100 g: kcal, protein, carbs, fat, fiber, piece_g)
# ============================================================

FRUITS = {
    "apple": (52, 0.3, 13.8, 0.2, 2.4, 182),
    "banana": (89, 1.1, 22.8, 0.3, 2.6, 118),
    "orange": (47, 0.9, 11.8, 0.1, 2.4, 131),
    "tangerine": (53, 0.8, 13.3, 0.3, 1.8, 88),
    "mango": (60, 0.8, 15.0, 0.4, 1.6, 200),
    "grapes": (69, 0.7, 18.1, 0.2, 0.9, 150),
    "strawberry": (32, 0.7, 7.7, 0.3, 2.0, 150),
    "blueberry": (57, 0.7, 14.5, 0.3, 2.4, 148),
    "raspberry": (52, 1.2, 11.9, 0.7, 6.5, 125),
    "blackberry": (43, 1.4, 9.6, 0.5, 5.3, 144),
    "cranberry": (46, 0.4, 12.2, 0.1, 4.6, 100),
    "gooseberry": (44, 0.9, 10.2, 0.6, 4.3, 100),
    "pineapple": (50, 0.5, 13.1, 0.1, 1.4, 165),
    "watermelon": (30, 0.6, 7.6, 0.2, 0.4, 280),
    "cantaloupe": (34, 0.8, 8.2, 0.2, 0.9, 177),
    "honeydew melon": (36, 0.5, 9.1, 0.1, 0.8, 170),
    "papaya": (43, 0.5, 10.8, 0.3, 1.7, 140),
    "pear": (57, 0.4, 15.2, 0.1, 3.1, 178),
    "peach": (39, 0.9, 9.5, 0.3, 1.5, 150),
    "plum": (46, 0.7, 11.4, 0.3, 1.4, 66),
    "apricot": (48, 1.4, 11.1, 0.4, 2.0, 35),
    "cherry": (63, 1.1, 16.0, 0.2, 2.1, 138),
    "kiwi": (61, 1.1, 14.7, 0.5, 3.0, 69),
    "pomegranate": (83, 1.7, 18.7, 1.2, 4.0, 174),
    "lemon": (29, 1.1, 9.3, 0.3, 2.8, 58),
    "lime": (30, 0.7, 10.5, 0.2, 2.8, 67),
    "grapefruit": (42, 0.8, 10.7, 0.1, 1.6, 230),
    "guava": (68, 2.6, 14.3, 1.0, 5.4, 55),
    "lychee": (66, 0.8, 16.5, 0.4, 1.3, 100),
    "coconut": (354, 3.3, 15.2, 33.5, 9.0, 45),
    "avocado": (160, 2.0, 8.5, 14.7, 6.7, 150),
    "fig": (74, 0.8, 19.2, 0.3, 2.9, 50),
    "dates": (282, 2.5, 75.0, 0.4, 8.0, 24),
    "jackfruit": (95, 1.7, 23.3, 0.6, 1.5, 165),
    "dragon fruit": (60, 1.2, 13.0, 0.0, 3.0, 200),
    "passion fruit": (97, 2.2, 23.4, 0.7, 10.4, 50),
    "custard apple": (94, 2.1, 23.6, 0.3, 4.4, 150),
    "sapota": (83, 0.4, 20.0, 1.1, 5.3, 170),
    "persimmon": (70, 0.6, 18.6, 0.2, 3.6, 168),
    "star fruit": (31, 1.0, 6.7, 0.3, 2.8, 91),
}

VEGETABLES = {
    "potato": (77, 2.0, 17.5, 0.1, 2.2, 170),
    "sweet potato": (86, 1.6, 20.1, 0.1, 3.0, 130),
    "tomato": (18, 0.9, 3.9, 0.2, 1.2, 123),
    "onion": (40, 1.1, 9.3, 0.1, 1.7, 110),
    "garlic": (149, 6.4, 33.1, 0.5, 2.1, 5),
    "ginger": (80, 1.8, 17.8, 0.8, 2.0, 10),
    "carrot": (41, 0.9, 9.6, 0.2, 2.8, 61),
    "cucumber": (15, 0.7, 3.6, 0.1, 0.5, 100),
    "broccoli": (34, 2.8, 6.6, 0.4, 2.6, 91),
    "cauliflower": (25, 1.9, 5.0, 0.3, 2.0, 100),
    "cabbage": (25, 1.3, 5.8, 0.1, 2.5, 89),
    "red cabbage": (31, 1.4, 7.4, 0.2, 2.1, 89),
    "brussels sprouts": (43, 3.4, 9.0, 0.3, 3.8, 88),
    "spinach": (23, 2.9, 3.6, 0.4, 2.2, 30),
    "lettuce": (15, 1.4, 2.9, 0.2, 1.3, 50),
    "kale": (49, 4.3, 8.8, 0.9, 3.6, 67),
    "bok choy": (13, 1.5, 2.2, 0.2, 1.0, 70),
    "coriander leaves": (23, 2.1, 3.7, 0.5, 2.8, 10),
    "bell pepper": (31, 1.0, 6.0, 0.3, 2.1, 120),
    "green chili": (40, 2.0, 8.8, 0.4, 1.5, 45),
    "eggplant": (25, 1.0, 5.9, 0.2, 3.0, 82),
    "zucchini": (17, 1.2, 3.1, 0.3, 1.0, 196),
    "pumpkin": (26, 1.0, 6.5, 0.1, 0.5, 116),
    "okra": (33, 1.9, 7.5, 0.2, 3.2, 100),
    "green beans": (31, 1.8, 7.0, 0.2, 2.7, 100),
    "green peas": (81, 5.4, 14.5, 0.4, 5.7, 80),
    "corn": (86, 3.3, 19.0, 1.4, 2.7, 90),
    "beetroot": (43, 1.6, 9.6, 0.2, 2.8, 100),
    "radish": (16, 0.7, 3.4, 0.1, 1.6, 50),
    "turnip": (28, 0.9, 6.4, 0.1, 1.8, 122),
    "celery": (14, 0.7, 3.0, 0.2, 1.6, 40),
    "asparagus": (20, 2.2, 3.9, 0.1, 2.1, 90),
    "mushroom": (22, 3.1, 3.3, 0.3, 1.0, 70),
    "bitter gourd": (17, 1.0, 3.7, 0.2, 2.8, 100),
    "bottle gourd": (14, 0.6, 3.4, 0.0, 0.5, 100),
    "drumstick": (37, 2.1, 8.5, 0.2, 3.2, 100),
    "leek": (61, 1.5, 14.2, 0.3, 1.8, 89),
    "artichoke": (47, 3.3, 10.5, 0.2, 5.4, 120),
    "fennel": (31, 1.2, 7.3, 0.2, 3.1, 87),
    "parsnip": (75, 1.2, 18.0, 0.3, 4.9, 100),
    "yam": (118, 1.5, 27.9, 0.2, 4.1, 100),
    "cassava": (160, 1.4, 38.0, 0.3, 1.8, 100),
    "taro": (112, 1.5, 26.5, 0.2, 4.1, 100),
    "spring onion": (32, 1.8, 7.3, 0.2, 2.6, 15),
    "raw banana": (122, 1.3, 31.9, 0.4, 2.3, 100),
}

# Labels that mean "no food in view" (not in the nutrition table)
NON_FOOD_LABELS = ["empty background", "a human hand", "an empty table", "a blank wall"]

NUTRITION = {}
for _name, _vals in FRUITS.items():
    NUTRITION[_name] = {"type": "fruit", "vals": _vals}
for _name, _vals in VEGETABLES.items():
    NUTRITION[_name] = {"type": "vegetable", "vals": _vals}

# ============================================================
# NUTRITION CALCULATION
# ============================================================

def compute_result(label, score, grams=None, pieces=None):
    kcal, protein, carbs, fat, fiber, piece_g = NUTRITION[label]["vals"]

    if grams is not None:
        source = "user-provided grams"
    elif pieces is not None:
        grams = pieces * piece_g
        source = f"{pieces:g} piece(s) x {piece_g} g"
    else:
        grams = piece_g
        source = "typical single serving"

    factor = grams / 100.0
    return {
        "label": label,
        "type": NUTRITION[label]["type"],
        "confidence": score * 100,
        "grams": grams,
        "source": source,
        "kcal": kcal * factor,
        "protein": protein * factor,
        "carbs": carbs * factor,
        "fat": fat * factor,
        "fiber": fiber * factor,
    }

# ============================================================
# OUTPUT
# ============================================================

def print_result(result, predictions):
    print("\n" + "=" * 60)
    print("TOP GUESSES")
    print("-" * 60)
    for i, p in enumerate(predictions, 1):
        print(f"{i}. {p['label']:<22}{p['score'] * 100:5.1f}%")

    print()
    print(f"Recognized : {result['label']} ({result['type']})")
    print(f"Confidence : {result['confidence']:.1f}%")
    print(f"Portion    : {result['grams']:.0f} g  [{result['source']}]")
    print(f"Calories   : {result['kcal']:.0f} kcal")
    print(f"Protein    : {result['protein']:.1f} g")
    print(f"Carbs      : {result['carbs']:.1f} g")
    print(f"Fat        : {result['fat']:.1f} g")
    print(f"Fiber      : {result['fiber']:.1f} g")
    print("=" * 60)


def put_text(frame, text, pos, scale, color, thickness=2):
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, thickness, cv2.LINE_AA)


def draw_overlay(frame, result):
    lines = [
        f"{result['label']} ({result['confidence']:.0f}%)",
        f"Weight: {result['grams']:.0f} g",
        f"Calories: {result['kcal']:.0f} kcal",
        f"Protein: {result['protein']:.1f}g",
        f"Carbs: {result['carbs']:.1f}g",
        f"Fat: {result['fat']:.1f}g",
        f"Fiber: {result['fiber']:.1f}g",
    ]
    y = 30
    for line in lines:
        put_text(frame, line, (10, y), 0.65, (0, 255, 0))
        y += 28

# ============================================================
# CLASSIFICATION (CLIP + pre-computed label embeddings)
# ============================================================

def load_classifier(device):
    data = torch.load(LABELS_PATH, map_location=device)
    model = CLIPModel.from_pretrained(data["model_name"]).to(device).eval()
    processor = CLIPProcessor.from_pretrained(data["model_name"])
    return {
        "model": model,
        "processor": processor,
        "labels": data["labels"],
        "text_emb": data["text_embeddings"].to(device),
        "scale": data["logit_scale"],
        "device": device,
    }


def classify(clf, pil_image):
    """Returns (top-5 food predictions, is_food)."""
    inputs = clf["processor"](images=pil_image, return_tensors="pt").to(clf["device"])
    with torch.no_grad():
        feats = clf["model"].get_image_features(**inputs)
        if not torch.is_tensor(feats):
            feats = feats.pooler_output
        feats = feats / feats.norm(dim=-1, keepdim=True)
        probs = (clf["scale"] * feats @ clf["text_emb"].T).softmax(dim=-1)[0].cpu()

    order = probs.argsort(descending=True).tolist()
    raw = [{"label": clf["labels"][i], "score": float(probs[i])} for i in order]

    is_food = raw[0]["label"] in NUTRITION
    foods = [p for p in raw if p["label"] in NUTRITION][:5]
    return foods, is_food

# ============================================================
# SERIAL HELPERS
# ============================================================

def find_arduino_port():
    for p in serial.tools.list_ports.comports():
        desc = f"{p.description} {p.manufacturer}".lower()
        if any(k in desc for k in ("arduino", "ch340", "usb serial", "wch")):
            return p.device
    return None


def open_arduino():
    port = SERIAL_PORT or find_arduino_port()
    if port is None:
        raise serial.SerialException("No Arduino found. Set SERIAL_PORT manually.")
    ser = serial.Serial(port, BAUD_RATE, timeout=0.05)
    time.sleep(2)               # Arduino resets when the port opens
    ser.reset_input_buffer()
    print(f"Arduino connected on {port}")
    return ser


def trigger_received(arduino):
    """Read ALL waiting lines. True if any line was '0'."""
    triggered = False
    try:
        while arduino.in_waiting > 0:
            line = arduino.readline().decode("utf-8", errors="ignore").strip()
            if line:
                print(f"Arduino Serial Received: {line}")
            if line == "0":
                triggered = True
    except (serial.SerialException, OSError):
        print("Arduino disconnected.")
        raise
    return triggered

# ============================================================
# MAIN
# ============================================================

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Loading CLIP model and label embeddings...")
    try:
        clf = load_classifier(device)
    except FileNotFoundError:
        print(f"ERROR: '{LABELS_PATH}' not found. Run train_model.py first.")
        return

    if set(clf["labels"]) != set(NUTRITION) | set(NON_FOOD_LABELS):
        print("WARNING: food list changed since training. Run train_model.py again.")

    try:
        arduino = open_arduino()
    except serial.SerialException as e:
        print("\nERROR: Arduino serial connection failed.")
        print(e)
        print("Check SERIAL_PORT (e.g. COM3, COM4, COM5) and close the Arduino Serial Monitor.")
        return

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        arduino.close()
        return

    print("\n" + "=" * 46)
    print("FRUIT & VEGETABLE NUTRITION ESTIMATOR")
    print("=" * 46)
    print(f"Fruits: {len(FRUITS)} | Vegetables: {len(VEGETABLES)}")
    print("Trigger: Arduino sends 0")
    print("g: grams | n: pieces | 1-5: select | q/ESC: quit")
    print("=" * 46 + "\n")

    last_result = None
    last_predictions = None
    status_msg = ""
    status_until = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("ERROR reading webcam.")
                break

            view = frame.copy()
            put_text(view, "Arduino: SEND 0 TO CAPTURE",
                     (10, view.shape[0] - 45), 0.65, (0, 255, 255))
            put_text(view, "g: grams | n: pieces | 1-5: select | q: quit",
                     (10, view.shape[0] - 15), 0.5, (255, 255, 255), 1)

            if last_result:
                draw_overlay(view, last_result)
            if status_msg and time.time() < status_until:
                put_text(view, status_msg, (10, view.shape[0] - 80), 0.65, (0, 0, 255))

            cv2.imshow("Fruit & Veg Nutrition Estimator", view)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break

            # ---------------- Arduino trigger ----------------
            try:
                triggered = trigger_received(arduino)
            except (serial.SerialException, OSError):
                break

            if triggered:
                print("\nCapturing image and analyzing with CLIP...")
                pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

                try:
                    predictions, is_food = classify(clf, pil_image)
                    top = predictions[0]

                    if not is_food or top["score"] < MIN_CONFIDENCE:
                        print("No clear fruit/vegetable detected. Try again.")
                        status_msg = "No clear fruit/vegetable detected"
                        status_until = time.time() + 3
                        # keep showing the guesses so the user can still pick one
                        last_predictions = predictions
                    else:
                        last_predictions = predictions
                        last_result = compute_result(top["label"], top["score"])
                        print_result(last_result, last_predictions)
                except Exception as e:
                    print("AI analysis error:", e)

                # Discard any extra "0"s that arrived while CLIP was running
                arduino.reset_input_buffer()
                continue

            # ---------------- Keyboard: pick prediction ----------------
            if key in (ord("1"), ord("2"), ord("3"), ord("4"), ord("5")) and last_predictions:
                index = key - ord("1")
                if index < len(last_predictions):
                    p = last_predictions[index]
                    last_result = compute_result(p["label"], p["score"])
                    print_result(last_result, last_predictions)

            # ---------------- Keyboard: grams ----------------
            elif key == ord("g") and last_result:
                try:
                    grams = float(input(f"Portion size in grams for '{last_result['label']}': "))
                    if grams <= 0:
                        raise ValueError
                    last_result = compute_result(
                        last_result["label"], last_result["confidence"] / 100, grams=grams)
                    print_result(last_result, last_predictions)
                except ValueError:
                    print("Invalid number.")
                arduino.reset_input_buffer()

            # ---------------- Keyboard: pieces ----------------
            elif key == ord("n") and last_result:
                try:
                    pieces = float(input(f"How many pieces of '{last_result['label']}'? "))
                    if pieces <= 0:
                        raise ValueError
                    last_result = compute_result(
                        last_result["label"], last_result["confidence"] / 100, pieces=pieces)
                    print_result(last_result, last_predictions)
                except ValueError:
                    print("Invalid number.")
                arduino.reset_input_buffer()

    finally:
        cap.release()
        arduino.close()
        cv2.destroyAllWindows()
        print("\nProgram stopped.")


if __name__ == "__main__":
    main()
