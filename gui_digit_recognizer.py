import tkinter as tk
from tkinter import *
import win32gui

from PIL import ImageGrab, Image
import numpy as np
import cv2
import joblib

# Load model
model = joblib.load("mnist_model.pkl")


def preprocess_image(img):

    # Convert to grayscale
    img = img.convert('L')

    # Convert PIL image to numpy array
    img = np.array(img)

    # Invert colors
    img = 255 - img

    # Apply threshold
    _, img = cv2.threshold(
        img,
        100,
        255,
        cv2.THRESH_BINARY
    )

    # Resize to 8x8
    img = cv2.resize(img, (8, 8))

    # Normalize
    img = img.astype('float32')

    img = (img / 255.0) * 16

    # Flatten
    img = img.flatten().reshape(1, -1)

    return img


def predict_digit(img):

    processed = preprocess_image(img)

    prediction = model.predict(processed)[0]

    probability = model.predict_proba(processed)[0]

    confidence = np.max(probability) * 100

    return prediction, confidence


class App(tk.Tk):

    def __init__(self):

        tk.Tk.__init__(self)

        self.title("Handwritten Digit Recognizer")

        self.x = self.y = 0

        # Canvas
        self.canvas = tk.Canvas(
            self,
            width=400,
            height=400,
            bg='white',
            cursor='cross'
        )

        # Label
        self.label = tk.Label(
            self,
            text="Draw Digit",
            font=("Helvetica", 32)
        )

        # Buttons
        self.classify_btn = tk.Button(
            self,
            text="Recognise",
            command=self.classify_handwriting,
            font=("Helvetica", 14)
        )

        self.button_clear = tk.Button(
            self,
            text="Clear",
            command=self.clear_all,
            font=("Helvetica", 14)
        )

        # Layout
        self.canvas.grid(row=0, column=0, pady=2, sticky=W)

        self.label.grid(
            row=0,
            column=1,
            padx=10
        )

        self.classify_btn.grid(
            row=1,
            column=1,
            pady=5
        )

        self.button_clear.grid(
            row=1,
            column=0,
            pady=5
        )

        # Draw
        self.canvas.bind("<B1-Motion>", self.draw_lines)

    def clear_all(self):

        self.canvas.delete("all")

        self.label.configure(text="Draw Digit")

    def classify_handwriting(self):

        HWND = self.canvas.winfo_id()

        rect = win32gui.GetWindowRect(HWND)

        x1, y1, x2, y2 = rect

        rect = (
            x1 + 10,
            y1 + 10,
            x2 - 10,
            y2 - 10
        )

        # Capture image
        img = ImageGrab.grab(rect)

        # Predict
        digit, confidence = predict_digit(img)

        # Display
        self.label.configure(
            text=f"Digit: {digit}\nAccuracy: {confidence:.2f}%"
        )

    def draw_lines(self, event):

        x = event.x
        y = event.y

        r = 12

        self.canvas.create_oval(
            x - r,
            y - r,
            x + r,
            y + r,
            fill='black',
            outline='black'
        )


# Run app
app = App()

mainloop()