#prep.py

import cv2
import numpy as np

# --- 1) Bild einlesen (Grauwert direkt laden) ---
img = cv2.imread("picture.png", cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError("picture.png nicht gefunden")

# uint8 -> float32 für Berechnungen
gray = img.astype(np.float32)

# --- 2) Schärfen per Faltung ---
# Klassischer 3x3-Schärfekernel
kernel_sharp = np.array([[0, -1,  0],
                         [-1, 5, -1],
                         [0, -1,  0]], dtype=np.float32)

sharpened = cv2.filter2D(gray, ddepth=-1, kernel=kernel_sharp)

# --- 3) Zero-Centering ---
mean_val = sharpened.mean()
zero_centered = sharpened - mean_val

print("Mittelwert vor Zero-Centering:", mean_val)
print("Mittelwert nach Zero-Centering:", zero_centered.mean())

# --- 4) Optional: Speichern des geschärften Graubilds ---
# Für das geschärfte Bild zurück auf 0..255 clippen:
sharpened_clipped = np.clip(sharpened, 0, 255).astype(np.uint8)
cv2.imwrite("picture_grau_scharf.png", sharpened_clipped)

# Zero-centertes Bild kann negativ sein -> nur als .npy speichern!
np.save("picture_zero_centered.npy", zero_centered)

#hier fehlt die skalierung zu 0 255
