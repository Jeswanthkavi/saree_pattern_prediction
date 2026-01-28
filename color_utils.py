from PIL import Image
import numpy as np
from sklearn.cluster import KMeans

def get_dominant_color(image_path, k=3):
    img = Image.open(image_path).convert("RGB")
    img = img.resize((100, 100))
    pixels = np.array(img).reshape(-1, 3)

    kmeans = KMeans(n_clusters=k, n_init=10)
    kmeans.fit(pixels)

    counts = np.bincount(kmeans.labels_)
    dominant = kmeans.cluster_centers_[counts.argmax()]
    return tuple(dominant.astype(int))

def color_name(rgb):
    r, g, b = rgb

    if r > 200 and g < 80 and b < 80:
        return "Red"
    if r > 200 and g > 150 and b < 80:
        return "Orange"
    if r > 200 and g > 200 and b < 100:
        return "Yellow"
    if g > r and g > b:
        return "Green"
    if b > r and b > g:
        return "Blue"
    if r > 150 and b > 150:
        return "Purple"
    if r > 200 and g > 200 and b > 200:
        return "White"
    if r < 60 and g < 60 and b < 60:
        return "Black"
    if abs(r-g) < 20 and abs(g-b) < 20:
        return "Gray"

    return "Brown"
