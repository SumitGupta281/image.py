import streamlit as st
import cv2
import numpy as np
from PIL import Image
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

st.set_page_config(page_title="Smart Image Analyzer", layout="wide")

# -----------------------------
# HELPER: Extract Dominant Colors
# -----------------------------
def get_dominant_colors(image, k=5):
    img = image.reshape((-1, 3))
    kmeans = KMeans(n_clusters=k, random_state=0).fit(img)
    colors = kmeans.cluster_centers_.astype(int)
    return colors

# -----------------------------
# HELPER: Show Colors as Boxes
# -----------------------------
def show_color_boxes(colors):
    fig, ax = plt.subplots(1, len(colors), figsize=(10, 2))
    for i, col in enumerate(colors):
        ax[i].imshow(np.ones((100, 100, 3), dtype=np.uint8) * col)
        ax[i].axis("off")
    st.pyplot(fig)

# -----------------------------
# SMART COLOR SUGGESTIONS
# -----------------------------
def color_suggestions(colors):
    suggestions = []
    for col in colors:
        r, g, b = col
        brightness = (0.299*r + 0.587*g + 0.114*b)

        if brightness < 100:
            suggestions.append(f"Color {col} is DARK → Best for backgrounds.")
        elif 100 <= brightness <= 180:
            suggestions.append(f"Color {col} is MID-TONE → Good for accents and borders.")
        else:
            suggestions.append(f"Color {col} is BRIGHT → Good for headings or highlights.")
    return suggestions

# -----------------------------
# UI
# -----------------------------
st.title("🎨 Smart Image Analyzer + Color Suggestions")
st.write("Upload an image to view rotations, mirror, grayscale, contours, and smart color recommendation.")

uploaded = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

if uploaded:
    # Read image
    img_pil = Image.open(uploaded)
    img_cv = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

    st.subheader("📌 Original Image")
    st.image(img_pil)

    # -----------------------------------
    # BASIC PROCESSING
    # -----------------------------------
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)

    rot_90  = cv2.rotate(img_cv, cv2.ROTATE_90_CLOCKWISE)
    rot_180 = cv2.rotate(img_cv, cv2.ROTATE_180)
    rot_270 = cv2.rotate(img_cv, cv2.ROTATE_90_COUNTERCLOCKWISE)
    mirror  = cv2.flip(img_cv, 1)

    # -----------------------------------
    # THRESHOLD + CONTOURS
    # -----------------------------------
    ret, thresh = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detected = img_cv.copy()
    cv2.drawContours(detected, contours, -1, (0,255,0), 3)

    # -----------------------------------
    # SHOW RESULTS IN 4 COLUMNS
    # -----------------------------------
    st.subheader("🖼 Processed Outputs")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.image(gray, caption="Grayscale", channels="GRAY")

    with col2:
        st.image(cv2.cvtColor(rot_90, cv2.COLOR_BGR2RGB), caption="Rotate 90°")

    with col3:
        st.image(cv2.cvtColor(rot_180, cv2.COLOR_BGR2RGB), caption="Rotate 180°")

    with col4:
        st.image(cv2.cvtColor(mirror, cv2.COLOR_BGR2RGB), caption="Mirrored")

    st.subheader("🔍 Object Detection")
    st.image(cv2.cvtColor(detected, cv2.COLOR_BGR2RGB), caption="Contours")

    # -----------------------------------
    # DOMINANT COLORS
    # -----------------------------------
    st.subheader("🎨 Dominant Colors (Smart Combination)")
    resized = cv2.resize(img_cv, (200, 200))
    colors = get_dominant_colors(resized, k=5)

    show_color_boxes(colors)

    # -----------------------------------
    # SMART COLOR SUGGESTIONS
    # -----------------------------------
    st.subheader("💡 Smart Color Suggestions (AI Based)")
    tips = color_suggestions(colors)

    for tip in tips:
        st.write("- " + tip)

    # -----------------------------------
    # IMPROVEMENTS
    # -----------------------------------
    st.subheader("✨ What Can Be Improved?")
    st.write("""
    Based on your uploaded image, here are improvements:
    - Try increasing contrast to highlight details.
    - Bright colors work well for headings or UI highlights.
    - Darker tones should be used as backgrounds.
    - Use mid-tone colors for button backgrounds or borders.
    - Ensure complementary color pairs: 
      - Blue + Orange 
      - Red + Green 
      - Yellow + Purple
    """)

