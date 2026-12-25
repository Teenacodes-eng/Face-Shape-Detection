
import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
from collections import Counter
from PIL import Image

# PAGE CONFIG
st.set_page_config(
    page_title="Face Studio",
    page_icon="✨",
    layout="wide"
)

# CUSTOM CSS
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700&display=swap');

html, body, [data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg,#f4eaff 0%,#ffeaf3 50%,#e9e5ff 100%) !important;
}

[data-testid="stHeader"] {
    background: transparent !important;
}

.stApp {
    background: transparent !important;
    font-family: 'Poppins', sans-serif;
}

.block-container {
    max-width: 1200px;
    padding-top: 35px;
    padding-bottom: 50px;
}

header, footer {
    visibility: hidden;
}

h1, h2, h3, p, label {
    font-family: 'Poppins', sans-serif;
}

.hero {
    background: linear-gradient(120deg,#6841a5,#a05db5,#e18caf);
    padding: 42px;
    border-radius: 28px;
    color: white;
    box-shadow: 0 12px 35px rgba(100,60,140,.22);
    margin-bottom: 30px;
}

.hero-tag {
    font-size: 12px;
    letter-spacing: 3px;
    color: #ffe9f7;
    font-weight: 700;
}

.hero h1 {
    font-family: 'Playfair Display', serif;
    color: white !important;
    font-size: 48px;
    margin: 12px 0;
}

.hero p {
    color: #fff1fa !important;
    font-size: 15px;
}

.section-heading {
    font-family: 'Playfair Display', serif;
    font-size: 29px;
    font-weight: 700;
    color: #593a7a;
    margin-top: 28px;
}

.section-description {
    color: #887394;
    font-size: 13px;
    margin-bottom: 18px;
}

[data-testid="stCameraInput"] {
    background: rgba(255,255,255,.88) !important;
    border: 2px solid #e8d8f3 !important;
    border-radius: 20px !important;
    padding: 13px !important;
    box-shadow: 0 8px 24px rgba(100,70,130,.08);
}

[data-testid="stCameraInput"] button {
    background: #7951a4 !important;
    color: white !important;
    border-radius: 12px !important;
    border: none !important;
}

.stButton > button {
    background: linear-gradient(100deg,#7045a1,#c16da7) !important;
    color: white !important;
    border: none !important;
    border-radius: 15px !important;
    height: 52px !important;
    font-weight: 700 !important;
    font-size: 15px !important;
    box-shadow: 0 7px 20px rgba(120,70,150,.22);
}

.stButton > button:hover {
    background: linear-gradient(100deg,#593481,#a64d8e) !important;
    color: white !important;
    transform: translateY(-2px);
}

.result-card {
    background: linear-gradient(120deg,#7045a1,#a85eae,#dc87ad);
    color: white;
    padding: 35px;
    border-radius: 25px;
    text-align: center;
    box-shadow: 0 10px 30px rgba(110,70,150,.2);
}

.result-card h2 {
    color: white !important;
    font-family: 'Playfair Display', serif;
    font-size: 42px;
    margin: 10px;
}

.result-card p {
    color: #fff0fa !important;
}

.metric-card {
    background: white;
    border: 1px solid #eadcf4;
    border-radius: 18px;
    padding: 22px 12px;
    text-align: center;
    box-shadow: 0 6px 20px rgba(100,70,130,.07);
    min-height: 105px;
}

.metric-title {
    color: #987da8;
    font-size: 12px;
}

.metric-number {
    color: #714a99;
    font-size: 25px;
    font-weight: 800;
    margin-top: 8px;
}

div[data-testid="stAlert"] {
    border-radius: 14px;
}

.footer {
    text-align: center;
    color: #947ba5;
    font-size: 12px;
    padding: 30px 0;
}
</style>
""", unsafe_allow_html=True)


# FACE ANALYSIS FUNCTION
def analyze_photo(photo):

    image = Image.open(photo).convert("RGB")
    img = np.array(image)

    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5
    ) as face_mesh:

        results = face_mesh.process(img)

    if not results.multi_face_landmarks:
        return None, None, None

    landmarks = results.multi_face_landmarks[0].landmark

    h, w, _ = img.shape

    def point(index):
        return np.array([
            landmarks[index].x * w,
            landmarks[index].y * h
        ])

    forehead = np.linalg.norm(point(103) - point(332))
    cheek = np.linalg.norm(point(234) - point(454))
    jaw = np.linalg.norm(point(172) - point(397))
    length = np.linalg.norm(point(10) - point(152))

    if min(forehead, cheek, jaw, length) <= 0:
        return None, None, None

    # APPROXIMATE FACE SHAPE
    cheek_ratio = cheek / length
    jaw_ratio = jaw / cheek
    forehead_ratio = forehead / cheek

    if jaw_ratio > 0.88 and cheek_ratio > 0.72:
        shape = "Square"
    elif cheek_ratio > 0.79 and jaw_ratio < 0.82:
        shape = "Round"
    elif forehead_ratio > 1.08 and jaw_ratio < 0.78:
        shape = "Heart"
    elif cheek > forehead and cheek > jaw * 1.10:
        shape = "Diamond"
    else:
        shape = "Oval"

    measurements = {
        "Forehead": round(forehead, 1),
        "Cheekbones": round(cheek, 1),
        "Jawline": round(jaw, 1),
        "Face Length": round(length, 1)
    }

    # DRAW LANDMARKS
    output = img.copy()

    for landmark in landmarks:
        x = int(landmark.x * w)
        y = int(landmark.y * h)
        cv2.circle(output, (x, y), 1, (190, 100, 190), -1)

    return shape, measurements, output


# HEADER
st.markdown("""
<div class="hero">
    <div class="hero-tag">✦ YOUR PERSONAL BEAUTY SPACE</div>
    <h1>Face Studio ✨</h1>
    <p>Discover your face shape and explore your unique facial features.</p>
</div>
""", unsafe_allow_html=True)


# INTRODUCTION
st.markdown("""
<div class="section-heading">Let's Analyze Your Face</div>
<div class="section-description">
Capture three clear front-facing photos for a more consistent estimate.
</div>
""", unsafe_allow_html=True)


# PHOTO CAPTURE
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("### 🌸 Photo 01")
    st.caption("Front-facing photo")
    photo1 = st.camera_input("Capture first photo", key="photo1")

with col2:
    st.markdown("### 💜 Photo 02")
    st.caption("Keep a natural expression")
    photo2 = st.camera_input("Capture second photo", key="photo2")

with col3:
    st.markdown("### 🌷 Photo 03")
    st.caption("Keep your face clearly visible")
    photo3 = st.camera_input("Capture third photo", key="photo3")


# ANALYZE BUTTON
st.markdown("<br>", unsafe_allow_html=True)

left, middle, right = st.columns([1, 2, 1])

with middle:
    analyze = st.button(
        "✨ ANALYZE MY FACE",
        use_container_width=True
    )


# CAMERA RESULTS
if analyze:

    photos = [photo1, photo2, photo3]

    if not all(photos):
        st.warning("Please capture all three photos first.")

    else:
        shapes = []
        measurements_list = []
        images = []

        with st.spinner("✨ Analyzing your facial features..."):

            for photo in photos:

                shape, measurements, output = analyze_photo(photo)

                if shape is not None:
                    shapes.append(shape)
                    measurements_list.append(measurements)
                    images.append(output)

        if not shapes:

            st.error("No face detected. Please try again with clear photos.")

        else:

            counts = Counter(shapes)
            common = counts.most_common()

            st.markdown("""
            <div class="section-heading">Your Analysis Result</div>
            """, unsafe_allow_html=True)

            if len(common) > 1 and common[0][1] == common[1][1]:

                st.warning(
                    "Your photos gave different results. "
                    "Please try again with clear front-facing photos."
                )

            else:

                final_shape = common[0][0]
                agreement = round(common[0][1] / len(shapes) * 100)

                st.markdown(f"""
                <div class="result-card">
                    <div style="letter-spacing:3px;font-size:12px;">
                        YOUR ESTIMATED FACE SHAPE
                    </div>
                    <h2>{final_shape}</h2>
                    <p>Your facial proportions most closely match this shape.</p>
                </div>
                """, unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)

                # SUMMARY CARDS
                a, b = st.columns(2)

                with a:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-title">PHOTO AGREEMENT</div>
                        <div class="metric-number">{agreement}%</div>
                    </div>
                    """, unsafe_allow_html=True)

                with b:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-title">PHOTOS ANALYZED</div>
                        <div class="metric-number">{len(shapes)}/3</div>
                    </div>
                    """, unsafe_allow_html=True)

                # MEASUREMENTS
                st.markdown("""
                <div class="section-heading">Your Facial Measurements</div>
                <div class="section-description">
                Approximate measurements from detected facial landmarks.
                </div>
                """, unsafe_allow_html=True)

                reference = measurements_list[0]

                averages = {
                    key: round(
                        float(np.median([m[key] for m in measurements_list])),
                        1
                    )
                    for key in reference
                }

                metric_cols = st.columns(4)

                for col, (key, value) in zip(metric_cols, averages.items()):

                    with col:
                        st.markdown(f"""
                        <div class="metric-card">
                            <div class="metric-title">{key}</div>
                            <div class="metric-number">{value}</div>
                            <div class="metric-title">Approx. pixels</div>
                        </div>
                        """, unsafe_allow_html=True)

                # PREVIEW
                st.markdown("""
                <div class="section-heading">Face Landmark Preview</div>
                """, unsafe_allow_html=True)

                preview_cols = st.columns(len(images))

                for col, image in zip(preview_cols, images):
                    with col:
                        st.image(image, use_container_width=True)

                st.info(
                    "Note: Face shape is an approximate estimate based on "
                    "facial landmarks. Photo agreement is not model accuracy."
                )


# GALLERY PHOTO ANALYSIS - AT THE END
st.markdown("""
<div class="section-heading">📸 Analyze from Gallery</div>
<div class="section-description">
Upload a photo from your device gallery to analyze your face.
</div>
""", unsafe_allow_html=True)

gallery_photo = st.file_uploader(
    "Choose a face photo",
    type=["jpg", "jpeg", "png"],
    key="gallery_photo"
)

if gallery_photo is not None:

    gallery_image = Image.open(gallery_photo).convert("RGB")

    st.image(
        gallery_image,
        caption="Uploaded Gallery Photo",
        width=300
    )

    if st.button("✨ ANALYZE GALLERY PHOTO", use_container_width=True):

        with st.spinner("Analyzing gallery photo..."):

            shape, measurements, output = analyze_photo(gallery_photo)

        if shape is None:

            st.error(
                "No face detected. Please upload a clear front-facing photo."
            )

        else:

            st.markdown(f"""
            <div class="result-card">
                <div style="letter-spacing:3px;font-size:12px;">
                    GALLERY PHOTO RESULT
                </div>
                <h2>{shape}</h2>
                <p>Your estimated face shape from the uploaded photo.</p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("""
            <div class="section-heading">Facial Measurements</div>
            """, unsafe_allow_html=True)

            cols = st.columns(4)

            for col, (key, value) in zip(cols, measurements.items()):

                with col:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-title">{key}</div>
                        <div class="metric-number">{value}</div>
                        <div class="metric-title">Approx. pixels</div>
                    </div>
                    """, unsafe_allow_html=True)

            st.markdown("""
            <div class="section-heading">Face Landmark Preview</div>
            """, unsafe_allow_html=True)

            st.image(output, use_container_width=True)

            st.info(
                "Note: Gallery analysis is an approximate estimate "
                "based on facial landmarks."
            )


# FOOTER
st.markdown("""
<div class="footer">
    ✨ FACE STUDIO · DISCOVER YOUR UNIQUE FEATURES ✨
</div>
""", unsafe_allow_html=True)


