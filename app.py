import streamlit as st
import torch
from PIL import Image
from transformers import (
    MobileNetV2ImageProcessor,
    MobileNetV2ForImageClassification
)

MODEL_NAME = "Kathir56/plant-disease-tamilnadu"
CONFIDENCE_LIMIT = 60

st.set_page_config(
    page_title="Plant Disease Analyzer",
    page_icon="🌱",
    layout="wide"
)

st.markdown("""
<style>
.main-title {
    text-align: center;
    font-size: 42px;
    font-weight: 700;
}

.subtitle {
    text-align: center;
    color: #777;
    font-size: 18px;
    margin-bottom: 30px;
}

.result-card {
    padding: 25px;
    border-radius: 18px;
    border: 1px solid #dddddd;
    margin-top: 15px;
}

.disease-name {
    font-size: 30px;
    font-weight: 700;
}

.info-card {
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #dddddd;
    min-height: 180px;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    processor = MobileNetV2ImageProcessor.from_pretrained(
        MODEL_NAME
    )

    model = MobileNetV2ForImageClassification.from_pretrained(
        MODEL_NAME
    )

    model.eval()

    return processor, model


def get_label(model, index):
    labels = model.config.id2label

    if index in labels:
        return labels[index]

    if str(index) in labels:
        return labels[str(index)]

    return "Unknown"


def clean_label(label):
    return (
        label
        .replace("___", " - ")
        .replace("_", " ")
    )


def get_information(label):

    name = label.lower()

    if "healthy" in name:
        return {
            "symptoms": "No major disease pattern was detected.",
            "causes": "The leaf appears healthy based on the AI prediction.",
            "treatment": "No disease treatment is indicated. Continue normal plant care.",
            "prevention": "Maintain proper watering, sunlight, nutrition and regular monitoring."
        }

    if "late blight" in name or "late_blight" in name:
        return {
            "symptoms": "Dark brown or black irregular patches may appear on leaves.",
            "causes": "A disease that can spread rapidly under cool and wet conditions.",
            "treatment": "Remove severely affected plant material and avoid prolonged leaf wetness.",
            "prevention": "Improve airflow, avoid overhead watering and remove infected debris."
        }

    if "early blight" in name or "early_blight" in name:
        return {
            "symptoms": "Brown circular spots can appear on leaves, sometimes with ring patterns.",
            "causes": "A fungal disease commonly favored by warm and humid conditions.",
            "treatment": "Remove severely affected leaves and improve plant airflow.",
            "prevention": "Avoid overcrowding and remove infected plant debris."
        }

    if "powdery mildew" in name or "powdery_mildew" in name:
        return {
            "symptoms": "White powder-like patches may appear on the leaf surface.",
            "causes": "A fungal disease associated with favorable humidity and temperature conditions.",
            "treatment": "Remove severely affected leaves and improve air circulation.",
            "prevention": "Avoid overcrowding and maintain good airflow."
        }

    if "bacterial spot" in name or "bacterial_spot" in name:
        return {
            "symptoms": "Small dark spots may develop on leaves and fruit.",
            "causes": "A bacterial disease that can spread through moisture and water splash.",
            "treatment": "Remove heavily affected material and avoid overhead watering.",
            "prevention": "Use healthy planting material and maintain good sanitation."
        }

    if "black rot" in name or "black_rot" in name:
        return {
            "symptoms": "Dark brown or black lesions can develop on leaves.",
            "causes": "A fungal disease favored by moisture and infected plant material.",
            "treatment": "Remove infected material and improve airflow.",
            "prevention": "Remove infected debris and maintain good plant hygiene."
        }

    if "leaf scorch" in name or "leaf_scorch" in name:
        return {
            "symptoms": "Brown or dark areas may develop on the leaves.",
            "causes": "The condition may be associated with environmental stress or disease.",
            "treatment": "Remove severely affected leaves and monitor the plant.",
            "prevention": "Maintain appropriate watering and avoid prolonged plant stress."
        }

    if "leaf mold" in name or "leaf_mold" in name:
        return {
            "symptoms": "Yellow patches may appear on leaves with darker growth underneath.",
            "causes": "A fungal disease favored by high humidity.",
            "treatment": "Improve ventilation and reduce leaf wetness.",
            "prevention": "Maintain good airflow and avoid excessive humidity."
        }

    if "mosaic" in name:
        return {
            "symptoms": "Mottled light and dark green patterns and leaf distortion may occur.",
            "causes": "A viral disease that can spread through infected plant material or contact.",
            "treatment": "Severely affected plants may need to be removed.",
            "prevention": "Use clean planting material and disinfect gardening tools."
        }

    return {
        "symptoms": "The AI detected a possible disease pattern on the leaf.",
        "causes": "The exact cause cannot be confirmed from an image prediction alone.",
        "treatment": "Remove severely affected material where appropriate and follow local agricultural guidance.",
        "prevention": "Maintain good plant hygiene, airflow and regular monitoring."
    }


st.markdown(
    '<div class="main-title">🌱 Plant Disease Analyzer</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI-powered plant leaf disease detection</div>',
    unsafe_allow_html=True
)

with st.sidebar:

    st.header("🌿 Dashboard")

    st.write("Upload or capture a clear plant leaf image.")

    st.divider()

    st.subheader("📌 Photo Tips")

    st.write("• Use good lighting")
    st.write("• Keep the leaf clearly visible")
    st.write("• Avoid blurry images")
    st.write("• Try to capture one leaf")

    st.divider()

    st.caption(
        "AI predictions are for screening and educational purposes."
    )


st.header("📷 Upload Plant Leaf")

method = st.radio(
    "Choose image method",
    ["Upload Image", "Camera"],
    horizontal=True
)

image = None

if method == "Upload Image":

    uploaded_file = st.file_uploader(
        "Choose a plant leaf image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")

else:

    camera_file = st.camera_input(
        "Take a picture of the plant leaf"
    )

    if camera_file is not None:
        image = Image.open(camera_file).convert("RGB")


if image is not None:

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("📷 Uploaded Leaf")

        st.image(
            image,
            use_container_width=True
        )

    with col2:

        st.subheader("🔍 AI Analysis")

        analyze = st.button(
            "🌱 Analyze Leaf",
            type="primary",
            use_container_width=True
        )

        if analyze:

            try:

                with st.spinner("Loading AI model..."):

                    processor, model = load_model()

                with st.spinner("Analyzing leaf..."):

                    inputs = processor(
                        images=image,
                        return_tensors="pt"
                    )

                    with torch.no_grad():

                        outputs = model(**inputs)

                    probabilities = torch.softmax(
                        outputs.logits,
                        dim=-1
                    )

                    top_count = min(
                        5,
                        probabilities.shape[1]
                    )

                    values, indices = torch.topk(
                        probabilities,
                        k=top_count,
                        dim=1
                    )

                    confidence = (
                        values[0][0].item() * 100
                    )

                    predicted_index = (
                        indices[0][0].item()
                    )

                    label = get_label(
                        model,
                        predicted_index
                    )

                    st.session_state.result = {
                        "label": label,
                        "confidence": confidence,
                        "values": values[0].tolist(),
                        "indices": indices[0].tolist()
                    }

                st.success("✅ Analysis completed!")

            except Exception as error:

                st.error(
                    "❌ AI model could not analyze this image."
                )

                st.exception(error)


if "result" in st.session_state:

    result = st.session_state.result

    label = result["label"]
    confidence = result["confidence"]

    readable_label = clean_label(label)

    st.divider()

    st.header("🌿 Disease Result")

    st.markdown(
        f"""
        <div class="result-card">
            <div class="disease-name">
                🌿 {readable_label}
            </div>
            <br>
            <b>Confidence:</b> {confidence:.2f}%
        </div>
        """,
        unsafe_allow_html=True
    )

    st.subheader("📊 Confidence")

    st.progress(
        min(int(confidence), 100)
    )

    if confidence < CONFIDENCE_LIMIT:

        st.warning(
            "⚠️ Uncertain — please upload a clearer image."
        )

    elif "healthy" in label.lower():

        st.success(
            "🌱 The AI predicts that this leaf appears healthy."
        )

    else:

        st.warning(
            "🟠 The AI detected a possible disease."
        )


    if confidence >= CONFIDENCE_LIMIT:

        info = get_information(label)

        st.divider()

        st.header("🌿 Disease Information")

        col1, col2 = st.columns(2)

        with col1:

            st.markdown(
                '<div class="info-card">',
                unsafe_allow_html=True
            )

            st.subheader("🔎 Symptoms")

            st.write(
                info["symptoms"]
            )

            st.markdown(
                "</div>",
                unsafe_allow_html=True
            )

        with col2:

            st.markdown(
                '<div class="info-card">',
                unsafe_allow_html=True
            )

            st.subheader("🧬 Causes")

            st.write(
                info["causes"]
            )

            st.markdown(
                "</div>",
                unsafe_allow_html=True
            )

        st.write("")

        col1, col2 = st.columns(2)

        with col1:

            st.markdown(
                '<div class="info-card">',
                unsafe_allow_html=True
            )

            st.subheader("💊 Treatment")

            st.write(
                info["treatment"]
            )

            st.markdown(
                "</div>",
                unsafe_allow_html=True
            )

        with col2:

            st.markdown(
                '<div class="info-card">',
                unsafe_allow_html=True
            )

            st.subheader("🛡️ Prevention")

            st.write(
                info["prevention"]
            )

            st.markdown(
                "</div>",
                unsafe_allow_html=True
            )


    st.divider()

    st.header("📊 Top 5 Predictions")

    for position in range(
        len(result["indices"])
    ):

        index = result["indices"][position]

        probability = (
            result["values"][position] * 100
        )

        try:

            prediction = get_label(
                model,
                index
            )

        except Exception:

            prediction = "Unknown"

        st.write(
            f"**{position + 1}. {clean_label(prediction)}** — "
            f"{probability:.2f}%"
        )


st.divider()

st.markdown(
    """
    <div style="text-align:center">

    🌱 <b>Plant Disease Analyzer</b>

    <br><br>

    AI-assisted plant disease prediction

    <br><br>

    ⚠️ This AI prediction is for screening and educational
    purposes and should not replace professional agricultural advice.

    </div>
    """,
    unsafe_allow_html=True
)