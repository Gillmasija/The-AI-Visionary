
import streamlit as st
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration

st.set_page_config(page_title="The AI Visionary", page_icon="👁️")

st.title("The AI Visionary")
st.write("Analysis AI – Upload an image.")
st.write("The AI reads the image and provides a description of what the image is about.")

@st.cache_resource
def load_model():
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    return processor, model

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, use_container_width=True)

    if st.button("Generate Description", type="primary"):
        try:
            with st.spinner("AI is analyzing your image..."):
                processor, model = load_model()
                inputs = processor(images=image, return_tensors="pt")
                output = model.generate(**inputs, max_new_tokens=100)
                description = processor.decode(output[0], skip_special_tokens=True)

            st.subheader("AI Image Description")
            st.write(description)

        except Exception as error:
            st.error(f"Analysis failed: {error}")

st.divider()
st.caption("The AI Visionary | Powered by Hugging Face")
