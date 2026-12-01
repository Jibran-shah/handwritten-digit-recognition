import streamlit as st

from PIL import Image
from streamlit_drawable_canvas import st_canvas

from inference.predict import load_model, predict_digit
from inference.preprocess import preprocess_image


st.title("Handwritten Digit Recognition")

st.write("Draw a digit from 0 to 9.")


@st.cache_resource
def get_model():
    return load_model()


model = get_model()


canvas_result = st_canvas(
    stroke_width=18,
    stroke_color="#000000",
    background_color="#FFFFFF",
    height=280,
    width=280,
    drawing_mode="freedraw",
    update_streamlit=True,
    return_image_data=True,
    key="digit_canvas"
)


if st.button("Recognize Digit"):
    if canvas_result.image_data is None:
        st.warning("Please draw a digit first.")
    else:
        image = Image.fromarray(
            canvas_result.image_data.astype("uint8")
        ).convert("RGB")
        processed_image = preprocess_image(image)
        if processed_image is None:
            st.warning("No digit detected.")
        else:
            st.subheader("Processed Image")

            preview_image = (
                processed_image.detach().cpu().numpy()[0] * 255
            ).astype("uint8")

            st.image(preview_image, width=280)
            predicted_digit = predict_digit(
                model,
                processed_image
            )
            st.success(f"Predicted digit: {predicted_digit}")
