import streamlit as st 
import matplotlib.pyplot as plt
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import cv2

@st.cache_resource
def load_model_cached():
    import tensorflow as tf
    tf.get_logger().setLevel('ERROR')
    try:
        return load_model('./modelocnn/ModeloCnn_roi.keras', compile=False)
    except Exception:
        return None
st.markdown(
    """
    <style>
    .stApp {
        background-color: #FF8DA1;
        margin: 1px;
    }
  /* Container do file uploader */
    div[data-testid="stFileUploader"] {
        background-color: #ffffff !important;
        border: 2px dashed #E91E63 !important;
        border-radius: 20px !important;
        padding: 20px !important;
        width: fit-content;
    }

    /* Caixa interna preta */
    div[data-testid="stFileUploader"] section {
        background-color: transparent !important;
    }

    /* Texto interno */
    div[data-testid="stFileUploader"] label,
    div[data-testid="stFileUploader"] small,
    div[data-testid="stFileUploader"] span {
        color: #E91E63 !important;
        font-weight: 600;
    }

    /* Botão Browse files */
    div[data-testid="stFileUploader"] button {
        background-color: #E91E63 !important;
        color: white !important;
        border-radius: 10px !important;
        border: none !important;
        padding: 8px 16px !important;
    }

    div[data-testid="stFileUploader"] button:hover {
        background-color: #C2185B !important;
    }
    
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown(''' 
# VisionBreast
### Classificador de Câncer de Mama
Este aplicativo utiliza um modelo de rede neural convolucional (CNN) treinado para classificar imagens de mamografias em benignas ou malignas. Faça o upload de uma imagem de mamografia no formato PNG, JPG ou JPEG para obter a predição do modelo.

''')

upload_imagem = st.file_uploader("Coloque uma mamografia", type=["png","jpg","jpeg"])

with st.spinner("Carregando modelo..."):
    modelo = load_model_cached()

if modelo is None:
    st.warning("Modelo não encontrado. Rode modelo.py para treinar e salvar o modelo em ./modelocnn/ModeloCnn_roi.keras")

if upload_imagem is not None:
    img = Image.open(upload_imagem)
    
    fig,ax = plt.subplots(figsize=(1,1))
    ax.imshow(img,cmap="gray")
    ax.axis('off')

    st.pyplot(fig)

    img_np = np.array(img)


    if len(img_np.shape) == 3:
        img_gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    else:
        img_gray = img_np

    img_resized = cv2.resize(img_gray, (255, 255))
    img_normalized = img_resized / 255.0


    img_array = img_normalized.reshape(1, 255, 255, 1)
    

    resultado = modelo.predict(img_array)
    classes = ['Benigno', 'Maligno', 'Sem Tumor']

    resultado = modelo.predict(img_array)
    classe_idx = np.argmax(resultado)
    prob = resultado[0][classe_idx]

    pred = classes[classe_idx]
    conf = prob * 100

    if st.button("Ver resultado", key="result_button"):
        with st.spinner("Analisando imagem..."):
            pass
        if prob < 0.2:
            pred = "Sem Tumor"
        elif prob < 0.5:
            pred = "Benigno"
        else:
            pred = "Maligno"
    
        st.write(f"**Predição:** {pred}")
        st.write(f"**Confiança:** {conf:.1f}%")