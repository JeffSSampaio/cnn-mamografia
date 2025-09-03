from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
caminho_img = './DMID_PNG/1024/TIFF/IMG086.png'
img = image.load_img(caminho_img, target_size=(255, 255), color_mode='grayscale')
img_array = image.img_to_array(img)
img_array = img_array/255.0 
img_array = np.expand_dims(img_array, axis=0)

modelo = load_model('./modelocnn/ModeloCnn_roi.keras')

resultado = modelo.predict(img_array)


if resultado[0][0] > 0.4:   
    print("Maligno")
    print(f"Confiança:  {resultado[0][0]*100:.1f}%")
else:
    print("Benigno")
    print(f"Confiança:  {(1-resultado[0][0])*100:.1f}%")


print(resultado[0][0])

