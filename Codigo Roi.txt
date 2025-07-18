import os
import cv2

# Caminhos
info_path = r"Info.txt"
pasta_imagens = r"C:\Users\Cybelle\Downloads\all-mias"
pasta_saida = "imagens_com_roi"

# Cria a pasta de saída se não existir
if not os.path.exists(pasta_saida):
    os.makedirs(pasta_saida)

# Abre o info.txt e lê linha por linha
with open(info_path, "r") as file:
    linhas = file.readlines()

for linha in linhas:
    partes = linha.strip().split()
    
    # Ignora imagens NORM ou com informações incompletas
    if len(partes) < 7 or partes[2] == "NORM":
        continue

    nome_base = partes[0]
    classe = partes[2]
    try:
        x = int(float(partes[4]))
        y = int(float(partes[5]))
        r = int(float(partes[6]))
    except:
        print(f"⚠️ Coordenadas inválidas na linha: {linha}")
        continue

    # Verifica se a imagem existe (.pgm ou .png)
    nome_img_pgm = nome_base + ".pgm"
    nome_img_png = nome_base + ".png"

    caminho_img = None
    if os.path.exists(os.path.join(pasta_imagens, nome_img_pgm)):
        caminho_img = os.path.join(pasta_imagens, nome_img_pgm)
    elif os.path.exists(os.path.join(pasta_imagens, nome_img_png)):
        caminho_img = os.path.join(pasta_imagens, nome_img_png)
    else:
        print(f"❌ Imagem não encontrada: {nome_img_pgm} ou {nome_img_png}")
        continue

    # Lê a imagem
    imagem = cv2.imread(caminho_img)
    if imagem is None:
        print(f"❌ Falha ao carregar a imagem: {caminho_img}")
        continue

    # Desenha o círculo da ROI
    cv2.circle(imagem, (x, y), r, (0, 0, 255), 2)

    # Salva a imagem com ROI
    nome_saida = nome_base + "_roi.png"
    caminho_saida = os.path.join(pasta_saida, nome_saida)
    cv2.imwrite(caminho_saida, imagem)
    print(f"✅ ROI aplicada e salva em: {caminho_saida}")
