import os
import shutil

# Caminhos
info_path = r"Info.txt"
pasta_origem = r"C:\Users\Cybelle\Downloads\all-mias"
pasta_destino = r"C:\Users\Cybelle\OneDrive\Área de Trabalho\all-mias\separadas"

# Subpastas para cada classe
pastas = {
    "benigno": os.path.join(pasta_destino, "benigno"),
    "maligno": os.path.join(pasta_destino, "maligno"),
    "normais": os.path.join(pasta_destino, "normais"),
}

# Cria pastas se não existirem
for pasta in pastas.values():
    os.makedirs(pasta, exist_ok=True)

# Lê o info.txt
with open(info_path, "r") as file:
    linhas = file.readlines()

for linha in linhas:
    partes = linha.strip().split()
    if len(partes) < 3:
        continue

    nome_base = partes[0]
    classe = partes[2]

    if classe == "NORM":
        destino = pastas["normais"]
    else:
        if len(partes) >= 4:
            severidade = partes[3]
            if severidade == "B":
                destino = pastas["benigno"]
            elif severidade == "M":
                destino = pastas["maligno"]
            else:
                continue
        else:
            continue

    # Verifica se a imagem existe
    nome_img_pgm = nome_base + ".pgm"
    nome_img_png = nome_base + ".png"

    caminho_img = None
    if os.path.exists(os.path.join(pasta_origem, nome_img_pgm)):
        caminho_img = os.path.join(pasta_origem, nome_img_pgm)
    elif os.path.exists(os.path.join(pasta_origem, nome_img_png)):
        caminho_img = os.path.join(pasta_origem, nome_img_png)
    else:
        print(f"❌ Imagem não encontrada: {nome_base}")
        continue

    # Copia a imagem para a pasta correspondente
    try:
        shutil.copy(caminho_img, destino)
        print(f"✅ Copiado: {nome_base} → {destino}")
    except Exception as e:
        print(f"❌ Erro ao copiar {nome_base}: {e}")
