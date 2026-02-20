import os
import shutil
import pandas as pd
import numpy as np
import cv2
tamanho_img = (224, 224)
diretorio = os.path.dirname(os.path.abspath(__file__)) 
imgs_diretorio_DMID = os.path.join(diretorio, 'Datassets', 'DMID_PNG', '1024', 'TIFF')
masks_diretorio_DMID = os.path.join(diretorio, 'Datassets', 'DMID_PNG', '1024', 'MASKS')
imgs_diretorio_MIAS = os.path.join(diretorio, 'Datassets', 'MIAS')
treino_diretorio = os.path.join(diretorio, 'datassetModelo', 'treino')
validacao = os.path.join(diretorio, 'datassetModelo', 'validacao')
dadosDMID = os.path.join(diretorio, 'planilhas', 'dadosDMID.xlsx')
dadosMias = os.path.join(diretorio,'planilhas','mias_info.csv')

os.makedirs('datassetModelo/treino', exist_ok=True)

dfDMID = pd.read_excel(dadosDMID, sheet_name='Tabela')

dfMias = pd.read_csv(dadosMias)

def criarBoundingBox(mascara,margem =0.2):

    cood_y,cood_x= np.where(mascara>0)
    # cood_x = linha 
    # cood_y = colunas
    if len(cood_x) == 0 or len(cood_y) == 0:
        return None
    
    x_min,x_max = cood_x.min(), cood_x.max() # Eixo Horizontal : Esquerda e Direita
    y_min,y_max = cood_y.min(), cood_y.max() # Eixo Vertical: Topo e Baixo
    
    largura =x_max - x_min
    altura = y_max - y_min
    
    # Margem integrada 
    x_min = max(int(x_min - margem * largura), 0) 
    x_max = min(int(x_max + margem * largura), mascara.shape[1])  
 
    y_min = max(int(y_min - margem * altura), 0)
    y_max = min(int(y_max + margem * altura), mascara.shape[0])
    
    return x_min,x_max,y_min,y_max

def sobreporImagens(caminho_imgs,caminho_mascaras,tamanho=tamanho_img,margem=0.2):
    img = cv2.imread(caminho_imgs, cv2.IMREAD_GRAYSCALE)  
    masc = cv2.imread(caminho_mascaras,cv2.IMREAD_GRAYSCALE)
    if img is None or masc is None:
        return None
    #[0,0,0,1,1,1,0]
    masc_bin = (masc>0).astype(np.uint8)* 255
    if np.sum(masc_bin) == 0:
         print(f"Máscara vazia: {caminho_mascaras}")
         return None
    img_sobreposta = cv2.bitwise_and(img,img,mask=masc_bin) 

    posicoes = criarBoundingBox(mascara=masc_bin,margem=margem)        
    if posicoes is None:
        return None
    
    x_min,x_max,y_min,y_max = posicoes

    recorte_img = img_sobreposta[y_min:y_max,x_min:x_max]

    if np.sum(recorte_img) == 0:
        print(f"Recorte vazio: {caminho_imgs}")
        return None

    img_redmensionada = cv2.resize(recorte_img,tamanho,interpolation=cv2.INTER_AREA)

    return img_redmensionada




def SepararPastas():
    for i,linha in dfDMID.iterrows():
        nome_arquivo = str(linha['Image']).strip() 
        nome_arquivo_png = nome_arquivo + '.png'
       
        classe = str(linha['Class of abnormality']).strip().upper()
        if pd.isna(linha['Class of abnormality']):
            rotulo = 'Sem_Tumor'
        elif classe == 'M':
           rotulo = 'Maligno'
        elif classe == 'B':
           rotulo = 'Benigno'
        else:
           continue
        
        pasta_imgs = os.path.join(imgs_diretorio_DMID,nome_arquivo_png)
        pasta_mascaras = os.path.join(masks_diretorio_DMID,nome_arquivo_png)

        if pd.isna(linha['Class of abnormality']):
           pasta_normal = os.path.join(treino_diretorio, 'Sem_Tumor')
           os.makedirs(pasta_normal, exist_ok=True)

           img = cv2.imread(pasta_imgs, cv2.IMREAD_GRAYSCALE)
           if img is None:
             print(f"Imagem não encontrada: {nome_arquivo_png}")
             continue

           img_red = cv2.resize(img, tamanho_img)
           img_nova = os.path.join(pasta_normal, nome_arquivo_png)
           cv2.imwrite(img_nova, img_red)

           print(f"{nome_arquivo_png} salvo como Sem Tumor no treino.")
           continue


        imgs_sobrepostas = sobreporImagens(pasta_imgs,pasta_mascaras)


        if imgs_sobrepostas is None:
            print(f"Erro na imagem:{nome_arquivo_png}")
            continue
        img_nova = os.path.join(treino_diretorio,rotulo,nome_arquivo_png)
        
        if os.path.exists(img_nova):
            print(f"Arquivo {nome_arquivo_png} já existe. Pulando...")
            continue

        caminho_novo = os.path.join(treino_diretorio,rotulo)
        if not os.path.exists(caminho_novo):
            os.makedirs(os.path.join(treino_diretorio, rotulo), exist_ok=True)
            print(f"Pasta {rotulo} criada.")

        cv2.imwrite(img_nova, imgs_sobrepostas)
        print(f"{nome_arquivo} salvo no rotulo: {rotulo} em pasta treino.")
    print("Processo de separação concluído de pasta de Treino.")    
        

def SepararPastasMiasValidacao():
    for i,linha in dfMias.iterrows():
        nome_arquivo = str(linha['REFNUM']).strip().upper()
        nome_arquivo_png = nome_arquivo + '.png'
       
        classe = str(linha['SEVERITY']).strip().upper()


        if pd.isna(linha['SEVERITY']):
            rotulo = 'Sem_Tumor'
        elif classe == 'M':
           rotulo = 'Maligno'
        elif classe == 'B':
           rotulo = 'Benigno'
        else:
           continue
        
        
     
        pasta_destino = os.path.join(validacao, rotulo)
        os.makedirs(pasta_destino, exist_ok=True)

    
        origem = os.path.join(imgs_diretorio_MIAS, nome_arquivo_png)
        destino = os.path.join(pasta_destino, nome_arquivo_png)

        if not os.path.exists(origem):
            print(f"Imagem MIAS não encontrada: {nome_arquivo_png}")
            continue

        shutil.copy(origem, destino)
        print(f"{nome_arquivo_png} salvo no rotulo: {rotulo} em pasta validação.")
    print("Processo de separação concluído de pasta de Validação.")    

def ContadorImagens(caminho, rotulo):
    pasta = os.path.join(caminho, rotulo)
    if not os.path.exists(pasta):
        print(f"Pasta {pasta} não encontrada.")
        return 0
    contador = len([f for f in os.listdir(pasta) if os.path.isfile(os.path.join(pasta, f))])
    print(f"Total de imagens em {rotulo}: {contador} na pasta {pasta.split()[-1]}")
    return contador




if __name__ == "__main__":
# SepararPastas()
# SepararPastasMiasValidacao() 
 ContadorImagens(treino_diretorio, 'Benigno')
 ContadorImagens(treino_diretorio, 'Maligno')
 ContadorImagens(treino_diretorio, 'Sem_Tumor')
 ContadorImagens(validacao,'Benigno')
 ContadorImagens(validacao,'Maligno')
 ContadorImagens(validacao,'Sem_Tumor')
    