from importlib.resources import path
import os
import shutil
import pandas as pd
import numpy as np
import cv2
import kagglehub
import glob
import random

tamanho_img = (224, 224)

diretorio = os.path.dirname(os.path.abspath(__file__)) 
imgs_diretorio_DMID = os.path.join(diretorio, 'Datassets', 'DMID_PNG', '1024', 'TIFF')
masks_diretorio_DMID = os.path.join(diretorio, 'Datassets', 'DMID_PNG', '1024', 'MASKS')
imgs_diretorio_MIAS = os.path.join(diretorio, 'Datassets', 'MIAS')
treino_diretorio = os.path.join(diretorio, 'datassetModelo', 'treino')
validacao_diretorio = os.path.join(diretorio, 'datassetModelo', 'validacao')
dadosDMID = os.path.join(diretorio, 'planilhas', 'dadosDMID.xlsx')
dadosMias = os.path.join(diretorio,'planilhas','mias_info.csv')

def baixarDatassets():
    pasta_destino = os.path.join(diretorio, "Datassets")
    os.makedirs(pasta_destino, exist_ok=True)

   

    def baixar_dataset(nome_kaggle, pasta_final):
        temp_dir = os.path.join(pasta_destino, f"TEMP_{pasta_final}")
        final_dir = os.path.join(pasta_destino, pasta_final)
        if os.path.exists(final_dir):
            print(f"{pasta_final} já existe, não baixado.")
            return
        kagglehub.dataset_download(
            nome_kaggle,
            output_dir=temp_dir,
            force_download=True
        )
       
        subpastas = [d for d in glob.glob(os.path.join(temp_dir, '*')) if os.path.isdir(d)]
        if len(subpastas) == 1:
       
            for item in os.listdir(subpastas[0]):
                s = os.path.join(subpastas[0], item)
                d = os.path.join(final_dir, item)
                if os.path.isdir(s):
                    shutil.move(s, d)
                else:
                    shutil.move(s, d)
            shutil.rmtree(temp_dir)
        else:
           
            os.makedirs(final_dir, exist_ok=True)
            for item in os.listdir(temp_dir):
                s = os.path.join(temp_dir, item)
                d = os.path.join(final_dir, item)
                shutil.move(s, d)
            shutil.rmtree(temp_dir)
        print(f"{pasta_final} baixado e organizado.")

    baixar_dataset("orvile/kau-bcmd-mamography-dataset", "KAU")
    baixar_dataset("orvile/dmid-breast-cancer-mammography-dataset-png", "DMID_PNG")
    baixar_dataset("orvile/mias-dataset", "MIAS")
    print("Verificação de datasets concluída.")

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




def SepararPastasSobrepostasDMID():
    for i,linha in dfDMID.iterrows():
        nome_arquivo = str(linha['Image']).strip() 
        nome_arquivo_png = nome_arquivo + '.png'
        imagem_cortada = nome_arquivo + '_crop.png'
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
        img_nova = os.path.join(treino_diretorio,rotulo,imagem_cortada)
        
        if os.path.exists(img_nova):
            print(f"Arquivo {nome_arquivo_png} já existe. Pulando...")
            continue

        caminho_novo = os.path.join(treino_diretorio,rotulo)
        if not os.path.exists(caminho_novo):
            os.makedirs(os.path.join(treino_diretorio, rotulo), exist_ok=True)
            print(f"Pasta {rotulo} criada.")

        cv2.imwrite(img_nova, imgs_sobrepostas)
        print(f"{nome_arquivo} transformada em {imagem_cortada} e salvo no rotulo: {rotulo} em pasta treino | DMID_PNG IMAGEM SOBREPOSTA.")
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
        
        
     
        pasta_destino = os.path.join(validacao_diretorio, rotulo)
        os.makedirs(pasta_destino, exist_ok=True)

    
        origem = os.path.join(imgs_diretorio_MIAS, nome_arquivo_png)
        destino = os.path.join(pasta_destino, nome_arquivo_png)

        if not os.path.exists(origem):
            print(f"Imagem MIAS não encontrada: {nome_arquivo_png}")
            continue

        shutil.copy(origem, destino)
        print(f"{nome_arquivo_png} salvo no rotulo: {rotulo} em pasta validação | MIAS.")
    print("Processo de separação concluído de pasta de Validação.")    



def DistribuirDatassetKAU():
    birads_dirs = ['birads1', 'birads3/king_birads3', 'birads5']
    birads_map = {'birads1': 'Sem_Tumor', 'birads3': 'Benigno', 'birads5': 'Maligno'}
    total_copiadas = 0
    for birads in birads_dirs:
        pasta = os.path.join(diretorio, 'Datassets', 'KAU', birads)
        if os.path.exists(pasta):
            birads_key = birads.split('/')[0]
            rotulo = birads_map.get(birads_key, None)
            if rotulo is None:
                print(f"Birads {birads_key} não mapeado para classe.")
                continue
            destino_dir = os.path.join(treino_diretorio, rotulo)
            os.makedirs(destino_dir, exist_ok=True)
            for img in os.listdir(pasta):
                img_path = os.path.join(pasta, img)
                if os.path.isfile(img_path):
                    destino = os.path.join(destino_dir, img)
                    shutil.copy(img_path, destino)
                    total_copiadas += 1
                    print(f"Imagem {img} copiada para treino/{rotulo}.")
        else:
            print(f"Pasta {birads} não encontrada em KAU.")
    print(f"Total de imagens copiadas para treino: {total_copiadas}")
        

def criarTestesKAU():

    

    birads_dirs = [
        'birads1',
        'birads3/king_birads3',
        'birads5'
    ]

    birads_map = {
        'birads1': 1,
        'birads3': 3,
        'birads5': 5
    }

    imgs_info = []

    random.seed(42)
    for birads in birads_dirs:

        pasta = os.path.join(diretorio, 'Datassets', 'KAU', birads)

        if not os.path.exists(pasta):
            print(f"Pasta {birads} não encontrada em KAU.")
            continue

        birads_key = birads.split('/')[0]

        if birads_key not in birads_map:
            print(f"{birads_key} não mapeado.")
            continue

        for img in os.listdir(pasta):

            img_path = os.path.join(pasta, img)

            if os.path.isfile(img_path):

                imgs_info.append({
                    'CAMINHO_IMAGEM': img_path,
                    'NOME_IMAGEM': img,
                    'BIRADS': birads_map[birads_key],
                    'DIRETORIO_ORIGEM': birads
                })

                print(f"Imagem {img} adicionada para teste a partir de {birads}.")

    random.shuffle(imgs_info)

    testes_dir = os.path.join(diretorio, 'Datassets', 'Testes_KAU')
    os.makedirs(testes_dir, exist_ok=True)

    total_copiadas = 0

    for info in imgs_info:

        destino = os.path.join(testes_dir, info['NOME_IMAGEM'])

        if not os.path.exists(destino):
            shutil.copy(info['CAMINHO_IMAGEM'], destino)
            total_copiadas += 1

    print(f"\nTotal de imagens copiadas para Testes_KAU: {total_copiadas}")

    df_excel = pd.DataFrame(imgs_info)

    excel_path = os.path.join(diretorio, 'Datassets', 'birads_kau.xlsx')
    df_excel.to_excel(excel_path, index=False)

    print(f"Excel gerado em: {excel_path}")

def ContadorImagens(caminho):
    print(f"Contando imagens PNG em todas as subpastas de: {caminho}")
    total = 0
    for root, dirs, files in os.walk(caminho):
        pngs = [f for f in files if f.lower().endswith('.png')]
        if pngs:
            pasta_nome = os.path.basename(root)
            print(f"Pasta '{pasta_nome}': {len(pngs)} PNGs")
            total += len(pngs)
    print(f"Total de imagens PNG encontradas: {total}")
    return total

def CriarDatassetTreinoImagemFullDMIDKAU():

    # Diretórios de destino para treino
    destino_sem_tumor = os.path.join(treino_diretorio, 'Sem_Tumor')
    destino_maligno = os.path.join(treino_diretorio, 'Maligno')
    destino_benigno = os.path.join(treino_diretorio, 'Benigno')
    os.makedirs(destino_sem_tumor, exist_ok=True)
    os.makedirs(destino_maligno, exist_ok=True)
    os.makedirs(destino_benigno, exist_ok=True)

    # DMID_PNG (TIFF)
    for i, linha in dfDMID.iterrows():
        nome_arquivo = str(linha['Image']).strip()
        img = nome_arquivo + '.png'
        img_full = nome_arquivo + '_full.png'
        classe = str(linha['Class of abnormality']).strip().upper()
        if pd.isna(linha['Class of abnormality']):
            rotulo = 'Sem_Tumor'
        elif classe == 'M':
            rotulo = 'Maligno'
        elif classe == 'B':
            rotulo = 'Benigno'
        else:
            continue
        caminho_img = os.path.join(imgs_diretorio_DMID, img)
        if not os.path.exists(caminho_img):
            print(f"Imagem PNG não encontrada: {img}")
            continue
        if rotulo == 'Sem_Tumor':
            destino = os.path.join(destino_sem_tumor, img_full)
        elif rotulo == 'Maligno':
            destino = os.path.join(destino_maligno, img_full)
        elif rotulo == 'Benigno':
            destino = os.path.join(destino_benigno, img_full)
        else:
            continue
        if not os.path.exists(destino):
            shutil.copy(caminho_img, destino)
            print(f"{img} transformado em {img_full} salvo em treino/{rotulo}. | DMID_PNG IMAGEM INTEIRA")

    # KAU
    birads_map = { 'birads3': 'Benigno', 'birads4': 'Maligno' ,  'birads5': 'Maligno'}
    birads_dirs = [
        ('birads3', None),
        ('birads3/king_birads3', 'birads3'),
        ('birads4', None),
        ('birads5', None)
    ]
    for birads, parent in birads_dirs:
        pasta = os.path.join(diretorio, 'Datassets', 'KAU', birads)
        if not os.path.exists(pasta):
            print(f"Pasta {birads} não encontrada em KAU.")
            continue
        if parent:
            rotulo = birads_map.get(parent, None)
        else:
            rotulo = birads_map.get(birads, None)
        if rotulo is None:
            print(f"Birads {birads} não mapeado para classe.")
            continue
        destino_dir = os.path.join(treino_diretorio, rotulo)
        os.makedirs(destino_dir, exist_ok=True)
        for img in os.listdir(pasta):
            img_path = os.path.join(pasta, img)
            if os.path.isfile(img_path):
                destino = os.path.join(destino_dir, img)
                if not os.path.exists(destino):
                    shutil.copy(img_path, destino)
                    print(f"Imagem {img} copiada para treino/{rotulo}.")
    print("Processo de separação de imagens inteiras concluído para DMID_PNG e KAU.")



def CriarDatassetTreinoFullSobrepostasDMID():
    destino_sem_tumor = os.path.join(treino_diretorio, 'Sem_Tumor')
    destino_maligno = os.path.join(treino_diretorio, 'Maligno')
    destino_benigno = os.path.join(treino_diretorio, 'Benigno')
    os.makedirs(destino_sem_tumor, exist_ok=True)
    os.makedirs(destino_maligno, exist_ok=True)
    os.makedirs(destino_benigno, exist_ok=True)

    SepararPastasSobrepostasDMID()   

    # DMID_PNG (TIFF)
    for i, linha in dfDMID.iterrows():
        nome_arquivo = str(linha['Image']).strip()
        img = nome_arquivo + '.png'
        img_full = nome_arquivo + '_full.png'
        classe = str(linha['Class of abnormality']).strip().upper()
        if pd.isna(linha['Class of abnormality']):
            rotulo = 'Sem_Tumor'
        elif classe == 'M':
            rotulo = 'Maligno'
        elif classe == 'B':
            rotulo = 'Benigno'
        else:
            continue
        caminho_img = os.path.join(imgs_diretorio_DMID, img)
        if not os.path.exists(caminho_img):
            print(f"Imagem PNG não encontrada: {img}")
            continue
        if rotulo == 'Sem_Tumor':
            destino = os.path.join(destino_sem_tumor, img_full)
        elif rotulo == 'Maligno':
            destino = os.path.join(destino_maligno, img_full)
        elif rotulo == 'Benigno':
            destino = os.path.join(destino_benigno, img_full)
        else:
            continue
        if not os.path.exists(destino):
            shutil.copy(caminho_img, destino)
            print(f"{img} transformado em {img_full} salvo em treino/{rotulo} | imagem inteira do DMID_PNG")

def CriarDatasetBruto():
    origem_base = os.path.join(diretorio, 'datassetModelo')
    destino_base = os.path.join(diretorio, 'dataset_bruto')

    classes = ['Benigno', 'Maligno', 'Sem_Tumor']

    os.makedirs(destino_base, exist_ok=True)

    total_copiadas = 0

    for split in ['treino', 'validacao']:
        split_path = os.path.join(origem_base, split)

        if not os.path.exists(split_path):
            continue

        for classe in classes:
            origem_classe = os.path.join(split_path, classe)

            if not os.path.exists(origem_classe):
                continue

            destino_classe = os.path.join(destino_base, classe)
            os.makedirs(destino_classe, exist_ok=True)

            for img in os.listdir(origem_classe):
                if img.lower().endswith('.png'):
                    origem_img = os.path.join(origem_classe, img)
                    destino_img = os.path.join(destino_classe, img)

                    if not os.path.exists(destino_img):
                        shutil.copy(origem_img, destino_img)
                        total_copiadas += 1

    print(f"\nDataset bruto criado com {total_copiadas} imagens.")            

def dividir_dataset_estratificado(origem_dir, destino_base, train_ratio=0.7, val_ratio=0.15, seed=42):
    random.seed(seed)

    treino_dir = os.path.join(destino_base, 'treino')
    val_dir = os.path.join(destino_base, 'validacao')
    teste_dir = os.path.join(destino_base, 'teste')

    for pasta in [treino_dir, val_dir, teste_dir]:
        os.makedirs(pasta, exist_ok=True)

    for classe in os.listdir(origem_dir):
        caminho_classe = os.path.join(origem_dir, classe)

        if not os.path.isdir(caminho_classe):
            continue

        imagens = [f for f in os.listdir(caminho_classe) if f.lower().endswith('.png')]
        random.shuffle(imagens)

        total = len(imagens)
        n_train = int(total * train_ratio)
        n_val = int(total * val_ratio)

        treino_imgs = imagens[:n_train]
        val_imgs = imagens[n_train:n_train+n_val]
        teste_imgs = imagens[n_train+n_val:]

        for tipo, lista in [('treino', treino_imgs), 
                            ('validacao', val_imgs), 
                            ('teste', teste_imgs)]:

            destino_classe = os.path.join(destino_base, tipo, classe)
            os.makedirs(destino_classe, exist_ok=True)

            for img in lista:
                origem = os.path.join(caminho_classe, img)
                destino = os.path.join(destino_classe, img)
                shutil.copy(origem, destino)

        print(f"{classe}: {total} imagens → "
              f"{len(treino_imgs)} treino | {len(val_imgs)} val | {len(teste_imgs)} teste")

def ContarPorOrigemBalanceado(base_dir, opcao='total'):

    if opcao == 'total':
        print(f"\nAnalisando origem das imagens em: {base_dir}\n")

        contagem = {
            'DMID': 0,
            'KAU': 0,
            'MIAS': 0,
            'DESCONHECIDO': 0
        }

        for root, dirs, files in os.walk(base_dir):
            for file in files:
                if not file.lower().endswith('.png'):
                    continue

                nome = file.lower()

                if nome.startswith('mdb'):
                    contagem['MIAS'] += 1
                elif '_crop' in nome or '_full' in nome:
                    contagem['DMID'] += 1
                elif nome.startswith('d') or nome.startswith('2') or nome.startswith('k'):
                    contagem['KAU'] += 1
                else:
                    contagem['DESCONHECIDO'] += 1

        print("Resumo por origem:")
        for chave, valor in contagem.items():
            print(f"{chave}: {valor} imagens")

        print("\nTotal geral:", sum(contagem.values()))
        return contagem
    elif opcao == 'origem':

        print(f"\nAnalisando origem por split em: {base_dir}\n")

        splits = ['treino', 'validacao', 'teste']

        contagem = {
            split: {
                'DMID': 0,
                'KAU': 0,
                'MIAS': 0,
                'DESCONHECIDO': 0
            }
            for split in splits
        }

        for split in splits:
            caminho_split = os.path.join(base_dir, split)

            for root, dirs, files in os.walk(caminho_split):
                for file in files:
                    if not file.lower().endswith('.png'):
                        continue

                    nome = file.lower()

                    if nome.startswith('mdb'):
                        contagem[split]['MIAS'] += 1
                    elif '_crop' in nome or '_full' in nome:
                        contagem[split]['DMID'] += 1
                    elif nome.startswith('d') or nome.startswith('2') or nome.startswith('k'):
                        contagem[split]['KAU'] += 1
                    else:
                        contagem[split]['DESCONHECIDO'] += 1

        for split in splits:
            print(f"\n--- {split.upper()} ---")
            total_split = 0

            for origem, valor in contagem[split].items():
                print(f"{origem}: {valor} imagens")
                total_split += valor

            print("Total:", total_split)
        return contagem    


def CriarPastaTreino():

    print("\n DMID + KAU = TREINO")
    CriarDatassetTreinoImagemFullDMIDKAU()
    print("\n MIAS = VALIDAÇÃO") 
    SepararPastasMiasValidacao()
    

def CriarPastaTreinoModelo(train_ratio=0.7, val_ratio=0.15, seed=42):
    CriarPastaTreino()
    CriarDatasetBruto()
    dividir_dataset_estratificado( origem_dir=os.path.join(diretorio, 'dataset_bruto'),  destino_base=os.path.join(diretorio,'datasseBalanceado'), train_ratio=train_ratio, val_ratio=val_ratio, seed=seed )



if __name__ == "__main__":

 # CriarPastaTreinoModelo()
 ContarPorOrigemBalanceado(   os.path.join(diretorio, 'datasseBalanceado'), opcao='origem' )
# ContadorImagens(os.path.join(diretorio, 'datassetModelo'))


