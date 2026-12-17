# -*- coding: utf-8 -*-
"""
Bloco B - Verificações extras (Tarefas 1, 5, 7 e 9):
1. Integridade de imagens (cv2.imread e PIL.Image.verify) em Datassets/ e datasseBalanceado/.
2. Comparação detalhada DMID (1024/TIFF, 1024/Masks, 1024/PLA, Reports, dadosDMID.xlsx, Metadata.xlsx).
3. Reconstrução exata dos números de datassetModelo (1007 / 323) e de Modelo.keras / resultados_treinamentos_6a31185.xlsx (granulometria 1/489, steps/época).
4. Inspeção de metadados internos dos arquivos .keras e busca de rastros do kagglehub no sistema.
Executar: bloco_b/venv_bb/Scripts/python.exe bloco_b/scripts/50_verificacoes_extras.py
"""
import os, glob, json, zipfile, collections
import numpy as np
import pandas as pd
import cv2
from PIL import Image

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(BASE, 'bloco_b', 'saidas'); os.makedirs(OUT, exist_ok=True)
CSV = os.path.join(BASE, 'bloco_b', 'csv'); os.makedirs(CSV, exist_ok=True)
LOG = open(os.path.join(OUT, '50_verificacoes_extras.txt'), 'w', encoding='utf-8')

def p(*a):
    s = ' '.join(str(x) for x in a)
    print(s); LOG.write(s + '\n'); LOG.flush()

# 1. Integridade de imagens em Datassets/ e datasseBalanceado/
p('=== 1. VERIFICAÇÃO DE INTEGRIDADE DE IMAGENS ===')
def verificar_pasta(nome, raiz):
    total = 0
    erros_pil = []
    for r, _, fs in os.walk(raiz):
        for f in fs:
            if not f.lower().endswith('.png'):
                continue
            total += 1
            path = os.path.join(r, f)
            rel = os.path.relpath(path, BASE).replace('\\', '/')
            try:
                with Image.open(path) as pil_im:
                    pil_im.verify()
            except Exception as e:
                erros_pil.append((rel, repr(e)))
    p(f'{nome}: total PNGs={total} | erros PIL.verify={len(erros_pil)}')
    if erros_pil: p('  erros_pil:', erros_pil[:20])

verificar_pasta('Datassets/', os.path.join(BASE, 'Datassets'))
verificar_pasta('datasseBalanceado/', os.path.join(BASE, 'datasseBalanceado'))

# 2. Comparação detalhada DMID
p('\n=== 2. CONFERÊNCIA DETALHADA DMID ===')
tiff_set = {os.path.splitext(f)[0] for f in os.listdir(os.path.join(BASE, 'Datassets', 'DMID_PNG', '1024', 'TIFF')) if f.lower().endswith('.png')}
mask_set = {os.path.splitext(f)[0] for f in os.listdir(os.path.join(BASE, 'Datassets', 'DMID_PNG', '1024', 'Masks')) if f.lower().endswith('.png')}
pla_set = {os.path.splitext(f)[0] for f in os.listdir(os.path.join(BASE, 'Datassets', 'DMID_PNG', '1024', 'PLA')) if f.lower().endswith('.png')}
rep_set = {os.path.splitext(f)[0] for f in os.listdir(os.path.join(BASE, 'Datassets', 'DMID_PNG', 'Reports')) if f.lower().endswith('.txt')}
dmid_df = pd.read_excel(os.path.join(BASE, 'planilhas', 'dadosDMID.xlsx'), sheet_name='Tabela')
meta_df = pd.read_excel(os.path.join(BASE, 'Datassets', 'DMID_PNG', 'Metadata.xlsx'), sheet_name='Sheet1', skiprows=30)
dmid_imgs = {str(x).strip() for x in dmid_df['Image']}
p(f'TIFF (1024): {len(tiff_set)} | Masks (1024): {len(mask_set)} | PLA (1024): {len(pla_set)} | Reports: {len(rep_set)} | dadosDMID únicos: {len(dmid_imgs)}')
p('TIFF - dadosDMID:', sorted(tiff_set - dmid_imgs))
p('dadosDMID - TIFF:', sorted(dmid_imgs - tiff_set))
p('TIFF - Reports:', sorted(tiff_set - rep_set))
p('Reports - TIFF:', sorted(rep_set - tiff_set))
p('Masks - PLA:', sorted(mask_set - pla_set), '| PLA - Masks:', sorted(pla_set - mask_set))
# verificar quais imagens extras no TIFF existem (ex: IMG511?)
extras_tiff = sorted(tiff_set - dmid_imgs)
for ex in extras_tiff:
    pth = os.path.join(BASE, 'Datassets', 'DMID_PNG', '1024', 'TIFF', ex + '.png')
    im = cv2.imread(pth, cv2.IMREAD_UNCHANGED)
    p(f'  Extra em TIFF: {ex}.png | bytes={os.path.getsize(pth)} | shape={None if im is None else im.shape}')
p('dadosDMID.xlsx == Metadata.xlsx (Sheet1 rows >= 31)? rows dadosDMID:', len(dmid_df), '| rows Metadata after skiprows=30:', len(meta_df))

# Classificacao detalhada das 510 imagens únicas no DMID
dmid_df['img_s'] = dmid_df['Image'].astype(str).str.strip()
dmid_df['cls_s'] = dmid_df['Class of abnormality'].apply(lambda v: 'NaN' if pd.isna(v) else str(v).strip().upper())
dmid_df['has_mask'] = dmid_df['img_s'].isin(mask_set)
g_cls = dmid_df.groupby('img_s')['cls_s'].apply(lambda s: '+'.join(sorted(set(s)))).value_counts()
p('Combinações de Class of abnormality por imagem única em dadosDMID:\n' + g_cls.to_string())
p('Imagens com NaN (NORM) que possuem máscara:', sorted(dmid_df[(dmid_df['cls_s'] == 'NaN') & dmid_df['has_mask']]['img_s'].unique().tolist()))
p('Imagens com B ou M sem máscara:', sorted(dmid_df[dmid_df['cls_s'].isin(['B', 'M']) & (~dmid_df['has_mask'])]['img_s'].unique().tolist()))
p('Imagens com N que possuem máscara:', len(dmid_df[(dmid_df['cls_s'] == 'N') & dmid_df['has_mask']]['img_s'].unique()))

# 3. Reconstrução de datassetModelo (1007 / 323) e experimento preliminar 06-02-2026 (489 / 323)
p('\n=== 3. RECONSTRUÇÃO DOS EXPERIMENTOS PRELIMINARES ===')
dm_csv = os.path.join(CSV, 'datassetModelo_hash.csv')
if os.path.exists(dm_csv):
    dm = pd.read_csv(dm_csv)
    p('datassetModelo por subconjunto x classe:\n' + pd.crosstab(dm['subconjunto'], dm['classe'], margins=True).to_string())
    p('\ndatassetModelo por subconjunto x classe x base_regra_nome:\n' + pd.crosstab([dm['subconjunto'], dm['classe']], dm['base_regra_nome'], margins=True).to_string())
    p('\nSufixos de arquivos DMID em datassetModelo:')
    dm_dmid = dm[dm['base_regra_nome'] == 'DMID'].copy()
    dm_dmid['sufixo'] = dm_dmid['arquivo'].apply(lambda x: '_full' if '_full' in x else ('_crop' if '_crop' in x else 'sem_sufixo'))
    p(pd.crosstab([dm_dmid['subconjunto'], dm_dmid['classe']], dm_dmid['sufixo'], margins=True).to_string())
    p('\nArquivos KAU em datassetModelo/treino por pasta original (MD5):')
    dm_kau = dm[(dm['subconjunto'] == 'treino') & (dm['base_md5'] == 'KAU')].copy()
    dm_kau['pasta'] = dm_kau['origem_md5'].str.split(r' \| ').str[0].str.extract(r'KAU:([^/]+(?:/king_birads3)?)')[0]
    p(pd.crosstab(dm_kau['classe'], dm_kau['pasta'], margins=True).to_string())
else:
    p('AVISO: datassetModelo_hash.csv ainda não encontrado.')

# Granulometria do experimento preliminar 06-02-2026 (resultados_treinamentos_6a31185.xlsx)
xl_pre = os.path.join(BASE, 'bloco_b', 'zip_extraidos', 'resultados_treinamentos_6a31185.xlsx')
if os.path.exists(xl_pre):
    df_pre = pd.read_excel(xl_pre)
    accs = df_pre['accuracy'].values
    # Testa qual denominador N minimiza o erro absoluto de acc * N em relação a inteiros
    melhores = []
    for N in range(450, 560):
        err = np.max(np.abs(accs * N - np.round(accs * N)))
        melhores.append((err, N))
    melhores.sort()
    p('\nTop-5 denominadores N para accuracy de 06-02-2026 (acc * N ~ inteiro):', melhores[:5])
    vals = df_pre['val_accuracy'].values
    melhores_v = sorted((np.max(np.abs(vals * N - np.round(vals * N))), N) for N in range(300, 350))
    p('Top-5 denominadores N para val_accuracy de 06-02-2026:', melhores_v[:5])

# 4. Metadados internos dos modelos .keras e rastros do kagglehub
p('\n=== 4. METADADOS INTERNOS DOS .KERAS E RASTROS DO KAGGLEHUB ===')
for mname in ['Modelo.keras', 'ModeloCnn.keras']:
    mpath = os.path.join(BASE, 'modelocnn', mname)
    if os.path.exists(mpath):
        with zipfile.ZipFile(mpath, 'r') as z:
            p(f'\nConteúdo do arquivo zip {mname}:', z.namelist())
            for item in ['metadata.json', 'config.json']:
                if item in z.namelist():
                    txt = z.read(item).decode('utf-8', errors='replace')
                    p(f'--- {mname}/{item} (primeiros 2500 chars) ---\n' + txt[:2500])

# Busca kagglehub no disco do usuário
p('\nBuscando arquivos relacionados ao kagglehub no perfil do usuário:')
candidatos = [
    os.path.expanduser(r'~\.cache\kagglehub'),
    os.path.expanduser(r'~\.kaggle'),
    os.path.expanduser(r'~\AppData\Roaming\Microsoft\Windows\PowerShell\PSReadLine\ConsoleHost_history.txt'),
]
for c in candidatos:
    p(f'  Existe {c}? {os.path.exists(c)}')
    if os.path.exists(c) and c.endswith('ConsoleHost_history.txt'):
        lines = open(c, encoding='utf-8', errors='replace').read().splitlines()
        hits = [l for l in lines if any(k in l.lower() for k in ['kaggle', 'modelo', 'criar_datasset', 'mamografia'])]
        p(f'  Linhas relevantes no ConsoleHost_history.txt: {len(hits)}')
        for h in hits[-30:]:
            p('    ', h)

# Inspeciona __pycache__ e timestamps de Datassets
p('\nTimestamps das pastas principais:')
for d in ['Datassets/MIAS', 'Datassets/KAU', 'Datassets/DMID_PNG', 'datassetModelo', 'dataset_bruto', 'datasseBalanceado']:
    fp = os.path.join(BASE, d)
    if os.path.exists(fp):
        st = os.stat(fp)
        p(f'  {d}: mtime={pd.to_datetime(st.st_mtime, unit="s", utc=True).tz_convert("America/Sao_Paulo")}')

p('\nFIM')
LOG.close()
