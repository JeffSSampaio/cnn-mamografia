# -*- coding: utf-8 -*-
"""
Bloco B - Tarefas 3 (CSV de arquivos), 4 (tabelas), 5 (mapeamento de rótulos), 6 (duplicatas/origem).
SOMENTE LEITURA sobre os dados originais. Todas as saídas vão para bloco_b/csv e bloco_b/saidas.
Executar com: python bloco_b/scripts/10_inventario_dados.py
"""
import os, re, hashlib, json, collections
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_CSV = os.path.join(BASE, 'bloco_b', 'csv'); os.makedirs(OUT_CSV, exist_ok=True)
OUT_TXT = os.path.join(BASE, 'bloco_b', 'saidas'); os.makedirs(OUT_TXT, exist_ok=True)
LOG = open(os.path.join(OUT_TXT, '10_inventario_dados.txt'), 'w', encoding='utf-8')
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 500)

def p(*a):
    s = ' '.join(str(x) for x in a)
    print(s); LOG.write(s + '\n'); LOG.flush()

def hashes(path):
    b = open(path, 'rb').read()
    return hashlib.md5(b).hexdigest(), hashlib.sha256(b).hexdigest(), len(b)

def regra_nome(nome):
    """Cópia literal da regra de ContarPorOrigemBalanceado (criar_datasset.py L537-546)."""
    nome = nome.lower()
    if nome.startswith('mdb'): return 'MIAS'
    elif '_crop' in nome or '_full' in nome: return 'DMID'
    elif nome.startswith('d') or nome.startswith('2') or nome.startswith('k'): return 'KAU'
    else: return 'DESCONHECIDO'

# ------------------------------------------------------------------ originais
orig_csv = os.path.join(OUT_CSV, 'originais_hash.csv')
if os.path.exists(orig_csv) and os.path.getsize(orig_csv) > 0:
    dfo = pd.read_csv(orig_csv)
    if len(dfo) == 3211:
        p(f'Carregado {orig_csv} ({len(dfo)} registros) sem recalcular MD5/SHA256.')
    else:
        dfo = None
else:
    dfo = None
if dfo is None:
    orig = []  # imagens das bases originais (Datassets/)
    for root, _, files in os.walk(os.path.join(BASE, 'Datassets', 'KAU')):
        for f in files:
            if f.lower().endswith('.png'):
                rel = os.path.relpath(root, os.path.join(BASE, 'Datassets', 'KAU')).replace('\\', '/')
                orig.append(dict(base='KAU', pasta_original=rel, arquivo=f, caminho=os.path.join(root, f)))
    for f in os.listdir(os.path.join(BASE, 'Datassets', 'MIAS')):
        orig.append(dict(base='MIAS', pasta_original='MIAS', arquivo=f, caminho=os.path.join(BASE, 'Datassets', 'MIAS', f)))
    for f in os.listdir(os.path.join(BASE, 'Datassets', 'DMID_PNG', '1024', 'TIFF')):
        orig.append(dict(base='DMID', pasta_original='DMID_PNG/1024/TIFF', arquivo=f, caminho=os.path.join(BASE, 'Datassets', 'DMID_PNG', '1024', 'TIFF', f)))
    for o in orig:
        o['md5'], o['sha256'], o['bytes'] = hashes(o['caminho'])
    dfo = pd.DataFrame(orig)
    dfo['caminho'] = dfo['caminho'].str.replace(BASE + os.sep, '', regex=False)
    dfo.to_csv(orig_csv, index=False, encoding='utf-8')
p('=== ORIGINAIS (Datassets/) ===')
p(dfo.groupby(['base', 'pasta_original']).size().to_string())
p('\nArquivos não-PNG na pasta MIAS:', [f for f in dfo[dfo.base == 'MIAS'].arquivo if not f.lower().endswith('.png')])
p('Arquivos não-PNG na pasta DMID TIFF:', [f for f in dfo[dfo.base == 'DMID'].arquivo if not f.lower().endswith('.png')])
md5_para_orig = collections.defaultdict(list)
for o in dfo.itertuples():
    md5_para_orig[o.md5].append(f'{o.base}:{o.pasta_original}/{o.arquivo}')
dup_orig = {k: v for k, v in md5_para_orig.items() if len(v) > 1}
p(f'\nDuplicatas exatas (MD5) DENTRO das bases originais: {len(dup_orig)} grupos')
for k, v in list(dup_orig.items())[:60]:
    p('  ', k, v)

# ------------------------------------------------------------------ metadados
dmid = pd.read_excel(os.path.join(BASE, 'planilhas', 'dadosDMID.xlsx'), sheet_name='Tabela')
mias = pd.read_csv(os.path.join(BASE, 'planilhas', 'mias_info.csv'))
dmid['Image_s'] = dmid['Image'].astype(str).str.strip()
dmid['cls'] = dmid['Class of abnormality'].apply(lambda v: 'NaN(vazio)' if pd.isna(v) else str(v).strip().upper())
mias['REF_s'] = mias['REFNUM'].astype(str).str.strip().str.upper()
mias['sev'] = mias['SEVERITY'].apply(lambda v: 'NaN(vazio)' if pd.isna(v) else str(v).strip().upper())

def mapa(v):
    return {'NaN(vazio)': 'Sem_Tumor', 'M': 'Maligno', 'B': 'Benigno'}.get(v, 'DESCARTADO (continue)')

p('\n=== DMID: planilhas/dadosDMID.xlsx, aba Tabela ===')
p('Colunas:', list(dmid.columns))
p('Linhas:', len(dmid), '| imagens únicas:', dmid['Image_s'].nunique())
t = dmid.groupby('cls').agg(linhas=('Image_s', 'size'), imagens_unicas=('Image_s', 'nunique')).reset_index()
t['mapeado_para'] = t['cls'].map(mapa)
p(t.to_string(index=False))
g = dmid.groupby('Image_s')['cls'].apply(lambda s: '+'.join(sorted(set(s))))
p('\nCombinações de rótulos por imagem DMID (imagens únicas):')
p(g.value_counts().to_string())
dmid_destinos = g.apply(lambda c: sorted(set(mapa(x) for x in c.split('+')) - {'DESCARTADO (continue)'}))
p('Imagens DMID que viram >=1 arquivo:', int((dmid_destinos.str.len() > 0).sum()),
  '| que viram 2 arquivos (classes distintas):', int((dmid_destinos.str.len() > 1).sum()),
  '| total de arquivos esperados:', int(dmid_destinos.str.len().sum()))
p('Imagens DMID descartadas (só rótulo N ou outro):', sorted(dmid_destinos[dmid_destinos.str.len() == 0].index.tolist()))
tiff_nomes = set(f[:-4] for f in dfo[dfo.base == 'DMID'].arquivo)
p('PNG em TIFF/ sem linha na planilha:', sorted(tiff_nomes - set(g.index)))
p('Linhas da planilha sem PNG em TIFF/:', sorted(set(g.index) - tiff_nomes))
p('Valores originais da coluna "Type of abnormality"/outras se existirem:')
for c in dmid.columns:
    if dmid[c].dtype == object and dmid[c].nunique() < 40 and c not in ('Image', 'Image_s'):
        p('  ', c, dict(dmid[c].fillna('NaN').astype(str).str.strip().value_counts()))

p('\n=== MIAS: planilhas/mias_info.csv ===')
p('Linhas:', len(mias), '| REFNUM únicos:', mias['REF_s'].nunique())
t = mias.groupby('sev').agg(linhas=('REF_s', 'size'), imagens_unicas=('REF_s', 'nunique')).reset_index()
t['mapeado_para'] = t['sev'].map(mapa)
p(t.to_string(index=False))
p('CLASS x SEVERITY (linhas):'); p(pd.crosstab(mias['CLASS'].fillna('NaN'), mias['sev']).to_string())
gm = mias.groupby('REF_s')['sev'].apply(lambda s: '+'.join(sorted(set(s))))
p('Combinações por imagem MIAS:'); p(gm.value_counts().to_string())
p('Imagens MIAS com rótulos B e M simultâneos:', gm[gm.str.contains('B') & gm.str.contains('M')].index.tolist())
mias_png = set(f[:-4].upper() for f in dfo[dfo.base == 'MIAS'].arquivo)
p('PNG MIAS sem linha no CSV:', sorted(mias_png - set(gm.index)), '| linhas CSV sem PNG:', sorted(set(gm.index) - mias_png))

p('\n=== KAU: rótulo = nome da pasta (BI-RADS) ===')
p(dfo[dfo.base == 'KAU'].groupby('pasta_original').size().to_string())
kau = dfo[dfo.base == 'KAU'].copy()
kau['paciente'] = kau['arquivo'].str.extract(r'^(\d{4}_BC\d+)')[0]
p('Pacientes únicos por pasta:'); p(kau.groupby('pasta_original')['paciente'].nunique().to_string())
usados = kau[kau.pasta_original.isin(['birads3/king_birads3', 'birads4', 'birads5'])]
p('Arquivos KAU nas pastas usadas pelo pipeline final (birads3/king_birads3, birads4, birads5):', len(usados))
dn = usados.groupby('arquivo')['pasta_original'].apply(list)
p('Nomes de arquivo repetidos entre essas pastas (colisão -> "if not os.path.exists(destino)" pula a cópia):')
for n, l in dn[dn.str.len() > 1].items():
    p('   ', repr(n), l)
p('Nomes únicos:', dn.size)

# ------------------------------------------------------------------ conjuntos derivados
def varrer(raiz, com_split):
    rows = []
    for root, _, files in os.walk(raiz):
        for f in files:
            if not f.lower().endswith('.png'): continue
            rel = os.path.relpath(os.path.join(root, f), raiz).replace('\\', '/').split('/')
            d = dict(arquivo=f, caminho=os.path.relpath(os.path.join(root, f), BASE).replace('\\', '/'))
            if com_split: d['subconjunto'], d['classe'] = rel[0], rel[1]
            else: d['subconjunto'], d['classe'] = '-', rel[0]
            d['md5'], d['sha256'], d['bytes'] = hashes(os.path.join(root, f))
            rows.append(d)
    return pd.DataFrame(rows)

bal = varrer(os.path.join(BASE, 'datasseBalanceado'), True)
bruto = varrer(os.path.join(BASE, 'dataset_bruto'), False)
modelo = varrer(os.path.join(BASE, 'datassetModelo'), True)

def origem_md5(m):
    l = md5_para_orig.get(m, [])
    return ' | '.join(l) if l else 'SEM CORRESPONDÊNCIA EXATA NAS BASES ORIGINAIS'

dmid_lab = dmid.groupby('Image_s')['cls'].apply(lambda s: '+'.join(sorted(set(s)))).to_dict()
mias_lab = mias.groupby('REF_s')['sev'].apply(lambda s: '+'.join(sorted(set(s)))).to_dict()
mias_cls = mias.groupby('REF_s')['CLASS'].apply(lambda s: '+'.join(sorted(set(s.astype(str))))).to_dict()

def rotulo_original(row):
    o = row['origem_md5']
    if o.startswith('KAU:'):
        return 'BI-RADS ' + re.search(r'birads(\d)', o).group(1) + f' (pasta {o.split(":")[1].split("/")[0]})'
    if o.startswith('MIAS:') or row['arquivo'].lower().startswith('mdb'):
        r = row['arquivo'][:-4].upper()
        return f'SEVERITY={mias_lab.get(r, "?")}; CLASS={mias_cls.get(r, "?")}'
    if o.startswith('DMID:') or '_full' in row['arquivo'].lower():
        r = row['arquivo'].split('_')[0]
        return f'Class of abnormality={dmid_lab.get(r, "?")}'
    return 'NÃO ENCONTRADO'

for df in (bal, bruto, modelo):
    df['base_regra_nome'] = df['arquivo'].apply(regra_nome)
    df['origem_md5'] = df['md5'].apply(origem_md5)
    df['base_md5'] = df['origem_md5'].apply(lambda s: s.split(':')[0] if ':' in s else 'NÃO ENCONTRADA')
    df['rotulo_original'] = df.apply(rotulo_original, axis=1)

bal['paciente_ou_id'] = bal.apply(lambda r: (re.match(r'^(\d{4}_BC\d+)', r.arquivo).group(1) if re.match(r'^(\d{4}_BC\d+)', r.arquivo)
                                            else r.arquivo.split('_')[0].split('.')[0].upper()), axis=1)
cols = ['subconjunto', 'classe', 'arquivo', 'caminho', 'base_regra_nome', 'base_md5', 'origem_md5', 'rotulo_original', 'paciente_ou_id', 'md5', 'sha256', 'bytes']
bal = bal.sort_values(['subconjunto', 'classe', 'arquivo'])
bal[cols].to_csv(os.path.join(OUT_CSV, 'lista_arquivos_treino_validacao_teste.csv'), index=False, encoding='utf-8-sig')
for s in ['treino', 'validacao', 'teste']:
    bal[bal.subconjunto == s][cols].to_csv(os.path.join(OUT_CSV, f'lista_{s}.csv'), index=False, encoding='utf-8-sig')
bruto.to_csv(os.path.join(OUT_CSV, 'dataset_bruto_hash.csv'), index=False, encoding='utf-8-sig')
modelo.to_csv(os.path.join(OUT_CSV, 'datassetModelo_hash.csv'), index=False, encoding='utf-8-sig')

ordem = ['treino', 'validacao', 'teste']
p('\n\n=== TAREFA 4: datasseBalanceado ===')
t1 = pd.crosstab(bal['classe'], bal['subconjunto'], margins=True, margins_name='Total')[ordem + ['Total']]
p('Classe x subconjunto:\n' + t1.to_string()); t1.to_csv(os.path.join(OUT_CSV, 'tab_classe_x_subconjunto.csv'))
t2 = pd.crosstab(bal['classe'], bal['base_regra_nome'], margins=True, margins_name='Total')
p('\nClasse x base (regra de nome do código):\n' + t2.to_string()); t2.to_csv(os.path.join(OUT_CSV, 'tab_classe_x_base_regra_nome.csv'))
t2b = pd.crosstab(bal['classe'], bal['base_md5'], margins=True, margins_name='Total')
p('\nClasse x base (por hash MD5 contra os originais):\n' + t2b.to_string()); t2b.to_csv(os.path.join(OUT_CSV, 'tab_classe_x_base_md5.csv'))
t3 = pd.crosstab(bal['subconjunto'], bal['base_regra_nome'], margins=True, margins_name='Total').reindex(ordem + ['Total'])
p('\nSubconjunto x base (regra de nome):\n' + t3.to_string()); t3.to_csv(os.path.join(OUT_CSV, 'tab_subconjunto_x_base_regra_nome.csv'))
t3b = pd.crosstab(bal['subconjunto'], bal['base_md5'], margins=True, margins_name='Total').reindex(ordem + ['Total'])
p('\nSubconjunto x base (MD5):\n' + t3b.to_string()); t3b.to_csv(os.path.join(OUT_CSV, 'tab_subconjunto_x_base_md5.csv'))
t4 = pd.crosstab([bal['subconjunto'], bal['classe']], bal['base_regra_nome'], margins=True, margins_name='Total')
p('\nSubconjunto x classe x base (regra de nome):\n' + t4.to_string()); t4.to_csv(os.path.join(OUT_CSV, 'tab_subconjunto_classe_base.csv'))
p('\nRótulo original x classe atribuída (datasseBalanceado):')
t5 = pd.crosstab(bal['rotulo_original'].str.replace(r' \(pasta.*', '', regex=True).where(~bal['rotulo_original'].str.startswith('SEVERITY'), bal['rotulo_original'].str.split(';').str[0]), bal['classe'], margins=True)
p(t5.to_string()); t5.to_csv(os.path.join(OUT_CSV, 'tab_rotulo_original_x_classe.csv'))

p('\n=== dataset_bruto (classe x base regra de nome) ===')
p(pd.crosstab(bruto['classe'], bruto['base_regra_nome'], margins=True).to_string())
p('\n=== datassetModelo (subconjunto x classe x base regra de nome) ===')
p(pd.crosstab([modelo['subconjunto'], modelo['classe']], modelo['base_regra_nome'], margins=True).to_string())

# ------------------------------------------------------------------ Tarefa 6
p('\n\n=== TAREFA 6: DESCONHECIDO ===')
p(bal[bal.base_regra_nome == 'DESCONHECIDO'][['subconjunto', 'classe', 'arquivo', 'origem_md5', 'md5']].to_string(index=False))
p('\nArquivos sem correspondência MD5 nas bases originais:')
p(bal[bal.base_md5 == 'NÃO ENCONTRADA'][['subconjunto', 'classe', 'arquivo', 'md5']].to_string(index=False))
p('\nDivergência regra-de-nome vs MD5:')
p(bal[bal.base_regra_nome != bal.base_md5][['subconjunto', 'classe', 'arquivo', 'base_regra_nome', 'base_md5', 'origem_md5']].to_string(index=False))

p('\n=== MIAS: 323 vs 322 ===')
mb = bal[bal.base_regra_nome == 'MIAS']
p('Arquivos MIAS no datasseBalanceado:', len(mb), '| nomes únicos:', mb['arquivo'].str.upper().nunique(), '| MD5 únicos:', mb['md5'].nunique())
rep = mb[mb.duplicated('md5', keep=False)].sort_values('md5')
p('MIAS com MD5 repetido:'); p(rep[['subconjunto', 'classe', 'arquivo', 'rotulo_original', 'md5', 'sha256']].to_string(index=False))
p('Arquivos na pasta original Datassets/MIAS:', int((dfo.base == 'MIAS').sum()))

p('\n=== Duplicatas exatas (MD5) em todo o datasseBalanceado ===')
dups = bal[bal.duplicated('md5', keep=False)].sort_values(['md5', 'subconjunto'])
p('Arquivos envolvidos:', len(dups), '| grupos:', dups['md5'].nunique())
grp = dups.groupby('md5').agg(n=('arquivo', 'size'), arquivos=('caminho', lambda s: ' || '.join(s)),
                              subconjuntos=('subconjunto', lambda s: '+'.join(sorted(set(s)))),
                              classes=('classe', lambda s: '+'.join(sorted(set(s)))),
                              bases=('base_regra_nome', lambda s: '+'.join(sorted(set(s))))).reset_index()
grp['entre_subconjuntos'] = grp['subconjuntos'].str.contains(r'\+')
grp['classes_conflitantes'] = grp['classes'].str.contains(r'\+')
grp.to_csv(os.path.join(OUT_CSV, 'duplicatas_md5_datasseBalanceado.csv'), index=False, encoding='utf-8-sig')
p(grp.drop(columns=['arquivos']).to_string(index=False))
p('\nGrupos com vazamento entre subconjuntos:', int(grp['entre_subconjuntos'].sum()),
  '| grupos com rótulos conflitantes:', int(grp['classes_conflitantes'].sum()))
p('Pares de subconjuntos afetados:', grp[grp.entre_subconjuntos]['subconjuntos'].value_counts().to_dict())
p('Bases dos grupos duplicados:', grp['bases'].value_counts().to_dict())

p('\n=== Mesmo nome de arquivo em pastas diferentes (datasseBalanceado) ===')
dn = bal[bal.duplicated('arquivo', keep=False)].sort_values('arquivo')
p('Arquivos:', len(dn), '| nomes:', dn['arquivo'].nunique())
p(dn.groupby('arquivo').apply(lambda d: '; '.join(d.subconjunto + '/' + d.classe), include_groups=False).value_counts().to_string())

p('\n=== Sobreposição de PACIENTE/ID entre subconjuntos (KAU = ano_BCxxxxx; DMID = IMGxxx; MIAS = mdbxxx) ===')
pid = bal.groupby(['base_regra_nome', 'paciente_ou_id'])['subconjunto'].apply(lambda s: '+'.join(sorted(set(s)))).reset_index()
pid['multi'] = pid['subconjunto'].str.contains(r'\+')
p(pid.groupby('base_regra_nome').agg(ids=('paciente_ou_id', 'size'), ids_em_mais_de_um_subconjunto=('multi', 'sum')).to_string())
pid[pid.multi].to_csv(os.path.join(OUT_CSV, 'ids_em_multiplos_subconjuntos.csv'), index=False, encoding='utf-8-sig')

# ------------------------------------------------------------------ Tarefa 5: rastreio contagens até o conjunto final
p('\n\n=== TAREFA 5: contagem por rótulo original nos arquivos finais (datasseBalanceado) ===')
for b in ['DMID', 'KAU', 'MIAS']:
    sub = bal[bal.base_regra_nome == b]
    p(f'\n{b}: {len(sub)} arquivos | nomes únicos {sub.arquivo.nunique()} | MD5 únicos {sub.md5.nunique()}')
    p(pd.crosstab(sub['rotulo_original'].str.replace(r' \(pasta.*', '', regex=True), sub['classe'], margins=True).to_string())
kb = bal[bal.base_md5 == 'KAU']
p('\nKAU por pasta original (MD5):'); p(kb['origem_md5'].str.split(r' \| ').str[0].str.extract(r'KAU:([^/]+(?:/king_birads3)?)')[0].value_counts().to_string())

# ------------------------------------------------------------------ Simulação somente-leitura de SepararPastasSobrepostasDMID
p('\n\n=== SIMULAÇÃO SOMENTE-LEITURA: SepararPastasSobrepostasDMID (criar_datasset.py L95-180) ===')
import cv2
dmid_tiff_dir = os.path.join(BASE, 'Datassets', 'DMID_PNG', '1024', 'TIFF')
dmid_mask_dir = os.path.join(BASE, 'Datassets', 'DMID_PNG', '1024', 'Masks')
gerados_sobrep = {'Sem_Tumor': set(), 'Benigno': set(), 'Maligno': set()}
falhas_sobrep = collections.Counter()
pulados_duplicado = collections.Counter()
for _, linha in dmid.iterrows():
    nome_arq = str(linha['Image']).strip()
    arq_png = nome_arq + '.png'
    arq_crop = nome_arq + '_crop.png'
    classe = str(linha['Class of abnormality']).strip().upper()
    if pd.isna(linha['Class of abnormality']):
        rotulo = 'Sem_Tumor'
    elif classe == 'M':
        rotulo = 'Maligno'
    elif classe == 'B':
        rotulo = 'Benigno'
    else:
        falhas_sobrep[f'ignorado_classe_{classe}'] += 1
        continue
    p_img = os.path.join(dmid_tiff_dir, arq_png)
    p_masc = os.path.join(dmid_mask_dir, arq_png)
    if rotulo == 'Sem_Tumor':
        if not os.path.exists(p_img):
            falhas_sobrep['Sem_Tumor_img_nao_encontrada'] += 1
            continue
        gerados_sobrep['Sem_Tumor'].add(arq_png)
        continue
    if not os.path.exists(p_img):
        falhas_sobrep[f'{rotulo}_img_nao_encontrada'] += 1
        continue
    if not os.path.exists(p_masc):
        falhas_sobrep[f'{rotulo}_mascara_nao_encontrada'] += 1
        continue
    img_cv = cv2.imread(p_img, cv2.IMREAD_GRAYSCALE)
    masc_cv = cv2.imread(p_masc, cv2.IMREAD_GRAYSCALE)
    if img_cv is None or masc_cv is None:
        falhas_sobrep[f'{rotulo}_leitura_none'] += 1
        continue
    masc_bin = (masc_cv > 0).astype(np.uint8) * 255
    if np.sum(masc_bin) == 0:
        falhas_sobrep[f'{rotulo}_mascara_vazia'] += 1
        continue
    cy, cx = np.where(masc_bin > 0)
    x_min, x_max = cx.min(), cx.max()
    y_min, y_max = cy.min(), cy.max()
    larg, alt = x_max - x_min, y_max - y_min
    x_min = max(int(x_min - 0.2 * larg), 0); x_max = min(int(x_max + 0.2 * larg), masc_bin.shape[1])
    y_min = max(int(y_min - 0.2 * alt), 0); y_max = min(int(y_max + 0.2 * alt), masc_bin.shape[0])
    img_sob = cv2.bitwise_and(img_cv, img_cv, mask=masc_bin)
    recorte = img_sob[y_min:y_max, x_min:x_max]
    if np.sum(recorte) == 0:
        falhas_sobrep[f'{rotulo}_recorte_vazio'] += 1
        continue
    if arq_crop in gerados_sobrep[rotulo]:
        pulados_duplicado[rotulo] += 1
    else:
        gerados_sobrep[rotulo].add(arq_crop)

p('Arquivos únicos gerados por classe:', {k: len(v) for k, v in gerados_sobrep.items()},
  '| Total:', sum(len(v) for v in gerados_sobrep.values()))
p('Linhas ignoradas/falhas:', dict(falhas_sobrep))
p('Linhas puladas porque *_crop.png já existia na mesma classe:', dict(pulados_duplicado))

p('\nFIM')
LOG.close()
