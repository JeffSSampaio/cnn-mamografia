# -*- coding: utf-8 -*-
import os, sys, io, contextlib, pandas as pd
os.environ['COLUMNS'] = '140'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import keras

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(BASE, 'bloco_b', 'saidas', '21_summary_e_detalhes.txt')
buf = io.StringIO()

for mname in ['ModeloCnn.keras', 'Modelo.keras']:
    m = keras.models.load_model(os.path.join(BASE, 'bloco_b', 'modelos_copia', mname), compile=False)
    buf.write(f'=== {mname} ===\n')
    with contextlib.redirect_stdout(buf):
        m.summary(line_length=120)
    buf.write('\nCamadas detalhadas (nome, classe, output_shape, total, treinaveis, nao_treinaveis):\n')
    for l in m.layers:
        tr = sum(int(w.shape.num_elements()) for w in l.trainable_weights)
        ntr = sum(int(w.shape.num_elements()) for w in l.non_trainable_weights)
        buf.write(f'  {l.name:28s} {l.__class__.__name__:24s} {str(getattr(l, "output_shape", "?")):20s} total={l.count_params():7d} tr={tr:7d} ntr={ntr:4d}\n')
    buf.write('\n')

# Also inspect timestamps of all planilhas and Datassets/MIAS, KAU, DMID files (min/max mtime)
buf.write('=== TIMESTAMPS DE ARQUIVOS EM planilhas/, modelocnn/, Datassets/ ===\n')
for pasta in ['planilhas', 'modelocnn', 'Datassets/MIAS', 'Datassets/KAU', 'Datassets/DMID_PNG', 'datassetModelo', 'dataset_bruto', 'datasseBalanceado']:
    p = os.path.join(BASE, pasta)
    mtimes = []
    for r, _, fs in os.walk(p):
        for f in fs:
            mtimes.append(os.path.getmtime(os.path.join(r, f)))
    if mtimes:
        t0 = pd.to_datetime(min(mtimes), unit='s', utc=True).tz_convert('America/Sao_Paulo')
        t1 = pd.to_datetime(max(mtimes), unit='s', utc=True).tz_convert('America/Sao_Paulo')
        buf.write(f'  {pasta:22s}: n={len(mtimes):5d} | min_mtime={t0} | max_mtime={t1}\n')

# Check specific file mtimes in planilhas and modelocnn
for sub in ['planilhas', 'modelocnn']:
    p = os.path.join(BASE, sub)
    for f in sorted(os.listdir(p)):
        fp = os.path.join(p, f)
        mt = pd.to_datetime(os.path.getmtime(fp), unit='s', utc=True).tz_convert('America/Sao_Paulo')
        buf.write(f'    {sub}/{f:48s} size={os.path.getsize(fp):8d} mtime={mt}\n')

txt = buf.getvalue()
open(OUT, 'w', encoding='utf-8').write(txt)
print(txt)
