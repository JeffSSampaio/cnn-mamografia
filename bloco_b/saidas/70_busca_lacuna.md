# Registro de Busca Bibliográfica da Lacuna (Tarefa T3 — Comentário `id=4`)

- **Data da execução da busca:** `16 de dezembro de 2026` (`2026-12-16`)
- **Bases / índices consultados:**
  1. Índice acadêmico internacional via busca web e APIs abertas de metadados (**Google Scholar / web acadêmica, arXiv API, Crossref API, medRxiv, PubMed Central / NIH**)
  2. **SBC OpenLib (SOL)** — Biblioteca Digital da Sociedade Brasileira de Computação (`sol.sbc.org.br`)

---

## 1. Strings de Busca Executadas e Resultados

| # | Base / Escopo | String de busca exata | Estudos que auditam a combinação **DMID + KAU-BCMD + MIAS** | Observações / Achados |
|---:|---|---|:---:|---|
| 1 | Web acadêmica / índices internacionais | `"DMID" "KAU-BCMD" "MIAS" mammography` | **0** | As três bases aparecem citadas individualmente ou em revisões gerais de mamografia, mas nenhum artigo combina e audita simultaneamente os três espelhos públicos nem diagnostica falha de CNN sobre essa tripla. |
| 2 | Web acadêmica / arXiv / medRxiv / Crossref | `"DMID" "KAU-BCMD" mammography "data leakage" OR "duplicate" OR "audit"` | **0** *(para a tripla)* | Identificados **2 trabalhos correlatos relevantes** sobre partes do conjunto (detalhados na Seção 2 abaixo): Toufah et al. (2026, arXiv) auditam *label leakage* no **KAU-BCMD** (inclusive espelho do Kaggle); Bhole et al. (2025, *Mammo-Bench*) unificam **DMID** e **KAU-BCMD** (sem MIAS). |
| 3 | SBC OpenLib (`sol.sbc.org.br`) | `"DMID" OR "KAU-BCMD" mamografia` | **0** | Nenhuma ocorrência direta para DMID ou KAU-BCMD nos anais/periódicos indexados na SOL. |
| 4 | SBC OpenLib (`sol.sbc.org.br`) | `mamografia "vazamento de dados" OR "data leakage" OR "MIAS"` | **0** | Há artigos na SOL usando apenas a base MIAS em sistemas CAD (ex.: SBCAS) e artigos independentes sobre *data leakage* em outras áreas, sem cruzamento nem auditoria combinada com DMID e KAU-BCMD. |

---

## 2. Trabalhos Correlatos Relevantes Encontrados (para decisão do autor — NÃO inseridos no `.docx`)

Embora **nenhum** estudo encontrado audite a combinação `DMID + KAU-BCMD + MIAS` nem documente o diagnóstico de falha de treinamento (`BatchNormalization` / colapso de predição) sobre essa combinação — o que **preserva integralmente a lacuna restrita declarada na subseção 2.3** —, dois trabalhos recentes dialogam diretamente com a subseção 2.2 (*Vazamento de dados, atalhos e falhas metodológicas*):

### Estudo A — Auditoria de *label/shortcut leakage* incluindo o KAU-BCMD (e espelho do Kaggle)
- **Referência verificada via API oficial do arXiv (`http://export.arxiv.org/api/query`):**  
  TOUFAH, Achraf; SAAD, Rana; EL HAFIDI, Moulay Youssef. **Label leakage through file headers: geometry and batch confounds in public mammography datasets, and a pre-training acceptance gate.** *arXiv preprint* `arXiv:2611.32899v2`, submetido em 24 nov. 2026, revisado (v2) em 3 dez. 2026. Código e tabelas derivadas: `https://doi.org/10.5281/zenodo.24372683`.
- **O que faz:** Aplica controles pré-treinamento (geometria da imagem, textura global, prefixo de subcoleção) a seis bases públicas de mamografia (`KAU-BCMD`, `CMMD`, `CBIS-DDSM`, `M-SYNTH`, `INbreast` e `VinDr-Mammo` — **não inclui DMID nem MIAS**). No **KAU-BCMD**, demonstra que apenas a geometria prediz a classe BI-RADS com `AUC = 1,0000` em cópia local e `AUC` média de `0,979` em arquivo público do Kaggle (e `0,847` apenas por textura global após redimensionamento), propondo um portão de aceitação pré-treinamento.
- **Por que depende de decisão do autor:** É um *preprint* muito recente (nov./dez. 2026, em avaliação no periódico *DMLR*). Algumas revistas aceitam citação de *preprints* arXiv; outras preferem apenas artigos já revisados por pares.

### Estudo B — Benchmark multi-base que inclui DMID e KAU-BCMD (sem MIAS)
- **Referência verificada via API oficial do Crossref (`https://api.crossref.org/works`):**  
  BHOLE, Gaurav; SUBA, S.; PAREKH, Nita. **Mammo-Bench: A Large-Scale Benchmark Dataset of Mammography Images.** Springer, nov. 2025. `DOI: 10.1007/978-3-032-02489-3_11` (preprint anterior em *medRxiv*, fev. 2025, `DOI: 10.1101/2025.01.31.25321510`).
- **O que faz:** Consolida 19.731 imagens (6.500 pacientes) de seis bases públicas (`DDSM`, `INbreast`, `KAU-BCMD`, `CMMD`, `CDD-CESM` e `DMID` — **não inclui MIAS**), com pipeline de segmentação da mama e remoção do músculo peitoral para treinamento de modelos de referência, sem auditar cópias idênticas/conflitos de rótulo nos espelhos do Kaggle de DMID+KAU-BCMD+MIAS.

---

## 3. Redação Pronta para a Subseção 2.3 (após decisão do autor)

- **Opção 1 (sem citar *preprints* novos, registrando apenas a busca da lacuna restrita):**  
  > *"Em busca realizada em bases indexadas internacionais e na Biblioteca Digital da SBC (SBC OpenLib) em 16 de dezembro de 2026, com combinações dos termos 'DMID', 'KAU-BCMD', 'MIAS', 'mammography', 'data leakage' e 'duplicate', não foram encontrados estudos que auditem a combinação de espelhos públicos das bases DMID, KAU-BCMD e MIAS ou que documentem o diagnóstico de falha de uma CNN treinada sobre essa combinação."*
- **Opção 2 (citando Toufah et al., 2026 na subseção 2.2 como evidência complementar de *shortcut/leakage* no KAU-BCMD, e aplicando a Opção 1 na subseção 2.3):**  
  Reforça a discussão de atalhos no KAU-BCMD e mantém intacta a lacuna sobre a auditoria combinada `DMID + KAU-BCMD + MIAS` e a falha de otimização.
