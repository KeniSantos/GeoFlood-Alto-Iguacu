# Suscetibilidade a Inundações na Sub-bacia do Rio Palmital e Calha do Alto Iguaçu

Pipeline em Python para o desenvolvimento de um modelo preditivo de suscetibilidade a inundações na **Sub-bacia do Rio Palmital e calha do Alto Iguaçu**, com foco na área urbana da região de **Pinhais, leste de Curitiba e Colombo**, exportando camadas e métricas para visualização interativa em HTML/Leaflet.

> **Aviso:** Este mapa indica suscetibilidade relativa baseada em relevo e cobertura do solo (HAND, elevação, declividade e MapBiomas). Não garante ocorrência de inundação nem substitui modelagem hidrodinâmica ou análise da rede de drenagem.

## Dados, Modelagem e Pós-processamento

* **Recorte espacial e área urbana:** delimitação da Sub-bacia do Rio Palmital e calha do Alto Iguaçu (`mascara_base.gpkg`), restrita à mancha urbana identificada pelo IBGE na escala 1:250.000 (`classes_de_solo_e_ocupacao.gpkg`) na região de **Pinhais, leste de Curitiba e Colombo**.
* **Relevo e HAND:** rasters de 30 m (`hand.tif`, `elevation.tif`, `slope.tif`) derivados de dados Copernicus.
* **Cobertura do solo:** raster de 30 m do MapBiomas (`mapbiomas_coverage.tif`), alinhado à grade dos demais rasters.
* **Histórico de inundações (`inundacao.gpkg`):** registros de ocorrências levantados a partir de estudos regionais — incluindo o **Plano Municipal de Redução de Riscos (PMRR) de Colombo — Relatório 01 (2024)** (setores de perigo com inundações já registradas) — complementados manualmente com imagens de redes sociais e notícias locais.
* **Amostragem (Inundação vs. Não Inundação):**
  * **Inundação (classe 1):** pontos sorteados dentro das manchas mapeadas na área urbana, proporcionais à área de cada polígono.
  * **Não inundação (classe 0 / pseudo-ausências):** pontos sorteados na área urbana remanescente (fora das manchas e de um *buffer* de 30 m), filtrados por HAND semelhante e dispersos via KMeans. Representam áreas **sem registro na base**, e não certeza absoluta de que nunca inundam.
* **Pós-processamento espacial:** após a predição pixel a pixel com `RandomForestClassifier`, a probabilidade passa por um **filtro de mediana (`5x5`)** para suavizar serrilhados, seguido de **operações morfológicas (`binary_opening` e `binary_closing`)**, filtro de área mínima de pixels e simplificação geométrica para remover pontos soltos/ruídos isolados antes da exportação em GeoJSON.

## Limitações e Transparência Metodológica

* **Escassez de dados históricos:** poucos registros oficiais georreferenciados disponíveis na região, exigindo validação e complementação via notícias e redes sociais.
* **Precipitação (ERA5-Land 9 km) descartada:** a ideia inicial de incluir chuva do ERA5-Land foi abandonada porque a resolução espacial (~9 km) é muito grosseira para a escala urbana local, deixando o modelo "preguiçoso" (baixo poder discriminatório).
* **Exclusão de áreas florestais:** a análise foi restrita à área urbana do IBGE (1:250.000). Incluir regiões de floresta fazia o modelo contrastar morros vegetados com a cidade, superestimando o risco e classificando quase toda a área urbana como alagável.
* **Distância de rios (OSM) omitida:** incluir a proximidade da hidrografia enviesava o modelo, marcando praticamente todas as margens de rios como de alta suscetibilidade.
* **Uso de Inteligência Artificial:** ferramentas de IA generativa foram utilizadas como apoio técnico ao longo do projeto, auxiliando no desenvolvimento do pipeline em Python, nos ajustes de pós-processamento espacial e na estruturação dos resultados, sempre com supervisão, validação dos dados e decisões metodológicas conduzidas pelo autor.

## Como Executar

1. **Instale as dependências com o `uv`:**
   ```bash
   uv sync
   ```

2. **Configure o `.env`:** adicione as variáveis/credenciais de acesso aos dados da Copernicus.

3. **Baixe e prepare os dados estáticos (`static/`):**
   ```bash
   uv run python src/load_static.py
   ```

4. **Execute o modelo e gere as saídas (`saida_modelo/`):**
   ```bash
   uv run python src/prediction_pipeline.py
   ```

5. **Suba um servidor local para abrir o `doc/index.html`:**
   ```bash
   uv run python -m http.server 8000
   ```
   Acesse `http://localhost:8000/doc/index.html` no navegador.

## Reprodutibilidade e Saídas (`saida_modelo/`)

O pipeline utiliza semente fixa (`SEED = 42`), garantindo resultados determinísticos. Mesmo assim, recomenda-se manter os arquivos de `saida_modelo/` versionados para visualização imediata no Leaflet:

* `susceptibilidade_urbana.geojson`: polígonos limpos em `EPSG:4326` (`classe`, `nivel`, `prob_media`, `prob_max`, `area_m2`).
* `area_urbana.geojson`: limite da área urbana avaliada dentro das sub-bacias em `EPSG:4326`.
* `resumo_suscetibilidade.json`: métricas da validação espacial (`GroupKFold`), importância das variáveis e áreas por zona.

## Resumo dos Resultados

### Zonas de Suscetibilidade (Área Urbana Avaliada: 144,31 km²)

| Zona | Faixa de Probabilidade | Área (km²) | % da Área Urbana |
| :--- | :--- | :---: | :---: |
| **Baixa** | `0.60` a `< 0.70` | 10,269 | 7,11% |
| **Média** | `0.70` a `< 0.80` | 2,388 | 1,65% |
| **Alta** | `>= 0.80` | 3,746 | 2,60% |

### Desempenho do Modelo (Validação Espacial — `GroupKFold`)

| Métrica | Valor | Observação |
| :--- | :---: | :--- |
| **ROC-AUC (OOF)** | `0,750` | Predição fora dos blocos de treino |
| **ROC-AUC (Média CV)** | `0,766` | Média entre os folds espaciais |
| **Average Precision (OOF)** | `0,770` | Área sob a curva Precisão-Recall |
| **Precisão (corte 0,60)** | `0,797` | Acertos entre os preditos como inundação |
| **Recall (corte 0,60)** | `0,530` | Cobertura dos pontos reais de inundação |
| **F1-Score (corte 0,60)** | `0,637` | Média harmônica entre precisão e recall |
| **Acurácia (corte 0,60)** | `0,698` | 173 VN, 106 VP, 27 FP, 94 FN (400 amostras) |

### Importância das Variáveis e Amostras

| Variável | Importância (%) | Detalhes das Amostras |
| :--- | :---: | :--- |
| **HAND (`hand`)** | 43,5% | Mediana HAND: **1,60 m** (inundação) vs. **10,37 m** (não inundação) |
| **Elevação (`elevation`)** | 36,1% | 400 pontos totais (200 por classe) |
| **Declividade (`slope`)** | 18,5% | Derivada do MDE Copernicus (30 m) |
| **Cobertura (`MapBiomas`)** | 2,0% | Soma das classes codificadas (`mb_1` a `mb_5`) |

## Referências

* **PMRR Colombo (2024):** Prefeitura Municipal de Colombo. *Plano Municipal de Redução de Riscos (PMRR) — Relatório 01: Plano de Trabalho e Mapeamento de Setores de Risco*. [PDF](https://prefeitura.colombo.pr.gov.br/wp-content/uploads/2024/08/Relatorio1_PMRR_PlanoTrabalho_Colombo_jul2024.pdf)
* **Random Forest e Suscetibilidade a Inundações:** *Flood susceptibility mapping using Random Forest and Support Vector Machine models with different kernel types*. Revista do Departamento de Geografia (USP). [Artigo](https://revistas.usp.br/rdg/en/article/view/213348)
* **Bacia do Rio Palmital / Intervenções:** PINHEIRO, Andrea Magnuski. *Identificação de possíveis intervenções voltadas para a redução de riscos de inundações na bacia hidrográfica do rio Palmital*. Repositório Institucional UTFPR. [Trabalho](https://repositoriocopia.utfpr.edu.br/jspui/handle/1/1177)