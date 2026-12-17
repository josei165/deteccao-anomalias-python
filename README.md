# Detecção de fraude em cartão de crédito

Projeto de classificação com dados reais de transações de cartão de crédito (284.807 transações, 492 fraudes). O notebook percorre o pipeline inteiro: exploração, tratamento do desbalanceamento, comparação de modelos, ajuste de limiar e explicação com SHAP.

- **Notebook:** [`deteccao_fraude.ipynb`](deteccao_fraude.ipynb), com todas as saídas salvas (tabelas e curvas)
- **Base:** lida direto do link, sem baixar o arquivo: https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv

## 1. O problema e por que o desbalanceamento muda a avaliação

Só 0,17% das transações são fraude (492 de 284.807). Um modelo que responde "não é fraude" para tudo acerta 99,83% e não encontra nenhuma fraude. Por isso a acurácia não serve aqui, e a avaliação foca na classe de fraude (classe 1):

- **Recall:** das fraudes reais, quantas o modelo encontrou.
- **Precisão:** das transações marcadas como fraude, quantas eram fraude de fato.
- **F1:** equilíbrio entre as duas.
- **PR-AUC:** resume a curva de precisão × recall, a mais informativa em base desbalanceada.

Na prática: todos os modelos testados passam de 99,9% de acurácia, mas o recall varia de 0,62 a 0,92. A acurácia esconde essa diferença.

## 2. Preparação dos dados

- Sem valores nulos. Há 1.081 linhas duplicadas, que mantive (a base é de transações reais e a remoção não faz parte do roteiro).
- `Amount` é muito assimétrico, então criei `Amount_log = log1p(Amount)`.
- `Time` e `Amount_log` padronizados com `StandardScaler` (V1 a V28 já vêm de um PCA).
- Separação 80/20 com `stratify=y`: treino com 227.845 linhas (394 fraudes, 0,173%) e teste com 56.962 linhas (98 fraudes, 0,172%).
- O scaler é ajustado só no treino e, na etapa de ajuste, fica dentro de um `Pipeline`, evitando vazamento de dados na validação cruzada.

## 3. Comparação entre os modelos

Conjunto de teste, classe de fraude, limiar 0,5:

| Modelo | Recall | Precisão | F1 | PR-AUC |
|---|---|---|---|---|
| Regressão logística (baseline) | 0,622 | 0,824 | 0,709 | 0,739 |
| Random Forest (`class_weight="balanced"`) | 0,755 | 0,949 | 0,841 | 0,865 |
| XGBoost (`scale_pos_weight` ≈ 577) | 0,837 | 0,863 | 0,850 | 0,881 |

O XGBoost teve o maior recall e o maior PR-AUC. O Random Forest foi o mais preciso, mas deixou passar mais fraudes (74 de 98 encontradas, contra 82 do XGBoost). A regressão logística, mesmo sendo um baseline simples, já passa de 99,9% de acurácia, o que mostra por que essa métrica engana.

Comparação com reamostragem (XGBoost sem peso de classe, reamostragem só no treino):

| Variante | Recall | Precisão | F1 | PR-AUC |
|---|---|---|---|---|
| XGBoost sem tratamento | 0,816 | 0,941 | 0,874 | 0,876 |
| XGBoost + oversampling | 0,867 | 0,867 | 0,867 | 0,883 |
| XGBoost + undersampling | 0,918 | 0,036 | 0,069 | 0,686 |

O undersampling tem o maior recall, mas marca tantas transações normais como fraude que a precisão cai para 3,6%, o que o torna inviável. O oversampling foi o melhor equilíbrio da tabela.

## 4. Limiar de decisão e SHAP

Fiz o ajuste com um `Pipeline` (padronização + XGBoost) e `GridSearchCV` com 3 folds estratificados, escolhendo por recall e acompanhando o PR-AUC. Melhor combinação: `learning_rate=0.05`, `max_depth=3`, `n_estimators=200` (recall médio na validação cruzada de 0,868).

| Configuração | Recall | Precisão | F1 | PR-AUC |
|---|---|---|---|---|
| XGBoost ajustado, limiar 0,5 | 0,888 | 0,215 | 0,346 | 0,766 |
| XGBoost ajustado, limiar 0,3 | 0,908 | 0,096 | 0,174 | 0,766 |

- **Escolher só por recall tem custo.** O modelo ajustado encontra mais fraudes (87 de 98), mas a precisão despenca (21%) e o PR-AUC fica abaixo do XGBoost sem ajuste (0,766 contra 0,881).
- **Limiar 0,3:** baixar de 0,5 para 0,3 pega cerca de 2 fraudes a mais (87 → 89), mas passa de aproximadamente 405 para 925 transações marcadas, ou seja, mais de 500 alarmes falsos a mais. A varredura de limiares no notebook mostra que o recall quase não se move entre 0,3 e 0,8, enquanto a precisão sobe bastante. **Decisão:** manter o limiar em 0,5 (ou até mais alto) para esse modelo, porque o ganho de recall do 0,3 não compensa o custo. Em um cenário em que perder uma fraude custa muito mais do que revisar um alarme falso, o limiar mais baixo poderia fazer sentido.
- **Modelo que eu recomendaria:** XGBoost com oversampling ou com `scale_pos_weight`, limiar 0,5, por terem o melhor equilíbrio entre recall e precisão.
- **SHAP:** as variáveis de maior impacto médio foram **V14 e V4** (de longe as maiores), seguidas de **V10 e V12**. A importância do XGBoost também coloca V14 e V10 no topo. Como V1 a V28 são componentes de um PCA anonimizado, a explicação aponta quais componentes pesaram, não o motivo em termos do mundo real. O notebook traz ainda a explicação de uma fraude individual (probabilidade estimada de 0,999).

**Ressalva:** o teste tem apenas 98 fraudes, então diferenças de 1 ou 2 fraudes (cerca de 1 ponto de recall) podem ser ruído de amostragem.

## 5. O que mudei em relação ao que a Expert fez

Além do roteiro básico, o notebook inclui:

- Teste de **undersampling e oversampling** (apenas no treino, via `imblearn.Pipeline`), comparando recall, precisão e F1.
- `GridSearchCV` com **duas métricas** (recall e PR-AUC) e **varredura completa de limiares** em vez de testar só o 0,3.
- Matrizes de confusão e PR-AUC na tabela de comparação, além do relatório de classificação.
- Verificação explícita de vazamento de dados (scaler ajustado só no treino).
- Discussão do custo de escolher o modelo só por recall.

## Como rodar

1. Abra `deteccao_fraude.ipynb` no Google Colab (Arquivo → Fazer upload de notebook).
2. Execute em *Ambiente de execução → Executar tudo*. O Random Forest e o `GridSearchCV` levam alguns minutos.

Para rodar localmente: `pip install -r requirements.txt`.

## Estrutura

```
.
├── deteccao_fraude.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```
