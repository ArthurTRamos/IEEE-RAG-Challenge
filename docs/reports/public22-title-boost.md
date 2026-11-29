# Correspondência entre o título do artigo e a pergunta

O experimento aplica um fator de **1,10** ao score de recuperação de cada trecho pertencente a um artigo identificado pelo título. Nas 22 perguntas públicas, o fator foi aplicado em oito perguntas de IA. Os oito pares pergunta–artigo receberam grau 2 de relevância nos julgamentos locais.

## Como funciona

1. **Obter o título.** Durante a indexação, a implementação procura primeiro um item marcado como título pelo Docling, depois um cabeçalho na abertura do Markdown e, por fim, o campo `title` dos metadados do PDF. Descarta rótulos genéricos como *Abstract* e *Research Article*. Cada trecho carrega o título aceito em `document_title`.
2. **Identificar a menção na pergunta.** O código procura o título completo como sequência contígua de palavras após normalizar caixa, acentos, espaços e pontuação. Também aceita um nome de uma palavra antes de dois-pontos ou uma sigla entre parênteses, com pelo menos quatro caracteres sem contar espaços. Um nome curto precisa identificar um único artigo no índice. Para nomes originalmente em maiúsculas, a menção precisa ter uma maiúscula além do primeiro caractere. Isso evita que *Face* no começo de uma frase acione `FACE`. A normalização preserva sufixos como `++`, que distinguem `ZeroDiff++` de `ZeroDiff`.
3. **Multiplicar depois da fusão.** O código calcula o RRF ponderado de MiniLM e BM25, multiplica os scores dos trechos dos artigos identificados e então ordena o ranking. Um trecho com score RRF de 0,020 passa a 0,022 se o artigo der match. O fator dos demais trechos é 1,00. O valor `TITLE_MULTIPLIER = 1.00` desativa a etapa de correspondência e serve de controle. A seleção percorre o ranking final com o orçamento de 10.000 tokens de texto dos trechos.

[Extração e correspondência](../../src/retrieval.py#L84) · [Multiplicação dos scores](../../src/retrieval.py#L193) · [Configuração da submissão](../../src/main.py#L84)

## As oito perguntas que acionaram o multiplicador

A coluna de contexto compara a sequência dos trechos selecionados antes de montar o prompt. Ela pode mudar por reordenação, por troca de trechos ou pelos dois efeitos. O grau 2 é o maior grau dos julgamentos locais.

| ID | Expressão na pergunta | Artigo | Regra acionada | Efeito observado |
| --- | --- | --- | --- | --- |
| 11 | Título de *OneSearch* entre aspas, além do nome `OneSearch` | `AI-001` | Título completo e nome antes de dois-pontos. O fator é aplicado uma vez por trecho. | A sequência do contexto mudou. |
| 12 | `ONB-MACF` | `AI-004` | Sigla entre parênteses no título de *Overlap Number of Balls Model-Agnostic Counterfactuals*. | A sequência do contexto mudou. |
| 13 | `properties of lush spaces and applications to Banach spaces with numerical index 1` | `AI-007` | Título completo. A normalização igualou a pergunta ao título extraído em maiúsculas. | Os scores do artigo subiram e a sequência do contexto foi igual à do controle. |
| 15 | `WinStat`, na pergunta sobre a janela para uma sequência de comprimento 512 | `AI-010` | Nome antes de dois-pontos. | O trecho `AI-010.pdf#1`, julgado de grau 2, entrou no contexto. |
| 19 | `WinStat`, na pergunta sobre a normalização de pesos do WinStatFlex | `AI-010` | O nome `WinStat` aparece como palavra inteira. | A sequência do contexto mudou. |
| 20 | `ZeroDiff (solidified visual-semantic correlation in zero-shot learning)` | `AI-014` | Título completo após normalizar os parênteses e os dois-pontos. O nome curto também dá match. | `AI-014` subiu para o primeiro lugar no ranking documental e o nDCG@10 da pergunta aumentou 0,2033. |
| 24 | `GPAIS`, na pergunta sobre aprendizado ativo | `AI-021` | Sigla entre parênteses no título extraído. A frase de título abreviado usada na pergunta difere do título completo do PDF. | Os scores do artigo subiram e a sequência do contexto foi igual à do controle. |
| 25 | `Mamba`, na pergunta sobre *selective copying* | `AI-022` | Nome antes de dois-pontos no título *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*. | A sequência do contexto mudou. |

[Perguntas da amostra pública](../../IEEE-CIS-DSQA-Starter-Kit/sample/sample_qa.json) · [Julgamentos documentais](../../experiments/evaluation/public-22/judgments.json)

## Resultado e limites da avaliação

O teste pareado usou 5.156 trechos de 64 PDFs, os mesmos embeddings MiniLM e o mesmo tokenizer do OLMo para os dois fatores. Usou RRF com `k=60`, pesos 1,00 para o canal denso e 0,75 para BM25, e BM25 com spaCy, `k1=1.25` e `b=0.75`. A comparação reutilizou o Markdown Docling salvo, com títulos obtidos do cabeçalho inicial ou dos metadados para 46 PDFs. O caminho de indexação da submissão também consulta os itens estruturados do Docling.

| Métrica nas 22 perguntas | Controle 1,00 | Multiplicador 1,10 |
| --- | ---: | ---: |
| nDCG documental@1 | 0,8788 | 0,9091 |
| nDCG documental@10 | 0,9059 | 0,9151 |
| Recall de documentos de grau 2 no contexto | 97,73% | 97,73% |

A pergunta 20 respondeu por todo o ganho de nDCG na amostra. Nas 14 perguntas sem correspondência, incluindo as dez de DONES, a sequência dos trechos selecionados foi idêntica. A validação com perguntas artificiais sobre três PDFs reais confirmou um título com variação de hífen, a distinção entre `ZeroDiff` e `ZeroDiff++` e o fator neutro para uma pergunta genérica. Os testes novos também confirmaram que siglas ambíguas ficam sem multiplicador.

A correspondência levou cerca de 0,8 ms por pergunta em CPU e o ZIP de validação ficou em 411,4 MB. A medição cobre recuperação. A acurácia das respostas do OLMo e o tempo total na H100 seguem sem medição. [Testes automatizados](../../tests/test_hybrid.py#L82)

Para repetir a comparação a partir dos PDFs locais, rode os dois fatores com o mesmo tokenizer. Esse comando refaz a extração Docling, por isso pode captar títulos que o replay do Markdown salvo não captou.

```bash
for fator in 1.00 1.10; do
  .venv/bin/python tools/run_retrieval.py \
    --method hybrid --k1 1.25 --b 0.75 --rrf-k 60 \
    --dense-weight 1.0 --bm25-weight 0.75 --title-multiplier "$fator" \
    --tokenizer models/olmo-tokenizer \
    --output-dir "experiments/runs/public22-title-boost-$fator"
done
```

## Segundo experimento com um fator maior para o título completo

O novo parâmetro `full_title_multiplier` separa o título completo dos nomes curtos. O título completo exige todas as palavras, em sequência e na ordem do título extraído, após a mesma normalização. Omitir até mesmo um artigo como `A` impede que a consulta receba o fator maior. Se ela contiver um nome curto válido, recebe **1,10**. Sem correspondência, recebe **1,00**. Quando o título completo e seu nome curto aparecem juntos, aplica-se somente o fator do título completo.

O teste comparou quatro configurações sobre o mesmo corpus e as mesmas entradas de RRF por pergunta. Além das 22 perguntas públicas, foram criadas oito perguntas com título completo, quatro por domínio, e dois controles artificiais, um com nome curto e um sem menção. Para as perguntas artificiais, o único rótulo é o ID do artigo-alvo. Medimos a posição do primeiro trecho do artigo e quantos trechos dele aparecem no top 10 e no top 20 do ranking, antes de selecionar o contexto.

| Configuração | Título completo | Nome curto | Sem match |
| --- | ---: | ---: | ---: |
| RRF puro | 1,00 | 1,00 | 1,00 |
| Fator uniforme | 1,10 | 1,10 | 1,00 |
| Título completo × 1,20 | 1,20 | 1,10 | 1,00 |
| Título completo × 1,25 | 1,25 | 1,10 | 1,00 |

O avaliador aceita `--title-multiplier 1.10 --full-title-multiplier 1.20` ou `1.25` no comando anterior. Para repetir as perguntas artificiais sobre um índice local, passe os mesmos fatores para `retrieve()` com `method="hybrid"` e `bm25_weight=.75`. O primeiro corte é `result["chunks"][:10]` e o segundo é `result["chunks"][:20]`. Conte os trechos com `document_id` igual ao alvo. [Parâmetros do avaliador](../../tools/run_retrieval.py#L36)

### Perguntas públicas

Somente as perguntas 11, 13 e 20 acionaram a regra de título completo. Em todas as configurações com multiplicador, o artigo-alvo ficou em primeiro lugar no ranking documental para essas três perguntas. O nDCG@1 geral ficou em 0,9091, o nDCG@10 em 0,9151 e o recall de documentos de grau 2 no contexto em 97,73%. O conjunto de trechos de grau 2 no contexto foi idêntico para os três fatores.

| Pergunta e artigo | RRF puro | Fator uniforme 1,10 | Título × 1,20 | Título × 1,25 |
| --- | ---: | ---: | ---: | ---: |
| 11 · `AI-001` OneSearch | 8/14 | 9/17 | 10/18 | 10/18 |
| 13 · `AI-007` Lush spaces | 10/20 | 10/20 | 10/20 | 10/20 |
| 20 · `AI-014` ZeroDiff | 4/9 | 5/10 | 7/11 | 7/12 |

Cada célula mostra a contagem de trechos do artigo no top 10 e no top 20. Na pergunta 20, a expressão entre parênteses contém todas as palavras do subtítulo. Por isso ela aciona título completo, como registrado na tabela acima.

### Perguntas artificiais

Nas primeiras oito linhas, a consulta começa com `In the article “<título>”,` seguido da pergunta da linha. As duas últimas usam a pergunta diretamente.

| Artigo-alvo | Título citado | Pergunta | RRF puro | Fator uniforme 1,10 | Título × 1,20 | Título × 1,25 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `AI-005` | Explaining Machine Learning Classifiers through Diverse Counterfactual Explanations | How does the objective encourage the counterfactual examples to differ from one another? | 5/10 | 8/13 | 9/14 | 9/15 |
| `AI-014` | ZERODIFF: SOLIDIFIED VISUAL-SEMANTIC CORRELATION IN ZERO-SHOT LEARNING | How is the correlation between visual and semantic representations preserved in the generator? | 4/7 | 7/10 | 7/12 | 8/12 |
| `AI-015` | ZeroDiff++: Generative Test-Time Adaptation for Zero-shot Learning | What is adapted using the test examples, and what stays fixed? | 9/15 | 10/17 | 10/18 | 10/18 |
| `AI-019` | FLTrust: Byzantine-robust Federated Learning via Trust Bootstrapping | How is the server update used to score and normalize client updates? | 10/17 | 10/19 | 10/20 | 10/20 |
| `DONES-018` | BEAM DIAGNOSTICS FOR THE MULTI-MW HADRON LINAC IFMIF/DONES ∗ | Which diagnostics are intended to measure beam losses during operation? | 2/5 | 3/7 | 5/7 | 5/8 |
| `DONES-023` | Concrete structure and shielding in the IFMIF-DONES main building | How does the design reduce radiation streaming through penetrations in the concrete? | 2/4 | 3/4 | 4/5 | 4/5 |
| `DONES-027` | Estimation of activated lithium and corrosion product contribution to the dose rate in IFMIF-DONES lithium loop cell | Which sources contribute to the dose rate in the lithium loop cell after shutdown? | 7/11 | 8/12 | 8/13 | 9/14 |
| `DONES-031` | Status of DONES neutronics, source terms analyses and radiation protections | How are source terms used to evaluate occupational exposure during maintenance? | 8/12 | 9/15 | 10/17 | 10/17 |
| **Total com título completo** | | | **47/81** | **58/97** | **63/106** | **65/109** |
| `AI-015` | Nome curto | In ZeroDiff++, how is the model adapted at test time? | 9/16 | 10/18 | 10/18 | 10/18 |
| `DONES-023` | Sem menção | How does the main building design reduce radiation streaming through penetrations in the concrete? | 2/3 | 2/3 | 2/3 | 2/3 |

Todas as oito perguntas com título completo já tinham pelo menos um trecho do artigo-alvo no top 10 com RRF puro. Com 1,10, o primeiro trecho do artigo já ocupava a posição 1 nas oito. Os fatores maiores aumentaram a **concentração de trechos do artigo**. Por exemplo, com 1,20, a pergunta sobre diagnósticos do feixe teve cinco trechos de `DONES-018` no top 10, ante três com 1,10. Os controles confirmaram o fator 1,10 para o nome curto e 1,00 quando a pergunta omite o título.

**Decisão para a submissão.** Mantivemos o fator padrão de 1,10. O fator 1,20 é a primeira variante a testar se o objetivo for aumentar a presença do artigo explicitamente citado. Ele acrescentou nove trechos do artigo-alvo no top 20 somado das oito perguntas artificiais. Subir para 1,25 acrescentou outros três. A identidade do artigo é o único rótulo das perguntas artificiais, então essa contagem mede a concentração da fonte. As métricas públicas e os trechos de grau 2 no contexto ficaram iguais entre os três fatores. [Configuração](../../src/main.py#L84)
