# IEEE-RAG-Challenge

Sistema de perguntas e respostas científicas para o IEEE CIS GPAIS Technical
Challenge. A solução usa geração aumentada por recuperação (RAG) para responder a
perguntas sobre a instalação de irradiação IFMIF-DONES e sobre publicações
científicas em inteligência artificial.

A versão atual alcançou **68,1% de acurácia** com **27 minutos de execução** no
ambiente de avaliação da competição.

## Como funciona

1. **Preparação do corpus.** O Docling converte os PDFs em Markdown. O `pdfplumber`
   auxilia na extração de tabelas e fórmulas quando necessário. O texto é agrupado
   por parágrafos em trechos com tamanho-alvo de 800 caracteres e sobreposição de
   150, preservando o identificador do PDF de origem.
2. **Recuperação híbrida.** A busca percorre todo o corpus e combina similaridade
   semântica com `all-MiniLM-L6-v2` e busca lexical com BM25 e lematização via
   spaCy. A fusão de rankings (*Reciprocal Rank Fusion*, RRF) usa constante 60 e
   pesos de 1,0 para a busca semântica e 0,75 para o BM25. Os índices são
   reaproveitados entre perguntas.
3. **Geração da resposta.** O OLMo 3.1 32B Instruct responde em inglês. O contexto
   tem um orçamento de 10 mil tokens de texto recuperado. O prompt posiciona os
   trechos mais relevantes perto da pergunta repetida ao final.

## Limitações da competição

- A avaliação ocorre offline, em uma única NVIDIA H100, com o OLMo 3.1 32B
  Instruct fornecido pela organização e as dependências do ambiente oficial.
- O limite de **60 minutos** cobre o pré-processamento, a construção dos índices,
  o carregamento dos modelos e a geração de todas as respostas.
- O arquivo de submissão tem limite de **1 GB**, incluindo o código e os
  arquivos auxiliares. Cada equipe pode enviar uma submissão por dia.
- O corpus oculto é acessível somente pela interface oficial de avaliação.

## Submissão

Na raiz do repositório, execute `bash src/build.sh` em um ambiente com as
versões de dependências do kit oficial. O script baixa os modelos auxiliares e
gera `02_rag_submission.zip`. Use `bash src/build.sh --offline` para empacotar
os modelos já disponíveis em `src/`.
