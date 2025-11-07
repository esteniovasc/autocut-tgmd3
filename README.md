# AutoCut TGMD-3

Este projeto é uma ferramenta de linha de comando em Python para detectar e cortar automaticamente "tentativas" de habilidades motoras de vídeos coletados para o análise do Teste de Desenvolvimento Motor Grosso – 3ª edição (TGMD-3), com base em diferentes lógicas de análise de movimento.

O fluxo principal é:

1.  **Detectar:** `main.py` recebe um vídeo e um nome de habilidade.
2.  **Rotear:** `dispatcher.py` seleciona a função de detecção correta (ex: análise de posição A-\>B ou análise de energia).
3.  **Analisar:** O módulo da habilidade (ex: `locomotor_geral.py`) processa o vídeo com MediaPipe e encontra os frames de início/fim de cada tentativa.
4.  **Cortar:** `video_cutter.py` recebe a lista de segmentos e salva cada um como um novo arquivo .mp4.

## Instalação

```bash
pip install -r requirements.txt
```

## Como Usar

A ferramenta é executada através do `main.py`. Os vídeos resultantes são salvos automaticamente em um diretório dentro de `resultados/`, nomeado com base no vídeo de entrada.

### Comando Básico

```bash
python src/main.py [CAMINHO_DO_VIDEO] [HABILIDADE] [PARAMETROS_OPCIONAIS]
```

### Argumentos Principais

  * `video_path`: (Obrigatório) O caminho para o vídeo que será processado.
      * Ex: `videos/meu_video.mp4`
  * `habilidade`: (Obrigatório) O nome da habilidade que o script deve detectar.
      * Ex: `"correr"`, `"galopar"`, `"corrida_velocidade"`

## Modos de Detecção e Parâmetros

Esta seção foca nos três principais modos de operação solicitados.

-----

### 1\. Divisão Uniforme (Modo Simples)

Este modo ignora *toda* a detecção de habilidade e simplesmente divide o vídeo em `N` partes iguais. É útil para criar clipes de forma rápida sem análise de IA.

  * **Habilidade:** Qualquer string (ela será ignorada se `--split-uniforme` for usado, mas ainda é obrigatória).
  * **Comando:** `python src/main.py "video.mp4" "qualquer" --split-uniforme --n-trials 3`

#### Parâmetros Obrigatórios:

  * `--split-uniforme`: Ativa este modo.
  * `--n-trials [NÚMERO]`: Especifica em quantas partes o vídeo deve ser dividido.

-----

### 2\. Habilidade: `locomotor_geral` (Detecção A-\>B)

Esta é a lógica de detecção principal para a maioria das habilidades locomotoras. Ela analisa a posição X média da pessoa, encontra os pontos extremos (picos e vales) do movimento e agrupa os segmentos com base no parâmetro `--mode`.

  * **Habilidades que usam esta lógica:**
      * `"correr"`
      * `"galopar"`
      * `"saltar_com_um_pe"`
      * `"skip"`
      * `"salto_horizontal"`
      * `"deslizar"`
  * **Comando:** `python src/main.py "video_corrida.mp4" "correr" --mode cada_trecho`

#### Parâmetros Específicos (`--mode`):

  * `--mode simples` (Padrão): Captura uma "ida e volta" completa (A→B + B→A) como 1 tentativa.
  * `--mode so_ida_direcional`: Captura *apenas* os trechos de "ida" (A→B). A direção da "ida" é definida pelo primeiro movimento no vídeo. As "voltas" (B→A) são descartadas.
  * `--mode cada_trecho`: Trata cada segmento de movimento (cada "perna") como uma tentativa separada. (A→B) se torna a Tentativa 1, (B→A) se torna a Tentativa 2, etc.

-----

### 3\. Habilidade: `corrida_velocidade` (Detecção por Energia)

Esta é uma lógica de detecção alternativa e mais complexa. Em vez de olhar a posição X, ela analisa a *velocidade* (energia) do movimento. Ela funciona encontrando os *vales* de energia, ou seja, os momentos em que a pessoa **para ou desacelera significativamente**.

É ideal para vídeos onde a pessoa corre, para, e corre novamente, mas não necessariamente muda de direção (ex: corrida em esteira ou em um campo aberto).

  * **Habilidade que usa esta lógica:**
      * `"corrida_velocidade"`
  * **Comando:** `python src/main.py "video_sprint.mp4" "corrida_velocidade" --plot`

#### Parâmetros Específicos:

  * Esta lógica **não** utiliza o parâmetro `--mode`. A detecção é fixa em agrupar segmentos com base nas paradas (vales de energia).
  * O parâmetro `--plot` é muito recomendado aqui para visualizar o gráfico de energia e as paradas detectadas.

## Outros Parâmetros Úteis

Estes parâmetros funcionam com as habilidades de detecção (`locomotor_geral` e `corrida_velocidade`):

  * `--plot`: Exibe um gráfico Matplotlib mostrando o sinal analisado (posição X ou energia) e os picos/vales detectados. Extremamente útil para depurar por que uma tentativa falhou.
  * `--visual-debug`: Abre uma janela de vídeo (OpenCV) que mostra a detecção do MediaPipe em tempo real (ou tão rápido quanto o processamento permitir). Permite ver se a pose está sendo detectada corretamente.
  * `--prefix [TEXTO]`: Define o prefixo dos arquivos de saída. Por padrão, o prefixo é o nome da `habilidade`.
      * Ex: `... --prefix "ensaio_aluno1"` resulta em arquivos como `ensaio_aluno1_001.mp4`.

## Exemplos de Comandos

**1. Dividir um vídeo em 3 partes iguais, ignorando a detecção:**

```bash
python src/main.py "videos/video_longo.mp4" "dividir" --split-uniforme --n-trials 3
```

**2. Detectar "correr" (A-\>B), salvando *apenas* os trechos de "ida":**

```bash
python src/main.py "videos/aluno_correndo.mp4" "correr" --mode so_ida_direcional
```

**3. Detectar "galopar", salvando cada trecho (ida E volta) separadamente:**

```bash
python src/main.py "videos/aluno_galopando.mp4" "galopar" --mode cada_trecho
```

**4. Detectar "corrida por velocidade" (sprints e paradas) e mostrar o gráfico de depuração:**

```bash
python src/main.py "videos/sprints.mp4" "corrida_velocidade" --plot
```