# Troca de Rostos 3D — PDI + Computação Gráfica

Aplicação web que captura o rosto pela webcam, reconstrói sua **malha 3D** em
tempo real e a texturiza com o rosto de outra pessoa, corrigido para a
iluminação real do ambiente. Roda 100% no navegador, sem back-end.

Atividade de Laboratório — Processamento Digital de Imagens (PDI) e Computação
Gráfica (CG). Tema proposto pela equipe, variação do tema 3 (*Máscaras e
espelho em realidade aumentada*).

## Integrantes

> **A PREENCHER** — nome completo e matrícula de cada integrante.

- …
- …

## Como executar

```bash
npm install
npm run dev
```

Abra o endereço indicado no terminal (`http://localhost:5173`). A webcam só
funciona em `localhost` ou HTTPS.

```bash
npm run build     # gera dist/
npm run preview   # serve a build de produção
```

## Como usar

1. Autorize o acesso à webcam. A aplicação inicia em **modo espelho**: a malha
   3D é construída sobre o seu rosto e cai **exatamente sobre ele** na imagem.
   Ligue **Mostrar malha** no painel, ou arraste com o mouse, para confirmar
   que ela está ali.
2. Clique em **Capturar rosto-alvo da webcam** (ou **Carregar foto**) para
   definir o rosto que será vestido.
3. A malha continua sendo a sua — os movimentos, a expressão, o ângulo da
   cabeça. A aparência passa a ser a do alvo.
4. Arraste com o mouse para orbitar a câmera e ver a malha de perfil,
   descolada do vídeo.
5. Ajuste os parâmetros de PDI no painel à direita e observe o efeito em tempo real.

Os quatro painéis da esquerda mostram o pipeline por dentro: o rosto-alvo, a
textura produzida pelo OpenCV, a máscara e — o mais útil para diagnóstico —
os 468 landmarks da IA desenhados sobre o quadro exato em que a inferência
rodou.

## Autoteste

Abra `http://localhost:5173/?selftest` para rodar o pipeline com landmarks
sintéticos e uma textura de orientação, **sem precisar de webcam**. São nove
verificações — triangulação, operações de PDI, estimativa de iluminação,
mapeamento de textura e registro da malha sobre o fundo — com relatório na
tela.

Serve para conferir que nada regrediu antes da apresentação e para validar o
projeto num computador sem câmera. Na textura de teste, `TOPO`/`BASE` e
`ESQ`/`DIR` devem aparecer nas posições correspondentes da malha — se algum
estiver trocado, o mapeamento UV regrediu.

## Pipeline

```
webcam ──> canvas 320x240 ──> TensorFlow.js (FaceMesh)
                │                      │
                │                      └─> 468 pontos 3D
                │                              │
                │                              ├─> vértices da malha (Three.js)
                │                              └─> contorno facial
                │                                      │
                └─────> OpenCV.js <────────────────────┘
                            │
                            ├─> máscara (convexHull + morfologia + blur)
                            ├─> textura corrigida (Lab + CLAHE + bilateral)
                            └─> iluminação estimada
                                    │
                                    └─> luz direcional da cena 3D
```

A integração não é decorativa: **a geometria vem da IA, a textura vem do PDI e
a iluminação vem do PDI**. Nenhum vértice é escrito à mão e a cena não existe
sem as duas etapas anteriores.

O elo que torna a troca possível: os 468 índices do FaceMesh são
semanticamente fixos (o ponto 1 é sempre a ponta do nariz). Calculamos a
triangulação **uma vez** e usamos os landmarks do rosto-alvo como coordenadas
UV. Assim o vértice *i* da malha do usuário busca sua cor no ponto *i* do
rosto-alvo — o canto do olho recebe o canto do olho.

## Técnicas de PDI aplicadas (OpenCV.js)

Cinco categorias diferentes, todas com parâmetros ajustáveis no painel:

| # | Categoria | Operação | Onde |
|---|---|---|---|
| 1 | Conversão de espaço de cor | RGB → CIE Lab (transferência de cor de Reinhard) | `transferColor` |
| 2 | Contornos / envoltória convexa | `cv.convexHull` + `cv.fillPoly` | `buildFaceMask` |
| 3 | Morfologia | `cv.erode` com elemento elíptico | `buildFaceMask` |
| 4 | Suavização | `cv.GaussianBlur` (borda) e `cv.bilateralFilter` (pele) | `buildFaceMask`, `transferColor` |
| 5 | Equalização de histograma | CLAHE no canal L | `transferColor` |

**Por que Lab e não RGB:** Lab separa luminância (L) de crominância (a, b),
então corrigir o brilho do rosto-alvo não desloca a matiz da pele.

## Estrutura

```
src/
├── main.js            # inicialização e laço principal
├── capture.js         # webcam, snapshot e carregamento de arquivo
├── vision/
│   ├── opencv.js      # carregamento do OpenCV e operações de PDI
│   ├── model.js       # carregamento e inferência do TensorFlow.js
│   └── delaunay.js    # triangulação de Delaunay (Bowyer-Watson)
├── scene/
│   ├── scene.js       # cena, câmera, luzes, renderer
│   └── faceMesh.js    # a malha controlada pelos dados de PDI/IA
├── ui.js              # painel lil-gui e stats.js
└── style.css
```

## Decisões técnicas

**Triangulação implementada do zero (`vision/delaunay.js`).** O build do
OpenCV.js usado não inclui `cv.Subdiv2D` e o pacote
`@tensorflow-models/face-landmarks-detection` não exporta a tabela
`TRIANGULATION` do MediaPipe (ela só existe nos demos do repositório).
Implementamos Bowyer-Watson. Roda fora do laço de renderização: uma vez na
primeira detecção e outra a cada rosto-alvo definido.

**`seamlessClone` não está disponível** no build do OpenCV.js. A emenda é
feita por máscara com erosão + feather gaussiano aplicada ao canal alfa, o que
no caso da malha 3D produz resultado equivalente.

**Modelos servidos localmente.** Por padrão o pacote baixa os pesos de
`tfhub.dev` em tempo de execução — o que levava **14,7 s** no primeiro
carregamento e deixaria a aplicação inoperante num laboratório sem internet ou
atrás de um proxy. Os pesos (1,85 MB) estão em `public/models/` e carregam em
**103 ms**. O código cai de volta para o tfhub se os arquivos locais faltarem,
e a barra de status mostra qual origem foi usada.

**Registro da malha sobre a imagem.** A malha vive no plano `z = 0` e o fundo
com o frame da webcam em `z = -2.5`. Como a projeção é perspectiva, aplicar a
mesma escala nos dois faz a malha aparecer com cerca de **49%** do tamanho do
rosto filmado — duas caras na tela. `Stage.worldScaleForOverlay()` corrige
pela razão entre as distâncias à câmera, e o autoteste projeta pontos
equivalentes nos dois planos para garantir que continuam coincidindo.

Com **Escala de profundidade** em 0 a sobreposição vira um filtro 2D perfeito;
em 1 a geometria 3D aparece. Deslizar entre os dois mostra exatamente o que a
malha tridimensional acrescenta.

**A triangulação é calculada sobre o rosto que define a textura.** Uma
triangulação de Delaunay só é garantidamente válida no conjunto de pontos em
que foi calculada. Aplicada a um rosto em outra pose, parte dos triângulos se
inverte — e como esses mesmos pontos são as coordenadas UV, o mapeamento
daquele triângulo dobra sobre si mesmo e a textura aparece esticada em faixas.
Medido com landmarks dispostos em contornos duplos (lábios, pálpebras), como
os do FaceMesh:

| topologia de uma pose, UVs de outra | triângulos invertidos |
|---|---|
| mesma pose | 0,0% |
| cabeça virada 10° | 2,2% |
| cabeça virada 30° | 8,2% |
| outro rosto, mesma pose | 0,0% |

É a diferença de **pose** que quebra, não a diferença entre rostos. Por isso a
topologia é recalculada quando um rosto-alvo é definido, sobre os pontos dele.
No modo espelho a questão não existe: UV e geometria são a mesma nuvem. A
barra de status mostra a fração de UV inválida no modo troca — deve ficar em
0,0%.

**Malha e vídeo no mesmo instante.** A renderização roda a 60 FPS e a
inferência é assíncrona. Publicar o quadro ao vivo no plano de fundo deixava o
vídeo 3 ou 4 quadros à frente dos landmarks, e a malha aparecia deslocada na
direção em que a cabeça se movia. O quadro passa a ser congelado numa cópia
antes da inferência: o PDI trabalha sobre ela e o fundo só a exibe quando os
landmarks dela ficam prontos.

**Desempenho.** PDI e inferência rodam a 320×240; a renderização 3D usa a
resolução cheia da tela. A inferência acontece a cada N frames e a
transferência de cor (operação mais cara) a cada M frames — ambos ajustáveis
no painel *Desempenho*. FPS exibido via stats.js.

**Gestão de memória.** Todo `cv.Mat` é liberado com `delete()` em bloco
`finally`. A contagem de tensores vivos do TensorFlow.js aparece na barra de
status para evidenciar que não há vazamento.

## Capturas de tela

> **A PREENCHER** — incluir: (1) modo espelho com wireframe ligado,
> (2) troca de rostos ativa, (3) painel de parâmetros aberto.

## Entregáveis

- [x] Repositório com o código-fonte
- [ ] Aplicação publicada — **a fazer**
- [ ] Vídeo de demonstração (3–5 min) — **a fazer**
- [ ] Capturas de tela no README — **a fazer**

## Créditos e fontes

- MediaPipe FaceMesh via [`@tensorflow-models/face-landmarks-detection`](https://github.com/tensorflow/tfjs-models/tree/master/face-landmarks-detection)
- Transferência de cor: método de Reinhard et al., *Color Transfer between Images* (2001)
- Triangulação: algoritmo de Bowyer-Watson, implementado pela equipe
- Three.js, OpenCV.js, lil-gui, stats.js

Partes deste código foram escritas com auxílio de ferramenta de IA generativa
(Claude), revisadas e compreendidas pela equipe, conforme permitido pelas
regras da atividade.
