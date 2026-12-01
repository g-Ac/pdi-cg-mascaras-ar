# Máscaras e espelho em realidade aumentada — PDI + Computação Gráfica

Aplicação web que detecta o rosto pela webcam, ancora nele uma **malha 3D** em
tempo real e a texturiza com o rosto de outra pessoa, com a iluminação da cena
estimada a partir do brilho da própria imagem. Roda 100% no navegador, sem
back-end.

Atividade de Laboratório — Processamento Digital de Imagens (PDI) e Computação
Gráfica (CG). **Tema 3 da lista do enunciado.**

| O que o tema 3 pede | Onde está no projeto |
|---|---|
| PDI — equalização de histograma | CLAHE no canal L (`transferColor`) |
| PDI — filtro bilateral | `cv.bilateralFilter` na pele (`transferColor`) |
| PDI — segmentação de pele em HSV/YCrCb | `buildSkinMask`, faixa de crominância em YCrCb |
| IA — pontos faciais (`face-landmarks-detection`) | MediaPipe FaceMesh, 468 pontos por quadro |
| CG — malha 3D ancorada ao rosto | `FaceSwapMesh`: vértices reescritos a cada quadro |
| CG — iluminação estimada do brilho da imagem | `estimateLighting` dirige a luz direcional da cena |

## Integrantes

- **Gabriel Caetano** — commits assinados como `Gabriel Araújo Caetano` ([@g-Ac](https://github.com/g-Ac))
- **Gabriel Barbosa**

## Links

- **Aplicação publicada:** <https://g-ac.github.io/pdi-cg-mascaras-ar/>
- **Autoteste no ar:** <https://g-ac.github.io/pdi-cg-mascaras-ar/?selftest>
- **Demonstração sem webcam:** <https://g-ac.github.io/pdi-cg-mascaras-ar/?demo>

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
   3D acompanha o seu rosto na imagem. Ligue **Mostrar malha** no painel
   para conferir o encaixe.
2. Clique em **Capturar rosto-alvo da webcam** (ou **Carregar foto**) para
   definir o rosto que será vestido.
3. A malha continua sendo a sua — os movimentos, a expressão, o ângulo da
   cabeça. A aparência passa a ser a do alvo.
4. Ative **Vista 3D (orbitar)** no painel e arraste para ver a malha de
   perfil. Desative a opção para voltar ao enquadramento da webcam.
5. Ajuste **Suavização do maxilar (%)** com a troca ativa. O painel
   **Máscara aplicada** mostra a transição para o vídeo.

A webcam e a foto-alvo mantêm o quadro inteiro, com faixas pretas quando
necessário. O painel do alvo sobrepõe os pontos que o FaceMesh detectou
na foto, em uma análise separada da webcam.

Os quatro painéis da esquerda mostram o pipeline por dentro: o rosto-alvo, a
textura produzida pelo OpenCV, a máscara e — o mais útil para diagnóstico —
os 468 landmarks da IA desenhados sobre o quadro exato em que a inferência
rodou.

## Autoteste

Abra `http://localhost:5173/?selftest` para rodar o pipeline com landmarks
sintéticos e uma textura de orientação, **sem precisar de webcam**. O relatório
verifica as operações de PDI, a topologia da malha e o alinhamento de vértices
com profundidades diferentes sobre o vídeo.

Serve para conferir que nada regrediu antes da apresentação e para validar o
projeto num computador sem câmera. Na textura de teste, `TOPO`/`BASE` e
`ESQ`/`DIR` devem aparecer nas posições correspondentes da malha — se algum
estiver trocado, o mapeamento UV regrediu.

## Pipeline

```
webcam ──> canvas 640x480 ──> TensorFlow.js (FaceMesh)
                │                      │
                │                      └─> 468 pontos 3D
                │                              │
                │                              ├─> vértices da malha (Three.js)
                │                              └─> contorno facial
                │                                      │
                └─ 320x240 ──> OpenCV.js <────────────┘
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
semanticamente fixos (o ponto 1 fica no nariz). Usamos a topologia canônica
do FaceMeshFaceGeometry e os landmarks do rosto-alvo como coordenadas UV. Assim o vértice *i* da malha do usuário busca sua cor no ponto *i* do
rosto-alvo — o canto do olho recebe o canto do olho.

## Técnicas de PDI aplicadas (OpenCV.js)

O enunciado pede no mínimo três categorias diferentes. São seis, todas com
parâmetros ajustáveis no painel:

| # | Categoria | Operação | Onde |
|---|---|---|---|
| 1 | Conversão de espaço de cor | RGB → CIE Lab (transferência de cor de Reinhard) | `transferColor` |
| 2 | Segmentação / limiarização | pele por faixa de crominância em YCrCb (`cv.inRange`) | `buildSkinMask` |
| 3 | Contornos / envoltória convexa | `cv.convexHull` + `cv.fillPoly` | `buildFaceMask` |
| 4 | Morfologia | `cv.erode`, abertura e fechamento com elemento elíptico | `buildFaceMask`, `buildSkinMask` |
| 5 | Suavização | `cv.GaussianBlur` (borda) e `cv.bilateralFilter` (pele) | `buildFaceMask`, `transferColor` |
| 6 | Equalização de histograma | CLAHE no canal L | `transferColor` |

**Por que YCrCb para a pele:** a luminância fica num canal só (Y), separada da
crominância (Cr, Cb). A mesma faixa de Cr e Cb vale para pele clara e escura e
aguenta mudança de iluminação — em RGB seria preciso uma faixa diferente para
cada tom e cada luz. A segmentação recorta da envoltória convexa o que não é
pele: cabelo caído no rosto, armação de óculos, fundo visível nas bordas. Se a
detecção falhar (luz muito dura), a máscara geométrica continua valendo
sozinha, para o rosto nunca sumir da tela.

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
│   └── delaunay.js    # triangulação de Delaunay usada no autoteste
├── scene/
│   ├── scene.js       # cena, câmera, luzes, renderer
│   └── faceMesh.js    # a malha controlada pelos dados de PDI/IA
├── ui.js              # painel lil-gui e stats.js
└── style.css
```

## Decisões técnicas

**Malha canônica.** Os 880 triângulos do
[FaceMeshFaceGeometry](https://github.com/spite/FaceMeshFaceGeometry) usam
sempre os mesmos índices dos 468 landmarks. A troca muda a textura e suas
coordenadas UV, com a geometria acompanhando os pontos da webcam. O autoteste
continua usando a implementação de Bowyer-Watson para o rosto sintético.

**Composição no maxilar.** Na troca, o OpenCV recua e suaviza o contorno
do rosto da webcam com um raio proporcional ao tamanho do rosto. A
malha amostra essa máscara alfa pelas UVs da webcam, enquanto o retrato
continua usando as UVs do alvo e a correção de cor em Lab. A máscara
acompanha cada nova detecção, mesmo entre atualizações de cor. Por padrão,
as pálpebras, os olhos e os lábios completos usam a webcam, inclusive
nos cantos. A transição para o retrato começa na pele ao redor dessas
regiões. A webcam renderiza os triângulos voltados para a câmera, para
evitar sobreposição na lateral quando o rosto gira. **Atenuar troca em
perfil** permite suavizar viradas muito diferentes da foto e começa
desligado. A luz estimada ilumina a vista 3D e a webcam mantém a cor
calculada pelo OpenCV.

**Modelos servidos localmente.** Por padrão o pacote baixa os pesos de
`tfhub.dev` em tempo de execução — o que levava **14,7 s** no primeiro
carregamento e deixaria a aplicação inoperante num laboratório sem internet ou
atrás de um proxy. Os pesos (1,85 MB) estão em `public/models/` e carregam em
**103 ms**. O código cai de volta para o tfhub se os arquivos locais faltarem,
e a barra de status mostra qual origem foi usada.

**Registro da malha sobre a imagem.** O modo webcam usa projeção
ortográfica e aplica a mesma escala por pixel à malha e ao fundo. Assim,
a profundidade altera a forma e a iluminação sem deslocar o vértice na
imagem. A suavização temporal atua na profundidade para manter x/y no
quadro atual. A vista 3D usa uma câmera perspectiva com órbita.

**Malha e vídeo no mesmo instante.** A renderização roda a 60 FPS e a
inferência é assíncrona. Publicar o quadro ao vivo no plano de fundo deixava o
vídeo 3 ou 4 quadros à frente dos landmarks, e a malha aparecia deslocada na
direção em que a cabeça se movia. O quadro passa a ser congelado numa cópia
antes da inferência. O PDI lê essa cópia e o fundo recebe os pixels em
um canvas separado após a atualização da malha, para que a próxima
inferência não sobrescreva o quadro exibido. Uma perda após o rastreamento
dispara uma nova busca no mesmo quadro. Em falhas breves, o último quadro
e sua malha continuam juntos enquanto a busca estiver dentro da janela de 120 ms.

**A geometria vem do alvo, não do usuário.** Mapear apenas a textura do alvo
sobre a malha do usuário produz "o usuário de máscara": o que torna um rosto
reconhecível é a **proporção** — largura do maxilar, distância entre os olhos,
altura da testa — e não a pele. `vision/faceFrame.js` monta um referencial
ortonormal do rosto a partir dos centroides dos olhos e da boca, leva as duas
nuvens de pontos a um espaço canônico (onde a pose desaparece e sobra a forma
pura), combina a identidade do alvo com a expressão do usuário e devolve o
resultado à pose atual:

    forma = usuário_agora + quanto × (alvo − usuário_neutro)

O controle **Assumir o rosto do alvo** é esse `quanto`: em 0 é o próprio
rosto do usuário, em 1 são as proporções do alvo com a expressão do usuário —
porque `usuário_agora − usuário_neutro` sobrevive à subtração.

Efeito colateral valioso: geometria e coordenadas de textura passam a vir da
**mesma** nuvem de pontos, a menos de uma transformação rígida — e rotação,
translação e escala uniforme preservam a orientação dos triângulos. O rasgo de
textura deixa de ser possível por construção.

**O que a foto do alvo não mostra fica de fora.** Uma foto só tem pixels do
que estava virado para a câmera. Os triângulos ocultos nela, se desenhados,
recebem a imagem espelhada do lado visível — eram eles as faixas rasgadas.
`visibleTriangles()` os remove uma vez, ao definir o alvo:

| ângulo da foto do alvo | triângulos sem textura |
|---|---|
| frontal | 10 de 880 |
| 15° | 26 |
| 30° | 79 |
| 45° | 137 |

Por isso a foto do alvo precisa ser frontal: a 45° um sexto do rosto fica sem
informação nenhuma.

**Demonstração sem webcam (`?demo`).** Executa o caminho completo da troca
usando o modelo canônico de rosto que acompanha a tabela de topologia: o alvo
é o rosto de frente com outras proporções, o "usuário" é o mesmo rosto girando
de −35° a +35°, e a textura é o xadrez de orientação. Xadrez legível e sem
faixas em todos os ângulos significa que nenhum triângulo está sendo desenhado
com a textura invertida. Serve para validar a troca sem depender de alguém
sentar na frente da câmera.

**Desempenho.** O FaceMesh analisa a webcam em 640×480 e os pontos são
convertidos para o espaço do PDI, que usa o mesmo quadro em 320×240. A
captura aguarda a inferência anterior e a renderização 3D usa a resolução
cheia da tela. Os intervalos de inferência e de transferência de cor
são ajustáveis no painel *Desempenho*. FPS exibido via stats.js.

**Gestão de memória.** Todo `cv.Mat` é liberado com `delete()` em bloco
`finally`. A contagem de tensores vivos do TensorFlow.js aparece na barra de
status para evidenciar que não há vazamento.

## Capturas de tela

> **A PREENCHER** — incluir: (1) modo espelho com wireframe ligado,
> (2) troca de rostos ativa, (3) painel de parâmetros aberto.

## Gestão de memória

Todo `cv.Mat` é liberado com `delete()` em bloco `finally`, e o autoteste roda
300 iterações do pipeline para provar que o alocador do WebAssembly não cresce.

Sobre o `tf.tidy()` que o enunciado cita: **não criamos nenhum tensor**. O
canvas vai direto para o detector, que aloca e libera os seus próprios — não há
nada para envolver, e `tf.tidy()` de todo modo não serve para função
assíncrona, porque retorna antes de o `await` terminar. O que garante a
ausência de vazamento é `dispose()` ao descarregar o modelo e a contagem de
tensores vivos de `tf.memory()`, exibida na barra de status e constante com a
aplicação rodando.

## Entregáveis

- [x] Repositório: <https://github.com/g-Ac/pdi-cg-mascaras-ar>
- [x] Aplicação publicada: <https://g-ac.github.io/pdi-cg-mascaras-ar/>
- [ ] Histórico de commits de **todos os integrantes** — falta o segundo integrante commitar
- [ ] Vídeo de demonstração (3–5 min)
- [ ] Capturas de tela no README
- [ ] Nomes e matrículas dos integrantes

A publicação é automática: todo push no `master` dispara o workflow em
`.github/workflows/deploy.yml`, que roda `npm run build` e sobe o `dist/`.
Assim o que está no ar é sempre a build do código que está no repositório.

## Créditos e fontes

- MediaPipe FaceMesh via [`@tensorflow-models/face-landmarks-detection`](https://github.com/tensorflow/tfjs-models/tree/master/face-landmarks-detection)
- Transferência de cor: método de Reinhard et al., *Color Transfer between Images* (2001)
- Malha e projeção: [FaceMeshFaceGeometry e exemplo Face Transfer](https://github.com/spite/FaceMeshFaceGeometry), licença MIT
- Suavização do contorno: abordagem do [MediaBox](https://github.com/akram0zaki/mediabox/blob/main/src/faces/masks.ts), adaptada para OpenCV e Three.js
- Triangulação do autoteste: algoritmo de Bowyer-Watson, implementado pela equipe
- Three.js, OpenCV.js, lil-gui, stats.js

Partes deste código foram escritas com auxílio de ferramenta de IA generativa
(Claude), revisadas e compreendidas pela equipe, conforme permitido pelas
regras da atividade.
