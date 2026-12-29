# Aethera Bio-Surface R7 — Auditoria da Anatomia Nua R6 (Gate G1)

**Baseline auditada:** `research/bio-surface-poc/arena/src/rooster_anatomy.hpp` (commit `705ad7a`, branch `origin/research/bio-surface-poc-arena`)  
**Referência biológica:** Black-Breasted Red Rooster adulto (`ref_rooster_adult.jpg`, altura total ~0,58 m do solo `Z = 0` ao topo da crista)  
**Convenção de coordenadas:** `Z-up`, `-Y` anterior (cabeça/bico), `+Y` posterior (cauda), `+X` direita, solo em `Z = 0`.

---

## 1. Diagnóstico Estrutural Geral da R6

A malha nua da R6 (`buildRoosterBareAnatomy()`) foi construída como uma coleção de tubos circulares/elípticos desconexos (`appendTubeLoft` com seções transversais simétricas `rx ≈ rz`) e elipsoides avulsos (`appendEllipsoid`). Embora funcional para uma prova de conceito inicial de plumagem, ela apresenta erros anatômicos severos que contaminam a silhueta final mesmo sob camadas densas de penas:

1. **Seções transversais circulares ("salsicha")** em vez de seções anatomicamente moldadas (quilha esternal em V/coração, dorso largo/achatado, crânio comprimido lateralmente, tarso ovalado com tendão flexor posterior).
2. **Conflito entre corpo nu e volume de plumagem** no pescoço e peito (a R6 engrossa o pescoço nu até `r = 0,050 m` para simular a capa cervical, perdendo a curva em S real do pescoço aviário).
3. **Articulações inexistentes ou coladas por interseção bruta** (ombro da asa, transição coxa → jarrete/hock → tarso, base dos dedos e encaixe do uropígio).

---

## 2. Auditoria Região por Região (R6 vs. Referência Real)

| Região Anatômica | Defeito Medido na R6 (`rooster_anatomy.hpp`) | Anatomia Real (`ref_rooster_adult.jpg`) | Correção Obrigatória na R7 |
| :--- | :--- | :--- | :--- |
| **Cabeça & Crânio** | `bodySpine` inicia com seção quase circular (`rx=0,025, rz=0,026`), formando uma bola/cápsula sem arco supraorbital, sem bochecha estreita e sem afinamento anterior para o bico. | Crânio afilado anteriormente em cunha/amêndoa (comprimido lateralmente), coroa levemente arqueada, região orbital marcada e transição côncava na nuca (occipital). | Seção transversal modulada por ângulo (estreita na fronte/bochecha, mais cheia na caixa craniana) + transição contínua para base do bico e nuca. |
| **Crista, Barbelas & Bico** | Crista com 6 ondas gaussianas baixas e simétricas; barbelas são tubos estreitos (`rx=0,0044, rz=0,0162`) com elipsoide colado no queixo; bico é tubo redondo sem cúlmen dorsal afiado. | Crista simples alta, ereta, lâmina carnosa com 5–6 pontas serrilhadas inclinadas levemente para trás (calcanhar/lâmina posterior); barbelas largas em folha/gota pendular achatadas lateralmente com fenda medial; bico com cúlmen curvo em arco gótico e ponta superior sobreposta à mandíbula inferior. | Crista esculpida com 6 pontas orgânicas assimétricas + calcanhar posterior; barbelas em gota pendular fina; bico com seção quilhada dorsal, curvatura real e mandíbula inferior encaixada. |
| **Pescoço em S** | Quase vertical e reto (`y` varia apenas de `-0,088` a `-0,095`), dilatando abruptamente de `0,027` para `0,078` ("boneco de neve"). | Pescoço nu esguio (`rx ~ 0,019–0,026 m`) em curva **S** pronunciada: sai do occipital para trás/baixo (curva cervical superior) e projeta-se para frente/baixo até o papo/entrada torácica. O volume largo externo vem da **capa de penas cervicais (hackles)**, não do pescoço nu. | Curva em S real no esqueleto nu (Catmull-Rom suave) + volume largo da capa cervical separado no `Target Plumage Silhouette Envelope`. |
| **Peito / Quilha (Esterno)** | Torso quase cilíndrico (`rx=0,085, rz=0,087`) e eixo horizontal (`z = 0,285 → 0,275`), sem projeção peitoral nem quilha ventral. | Peito alto, largo e projetado para frente/baixo; seção transversal em coração/quilha (músculos *pectoralis* cheios ladeando a carena esternal ventral). Eixo torácico inclinado ~22–26° para cima anteriormente. | Seção transversal carinada (ventre quilhado, dorso mais amplo), peito proeminente com curva convexa fluida até o esterno e inclinação postural real. |
| **Dorso & Abdômen** | Dorso reto sem depressão de sela; abdômen continua grosso sem estreitamento pélvico entre as coxas. | Dorso inclina-se suavemente dos ombros para trás formando leve concavidade de sela antes de subir para o uropígio; abdômen recolhe-se suavemente atrás do esterno, arredondado e mais estreito entre as coxas. | Perfil dorsal com queda suave pós-ombro e subida firme no uropígio; ventre recolhido atrás da quilha com contorno abdominal contínuo. |
| **Uropígio / Encaixe da Cauda** | Ponta terminal pequena (`r=0,018`, `z=0,330`), pouco angulada, insuficiente para ancorar retrizes e foices caudais. | Base caudal muscular firme (pigóstilo/uropígio) projetada para cima e para trás (~42–48°), formando uma cunha lateralmente comprimida de onde irradiam as penas da cauda. | Uropígio esculpido com inclinação ascendente firme, achatamento lateral progressivo e ancoragem limpa no dorso/pelve. |
| **Asas Dobradas** | Tubo elipsoidal solto no flanco (`wingSpine` de 5 nós) criando degrau visível e aspecto de cilindro colado. | Asa dobrada em Z (úmero → cotovelo → rádio/ulna → arco carpal → mão) abraçando a caixa torácica: arco carpal (ombro da asa) definido anteriormente, face medial achatada contra o flanco, afilamento em escudo/aerofólio até a ponta posterior. | Geometria de asa dobrada anatômica com seção em escudo (plana medialmente, convexa lateralmente), ombro fundido ao tronco sem degrau e curva dorsal/ventral contínua. |
| **Coxas (Tibiotarso) & Jarrete (Hock)** | Tubo vertical reto (`y=0,010 → 0,018`, `rx=0,038 → 0,014`) terminando abruptamente em `z=0,142` ("calça quadrada"), sem articulação real do jarrete. | Fêmur oculto no flanco; **tibiotarso (coxa/sobrecoxa)** musculoso em gota invertida, inclinado de frente-cima para trás-baixo, afinando continuamente até os côndilos ósseos do **jarrete (articulação intertarsal)** em `z ~ 0,138 m`. | Coxa muscular com ângulo anatômico (inclinada para trás-baixo), transição suave do flanco sem degrau e articulação intertarsal (jarrete) esculpida com calcanhar posterior (*hipotarso*). |
| **Tarsos (Tarsometatarso) & Esporas** | Cilindro quase circular ("bambu", `rx=0,0090, rz=0,0106`) com inclinação fraca; esporas iniciam por interseção simples. | Tarso **ovalado antero-posteriormente** (mais estreito em `X`, mais profundo em `Y`), face anterior arredondada (escutelas) e crista tendinosa posterior marcada do jarrete ao metatarso; inclinação suave para frente-baixo (pernas em passo natural); **esporas** no terço inferior **posteromedial** curvando-se para dentro, trás e cima sem cruzar. | Seção transversal ovalada com crista do tendão flexor posterior, alargamento proximal (jarrete) e distal (trócleas metatarsais), postura em passo equilibrado e esporas com base cônica contínua. |
| **Dedos, Almofadas Plantares & Garras** | 4 dedos em tubo simples com `t4.z = 0,0074`, sem achatamento plantar consistente e articulações falangeanas pouco marcadas. | 3 dedos anteriores divergentes (II medial ~32°, III central longo 0°, IV lateral ~36°) + 1 hálux (I) posteromedial elevado na base tocando o solo na ponta; nós falangeanos + almofadas plantares assentadas no plano do solo (`Z = 0`); garras córneas curvas tocando o solo sem cruzar. | Dedos articulados com 3–4 falanges marcadas, sola plantar achatada exatamente em `Z = 0`, hálux anatômico na face posteromedial e garras curvas sem interseção. |

---

## 3. Especificação do Target Plumage Silhouette Envelope (`build_plumage_envelope()`)

Para separar com clareza **anatomia nua** vs. **volume externo da plumagem** (e servir de alvo geométrico para o sistema de penas da R7), o envelope de plumagem modela:

1. **Capa cervical (hackles):** volume espesso cônico descendo da nuca/garganta sobre o pescoço fino em S até os ombros e parte superior do peito.
2. **Peito cheio (pectoral contour):** acréscimo de ~18–26 mm sobre a musculatura peitoral nua, formando a curva cheia e arredondada da frente do galo.
3. **Dorso & sela (saddle drape):** preenchimento suave sobre o dorso e flancos posteriores (onde as penas da sela caem sobre a junção da cauda).
4. **Barriga fofa & contorno das coxas (fluff / crural):** volume macio envolvendo a parte baixa do abdômen e descendo como "calção" arredondado até logo acima do jarrete (deixando o jarrete e o tarso 100% expostos).
5. **Contorno das asas dobradas & base da cauda:** cobertura externa das rémiges dobradas e leque volumétrico da base caudal (sem incluir penas individuais de foice, preservando a silhueta alvo limpa).
