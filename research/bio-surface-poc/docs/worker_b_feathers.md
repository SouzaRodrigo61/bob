# AETHERA — Procedural Feather System (Worker B · Gate G0/G1 Design)

> **Escopo & Isolamento:** Design técnico exclusivamente na Green Zone `research/bio-surface-poc/` (branch `research/bio-surface-worker-b`). Zero alterações em `src/`, `tools/`, `stdlib/` ou runtime de terceiros (Houdini, Unreal, Blender).
>
> **Artefatos acoplados:**
> - [feather_templates.json](file:///Users/rodrigosouza/orca/workspaces/bob/squirrelfish/research/bio-surface-poc/contracts/feather_templates.json) — Catálogo paramétrico dos 8 arquétipos + defaults dos 11 tratos do galo PoC.
> - [feather_types.h](file:///Users/rodrigosouza/orca/workspaces/bob/squirrelfish/research/bio-surface-poc/contracts/feather_types.h) — Structs C++23 / Slang alinhados a 16 bytes para Metal (M4 Pro) e D3D12.

---

## 1. Resumo Executivo

O pipeline atual de plumagem do Bob (`stdlib/fauna_plumage_aaa.pipe`) utiliza cartões planos (`plane()`) com alpha-cutout espalhados via `coat(..., layers=1, normal_transfer=0.92)` e foices `sheet(..., t=0.0004)` na cauda. Embora compacto, esse modelo gera dois defeitos visuais estruturais: **(1) aspecto de escamas reptilianas** por sobreposição plana e isotrópica sem diferenciação de camadas nem base plumulácea, e **(2) aspecto de "cards jogados"** nas transições pescoço-dorso, asa dobrada e cauda devido à ausência de um solucionador determinístico de ângulo de emergência (*lift*), ordenação em telhado (*shingling*) e folga anti-interseção.

Este documento estabelece o contrato técnico G0/G1 para o **Aethera Procedural Feather System**, separando explicitamente **técnicas documentadas na literatura/indústria** das **propostas originais do Aethera**.

---

## 2. Pesquisa Obrigatória: Técnicas Documentadas vs. Propostas Aethera

### 2.1 Fontes Analisadas (Documentadas)

| Referência | Técnicas Documentadas | Lição Direta para o Aethera |
| --- | --- | --- |
| **Pixar — *Crafting Feathers for the Bird Kingdom in Hoppers* (SIGGRAPH 2026)** *(Poh, Campbell, Browning, Jefferies)* | Pipeline de grooming customizado sobre o sistema de cabelo do Houdini; separação explícita entre superfície de pele/silhueta rigada e camada de penas; deformador *Presto* dirigindo lofting, escala e fluffing/fluttering por mapa de peso com movimento secundário acoplado ao batimento da asa; anexação *render-time* de penas de curva de alta resolução via *Weave*; shading em *Lama hair shader* suportando padrões de duas faces. | Separar a **malha de silhueta rigada** da **superfície de colocação de penas**, manter controle por pena de *loft/lift* e reservar **curvas de alta resolução** para o estágio de render/hero. |
| **Chen et al. — *Modeling and Rendering of Realistic Feathers* (SIGGRAPH 2002)** | Decomposição hierárquica em **ráquis → barbas → bárbulas** modelada por **L-systems paramétricos** com perturbação estocástica; síntese de mesogeometria e espalhamento óptico via **BTF (Bidirectional Texture Function)** otimizada para evitar o custo de instanciar cada bárbula poligonalmente. | Não rasterizar bárbulas explicitamente na malha base; modelar o macro geometricamente e capturar microestrutura de barbas/bárbulas no espaço de shader (anisotropia/BRDF/alpha-cutout). |
| **SideFX — *Houdini Feather Tools and Grooming* (Houdini 20+)** | Representação **condensada (*virtual barbs*)** via `Feather Template From Shape` (atributos `barborient`, `uv_barb` armazenados apenas na ráquis); grooming leve sobre guias interpoladas; expansão explícita para curvas reais apenas no estágio final via `Feather Uncondense` (trocando leveza procedural por edição/simulação explícita de barbas). | Adotar o princípio **condensed-first**: armazenar a maioria das penas como instâncias paramétricas compactas e só "descondensar" para malha ou curvas no LOD próximo/hero. |
| **Cornell Lab of Ornithology — *Feather Structure & Pterylography*** | Anatomia biológica: **calamus** (base oca sem barbas), **ráquis** (eixo sólido), **vexilo pennáceo** (bárbulas distais com *hooklets/barbicels* encaixados nas proximais), **vexilo plumuláceo** (sem ganchos, retenção de ar) e **pterilografia** (*pterylae* = tratos distintos de crescimento; *apteria* = faixas nuas/pouco cobertas entre tratos). | Penas **não** crescem uniformemente sobre um elipsoide. Um galo realista exige tratos (*pterylae*) discretos com direções de fluxo, ordens de cobertura e folgas próprias. |

### 2.2 O Que É Documentado vs. Proposta Nossa (Aethera)

| Dimensão | Técnica Documentada (Indústria/Academia) | Proposta Aethera (Original para Bob) |
| --- | --- | --- |
| **Runtime** | Houdini SOPs, Pixar Presto/Weave/Lama (proprietários offline). | **Zero dependência externa**: structs C++23 / Slang portáveis (`feather_types.h`) compilando direto para Metal (M4 Pro) e D3D12. |
| **Banco de Templates** | Atlas curado por artista em Houdini (`Template From Shape`) ou regras L-system genéricas (Chen et al.). | **8 arquétipos matemáticos unificados** (`feather_templates.json`, 160 B/template em GPU) cobrindo de `down` até `flight` e `tail/sickles` sem L-system recursivo em runtime. |
| **Pterilografia + Anti-Interseção** | Escultura manual de guias + Vellum/simulação pós-groom (offline). | **Solver determinístico de 3 passos** (`shingle_order` + *lift* adaptativo + `clearance_offset` por camada) em tempo de geração/atualização, eliminando escamas e cards flutuantes sem exigir cloth sim offline. |
| **Multi-Representação** | Pixar separa groom surface vs. *Weave* render curves; SideFX separa condensed vs. uncondensed. | **Estratégia híbrida 4-tier por distância/papel** (instâncias condensadas, fitas curvas, malhas geradas, curvas de alta resolução) com thresholds configuráveis em `FeatherLODConfig`. |

---

## 3. Os 8 Templates Paramétricos de Penas

Todos os parâmetros exatos residem em [feather_templates.json](file:///Users/rodrigosouza/orca/workspaces/bob/squirrelfish/research/bio-surface-poc/contracts/feather_templates.json) e espelham o layout binário em [feather_types.h](file:///Users/rodrigosouza/orca/workspaces/bob/squirrelfish/research/bio-surface-poc/contracts/feather_types.h).

### 3.1 Formulação Matemática Unificada

Para o parâmetro normalizado ao longo da ráquis $t \in [0, 1]$ (sendo $t \in [0, c]$ o *calamus* sem barbas):

1. **Curva 3D da ráquis $\mathbf{r}(t)$:**
   Comprimento de arco $L = \text{length\_m}$, arqueamento longitudinal $\kappa_z = \text{longitudinal\_arch\_rad}$, varredura lateral $\kappa_x = \text{lateral\_sweep\_rad}$ e torção $\tau = \text{twist\_rad}$:
   $$\mathbf{r}(t) = \int_0^t L \cdot \mathbf{T}(s)\,ds, \qquad \theta_z(s) = \kappa_z s^{1.2}, \quad \theta_x(s) = \kappa_x s^{1.1}, \quad \phi(s) = \tau s$$
2. **Envelope de largura do vexilo $w_{\text{side}}(t)$** (avaliado independentemente para `vane_left` e `vane_right`):
   Para $u = \text{clamp}\left(\frac{t - c}{1 - c},\, 0,\, 1\right)$:
   $$w(t) = w_{\max} \cdot \left(\sin(\pi u)\right)^{p_w} \cdot \left(1 - \alpha_{\text{tip}} u^{p_{\text{tip}}}\right) \cdot N(t)$$
   onde $N(t) = 1 - d_n \cdot \text{smoothstep}(t_0, t_0+\epsilon, t)\cdot(1 - \text{smoothstep}(t_1-\epsilon, t_1, t))$ modela fendas/emarginações (*notches*).
3. **Ângulo e densidade de barbas:**
   $$\beta(t) = \text{lerp}(\beta_{\text{base}},\, \beta_{\text{tip}},\, u), \qquad n_{\text{barbs}} = \rho_{\text{cm}} \cdot (100 \cdot L \cdot (1 - c))$$
4. **Cupping transversal e transição plumulácea:**
   A elevação lateral em relação à ráquis inclui curvatura transversal (`transversal_cup_rad` + `barb_droop_rad`). Para $u < f_{\text{plum}}$, `barbule_zip` cai em direção a $0$ e o volume fora do plano cresce por `loft_thickness_m` com ondulação `curl_amplitude`.

### 3.2 Tabela Resumo dos 8 Arquétipos (Galo Adulto, `age=1.0`, metros)

| # | Template | $L$ (m) | $c$ (calamus) | $w_L / w_R$ (m) | Arch (rad) | Dens. (barbas/cm) | Notch | Base Plum. | Zip | Cobertura |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | `contour` | 0.048 | 0.18 | 0.0155 / 0.0145 | 0.34 | 34 / 34 | — | 0.36 | 0.90 | 1.85 |
| 1 | `coverts` | 0.052 | 0.19 | 0.0110 / 0.0140 | 0.28 | 38 / 38 | — | 0.24 | 0.94 | 2.10 |
| 2 | `flight` | 0.145 | 0.20 | **0.0072 / 0.0182** | 0.22 | 44 / 42 | **0.28 / 0.12** | 0.10 | 0.99 | 1.65 |
| 3 | `tail` | 0.340 | 0.12 | 0.0150 / 0.0170 | **2.65** (foices 3.18) | 36 / 36 | — | 0.14 | 0.95 | 1.90 |
| 4 | `hackles` | 0.095 | 0.13 | 0.0068 / 0.0068 | 0.58 | 30 / 30 | 0.14 (franja) | 0.26 | 0.68 | 2.35 |
| 5 | `saddle` | 0.135 | 0.12 | 0.0082 / 0.0082 | 1.05 | 28 / 28 | 0.16 (franja) | 0.28 | 0.62 | 2.25 |
| 6 | `semiplumes` | 0.036 | 0.14 | 0.0135 / 0.0135 | 0.48 | 24 / 24 | — | 0.82 | 0.12 | 1.75 |
| 7 | `down` | 0.016 | 0.22 | 0.0120 / 0.0120 | 0.20 | 20 / 20 | — | **1.00** | 0.00 | 1.50 |

*(Subvariantes parametrizadas para `coverts` [lesser/median/greater], `flight` [primary/secondary] e `tail` [rectrix/lesser_sickle/main_sickle] constam em `feather_templates.json`.)*

---

## 4. Comparativo Técnico de Representações Geométricas

| Critério | Templates Instanciados (Condensed Cards) | Fitas Curvas (Curved Ribbons) | Malhas Geradas (Lofted Vane + Rachis) | Curvas de Alta Resolução (Uncondensed Barbs) |
| --- | --- | --- | --- | --- |
| **Fidelidade visual no macro** | Baixa–Média (silhueta plana, sem espessura de ráquis nem curvatura transversal real; risco de *cards jogados*). | **Média–Alta** (captura arco longitudinal, cupping transversal e dobra natural sob luz rasante). | **Alta** (silhueta exata com notches reais, ráquis 3D e sombra própria entre camadas). | **Extrema** (barbas individuais separáveis em close-up, difração e *fluff* real). |
| **Controle de interseção / sobreposição** | Difícil sem bias agressivo; bordas planas interpenetram facilmente em curvas de alta curvatura (pescoço/asa). | **Bom** (acompanha curvatura do trato; responde bem ao `clearance_offset` e ao `lift_angle_rad`). | **Excelente** (permite deslocamento exato de vértices/folgas e encaixe aerodinâmico de rêmiges). | Complexo (exige simulação/repulsão por curva ou travamento à superfície-guia tipo *Weave*). |
| **Custo de deformação (CPU/GPU)** | **Mínimo** (1 matriz/quatérnio por instância; 80 B/instância). | **Baixo** (deformação por spline curta `6x2` ou `8x2` direto no vertex shader). | Médio (skinning + deformação de 40–120 vértices por pena). | **Alto** (dezenas a centenas de curvas por pena; caro para animação em tempo real). |
| **Custo GPU — Metal (Apple M4 Pro)** | Muito baixo (TBDR eficiente, porém **overdraw** de alpha-cutout penaliza em `layers > 2`). | **Ótimo** (poucos triângulos + redução de quad-overdraw quando combinado a silhouette mesh justa). | Bom para penas hero (asas/cauda); caro se aplicado às 5.000+ penas do corpo. | Alto (bandwidth de geometria + shader de cabelo/alfa; viável apenas para hero close-up ou pathtracer offline). |
| **Custo GPU — D3D12** | Muito baixo (hardware instancing + bindless template buffer). | **Ótimo** (`ExecuteIndirect` / mesh shaders leves, bom balanceamento VS/PS). | Bom (culling via meshlet/cluster por trato para rêmiges e foices). | Alto (ray-traced curves ou compute rasterizer exigido para evitar aliasing severo). |

**Recomendação Aethera (Híbrido por Papel + LOD):**
- **`down` e `semiplumes`** → `template_instanced` (camada interna macia, protegida pela malha de contorno).
- **`contour`, `coverts`, `hackles`, `saddle`** → `curved_ribbon` (`6×2` a `8×3` segmentos com cupping transversal).
- **`flight` e `tail` (retrizes + foices)** → `generated_mesh` (alta leitura de silhueta, notches e ráquis 3D reais).
- **Macro close-up / G2+ pathtrace** → `highres_curves` apenas no cone de visão próximo (`highres_curve_max_dist_m`).

---

## 5. Blueprint do Galo PoC (G1 → G2)

### 5.1 Mapa Pterilográfico sobre a Anatomia Atual do Bob

**Baseline reutilizada** (`stdlib/fauna_aaa.pipe` e `stdlib/fauna_plumage_aaa.pipe`, galo adulto `age=1.0`, `sex="rooster"`):
- Referencial: **Z-up**, cabeça/bico em **-Y**, cauda em **+Y**, lateral **±X**, hock em $z_0 = 0.312 \cdot \text{leg\_s}(a, r)$.
- Cascos aproveitáveis diretamente como superfícies de emissão base: `_pl_torso_emit`, `_pl_saddle_emit`, `_pl_thigh_emit`, `_pl_wing_emit` e exclusão facial `_pl_eye_excl` (olhos + face vermelha + bico).

| ID | Trato (*Pteryla*) | Template | Prioridade | Flow Dominante `(x, y, z)` | Lift (rad) | Budget (PoC) | Ajuste Necessário vs. Bob Atual |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | `down_undercoat` | `down` | 0 | Normal + `(0, 0.25, -0.45)` | 0.32 | 1.400 | **Novo**: Bob não possui subcamada de penugem; preenche frestas e evita pele vazando. |
| 1 | `semiplume_transition` | `semiplumes` | 1 | `(0, 0.45, -0.89)` | 0.24 | 900 | **Novo**: suaviza transição entre penugem e contorno (peito, abdômen, coxa). |
| 2 | `pectoral_ventral_contour` | `contour` | 2 | `(0, 0.88, -0.47)` | 0.11 | 1.200 | Substitui `c_cnt` plano; adiciona cupping transversal e *brick stagger*. |
| 3 | `capital_crown_nape` | `contour` | 2 | `(0, 0.42, -0.91)` | 0.08 | 520 | Mantém `_pl_eye_excl`, mas reduz `tilt` fixo de `0.998` para lift controlado. |
| 4 | `femoral_crural_flank` | `contour` | 2 | `(0, 0.30, -0.95)` | 0.14 | 480 | Ancorar mais firme ao `_pl_thigh_emit` para evitar degrau com o tarso escamado. |
| 5 | `alar_remiges_flight` | `flight` | 3 | `(0, 0.92, -0.39)` | 0.07 | 44 (22/asa) | **Ajuste crítico**: trocar `plane()` por `generated_mesh` com assimetria 0.40 e emarginação. |
| 6 | `alar_coverts_tiers` | `coverts` | 4 | `(0, 0.86, -0.50)` | 0.10 | 140 (70/asa) | Formalizar 3 fileiras explícitas (`lesser`, `median`, `greater`) com *shingle order*. |
| 7 | `caudal_rectrices` | `tail` (rectrix) | 3 | `(0, 0.72, 0.69)` | 0.18 | 26 (13/lado) | Base estrutural de leque; hoje misturada com cards de `0.0004` m de espessura. |
| 8 | `cervical_hackles` | `hackles` | 4 | `(0, 0.24, -0.97)` | 0.12 | 780 | **Ajuste**: adicionar folga radial progressiva do pescoço para o ombro (evita penetração no peito). |
| 9 | `dorsal_saddle_drape` | `saddle` | 4 | `(0, 0.34, -0.94)` | 0.11 | 420 | **Ajuste**: acoplar o drape lateral à curva superior da asa dobrada (sem atravessar as coberteiras). |
| 10 | `caudal_sickles_plume` | `tail` (sickles) | 5 | `(0, 0.58, 0.81)` | 0.22 | 28 (14/lado) | Refinar curva sagital das foices com `twist_rad` suave e distância mínima da camada 7. |

### 5.2 Algoritmo Determinístico de *Shingling*, *Lift* e Anti-Interseção

Entrada: malha base de silhueta + lista de `PterylaTract` ordenada por `layer_priority` crescente + semente global.

1. **Amostragem Poisson-Stratified por Trato (folículos):**
   Para cada trato, gerar pontos de folículo $(u, v)$ em grade escalonada (*brick stagger* com `overlap_ratio_u`, `overlap_ratio_v`) e perturbação determinística derivada de `hash(tract_id, u, v, seed)`. Descartar pontos dentro de zonas de exclusão (`_pl_eye_excl`).
2. **Ordenação de Sobreposição (*Shingling*):**
   Projetar cada folículo ao longo da direção de fluxo do trato: $s_i = \langle \mathbf{p}_i, \mathbf{f}_{\text{tract}} \rangle$. Definir a chave monotônica:
   $$\text{shingle\_order}_i = (\text{layer\_priority} \ll 24) \mid \text{quantize\_u24}(s_{\max} - s_i)$$
   Penas **mais proximais/anteriores** recebem índice maior e passam **por cima** das distais/posteriores — idêntico ao telhado biológico real, evitando inversões de profundidade ou aspecto de escamas achatadas.
3. **Controle de Ângulo de Emergência (*Lift*):**
   Calcular a inclinação base a partir da curvatura local da superfície ($\kappa_{\text{local}}$) para que a pena não penetre regiões côncavas (encontro pescoço-peito) nem flutue em regiões convexas (ombro/quilla):
   $$\alpha_{\text{lift}, i} = \text{clamp}\left(\alpha_{\text{base}} + k_{\kappa}\max(0, -\kappa_{\text{local}}) + \Delta_{\text{layer}} \cdot l_i + \epsilon_{\text{jitter}},\; 0.04,\; 0.45\right)$$
4. **Prevenção de Interseção (2 passes):**
   - **Passe Pele→Pena:** avaliar altura da ráquis em $t \in \{0.25, 0.5, 0.75, 1.0\}$ contra o campo de distância assinada (SDF) aproximado da malha base. Se $d(\mathbf{r}(t)) < \text{min\_clearance\_m}$, incrementar $\alpha_{\text{lift}, i}$ até no máximo $+0.12\text{ rad}$ e, se persistir, somar `clearance_offset` ao longo da normal da pele.
   - **Passe Camada→Camada:** para cada instância na camada $L$, deslocar `clearance_offset` por:
     $$h_{\text{off}}(i) = \max\left(h_{\text{off}}(i),\; h_{\text{under}}(i) + \text{min\_clearance\_m} + 0.35 \cdot t_{\text{plum}} \cdot (1 - \text{zip})\right)$$
     onde $h_{\text{under}}(i)$ é a altura máxima estimada da camada $L-1$ na vizinhança da raiz.

**Por que isso elimina os dois defeitos crônicos:**
- **Fim do aspecto "escamas reptilianas":** presença real de `down`/`semiplumes` sob o contorno, *cupping* transversal, borda de bárbulas parcialmente aberta em `hackles`/`saddle` e *shingling* orientado ao fluxo (não isotrópico).
- **Fim do aspecto "cards jogados":** toda pena nasce de um folículo validado sobre o trato, tem `lift` adaptado à curvatura e `clearance_offset` determinístico garantindo contato visual da raiz e sobreposição limpa entre camadas.

---

## 6. Critérios de Saída (Gate G1 → G2)

1. `feather_types.h` compila sem warnings em C++23 (`clang++ -std=c++23`) e Slang, preservando os `static_assert` de tamanho/alinhamento.
2. `feather_templates.json` valida os 8 templates e 11 tratos sem campos nulos ou divergência de IDs frente ao header.
3. No G2 (PoC executável), renderizar o galo adulto em 4 ângulos (lateral, 3/4 frontal, dorsal, close-up asa/pescoço) validando: **zero** penetração de hackles no peito, **zero** rêmiges atravessando coberteiras, e **zero** pele nua visível em zonas cobertas por `pterylae`.
4. Manter custo dentro do orçamento interativo no **Metal M4 Pro** priorizando `curved_ribbon` para tratos densos e `generated_mesh` apenas em `flight` + `tail`.
