# Aethera — Sistema Biológico de Superfície | Worker C: Hair, Fur & Down (Gate G0/G4 Design)

- **Escopo:** Pesquisa técnica fundamentada, matriz de decisão arquitetural, receitas paramétricas (`chick`, `fox`, `horse`) e compatibilidade `Aethera Bioform`.
- **Green Zone:** `research/bio-surface-poc/docs/worker_c_fur_down.md` e `research/bio-surface-poc/contracts/fur_down_spec.json`.
- **Restrições:** Zero alterações em `src/`, `tools/` ou `stdlib/`. Sem dependências de runtime de Houdini, Unreal Engine ou Blender. Conformidade **MIT / Apache-2.0 / CC0-1.0** (zero SMPL/SMPL-X).
- **Legenda de Proveniência:**
  - **`[DOCUMENTADO]`** — Fato, equação, ferramenta ou limitação publicada na literatura/documentação técnica citada.
  - **`[BOB-EXISTENTE]`** — Código já presente neste repositório (inspecionado diretamente em `tools/gpu/fur.h`).
  - **`[PROPOSTA AETHERA]`** — Decisão arquitetural, heurística ou receita paramétrica nossa para validação nos Gates G0/G4.

---

## 1. Pesquisa Obrigatória & Estado da Arte

### 1.1 Disney — Chiang et al. (2016) & *Zootopia* Fur Grooming `[DOCUMENTADO]`

- **Referência principal:** Chiang, Bitterli, Tappan, Burley (2016), *"A Practical and Controllable Hair and Fur Model for Production Path Tracing"*, Disney Animation Studios.
- **Problema resolvido:** Em path tracing, o coeficiente físico de absorção $\sigma_a$ sofre escurecimento/saturação não linear sob espalhamento múltiplo entre milhões de fibras, inviabilizando controle artístico direto.
- **Contribuições-chave documentadas:**
  - **Decomposição do BSDF por lóbulo $p$:** $S(\omega_i, \omega_o) = \sum_p M_p(\theta_i, \theta_o) N_p(\phi_i, \phi_o) A_p(h, \theta_i, \sigma_a)$, cobrindo reflexão na cutícula ($R$, $p=0$), transmissão direta ($TT$, $p=1$), reflexão interna ($TRT$, $p=2$) e espalhamento de ordem superior ($p \ge 3$).
  - **Albedo de espalhamento múltiplo ($\alpha$):** Artista especifica a cor percebida $\alpha$; uma inversão polinomial mapeia $(\alpha, \beta_n) \rightarrow \sigma_a$, preservando conservação de energia:
    $$\sigma_a = \left(\frac{\ln \alpha}{5.969 - 0.215\beta + 2.532\beta^2 - 10.73\beta^3 + 5.574\beta^4 + 0.245\beta^5}\right)^2$$
  - **Distribuição azimutal logística aparada (*trimmed logistic*):** Substitui a Gaussiana envolta de d'Eon (2011) por $\text{Logistic}(x, s) = \frac{e^{-x/s}}{s(1+e^{-x/s})^2}$ normalizada pelo CDF no intervalo angular, permitindo amostragem analítica exata e controle perceptual de **rugosidade azimutal $\beta_n \in [0,1]$** (de especular direcional a difuso/medular).
  - **Rugosidade longitudinal ($\beta_m$) e inclinação de cutícula (*scale tilt*):** Desacoplam abertura vertical do brilho e deslocamento do destaque $R$ ao longo do fio.
- **Pipeline *Zootopia* (2016):**
  - Reativação e modernização da ferramenta interna **iGroom** (integrada ao instancer **XGen**) com controles de penteado por pincel, redemoinhos (*cowlicks*), *clumping* e rugosidade.
  - Camadas biológicas explícitas de **underfur** (denso, macio, volume/calor) e **guard hairs** (mais longos, grossos, definem silhueta e brilho), renderizados no path tracer **Hyperion**.
  - Ordens de grandeza documentadas: **~2,5 milhões de fios** em Judy Hopps e Nick Wilde; até **9 milhões** em girafas.

### 1.2 Unreal Engine — Groom Rendering, Simulation & Geometry LODs `[DOCUMENTADO]`

- **Arquitetura de pipeline (documentação Epic Games):**
  1. **Simulation:** Movimenta apenas **guias de controle** via solver embarcado ou Niagara.
  2. **Interpolation & Binding:** Um `Groom Binding Asset` vincula raízes ao skeletal mesh e transfere movimento das guias para fios densos.
  3. **Voxelization / Shadows:** Densidade voxelizada para sombras suaves e transmitância; **Deep Shadow Maps** opcionais para close-ups de alta fidelidade.
  4. **Primary Visibility & Lighting:** Rasterização de curvas com shading especializado de fibras.
- **LODs mistos (até 8 níveis por grupo, `Auto` ou `Manual`):**
  - **LOD 0:** *Strands* (curvas reais para close-ups).
  - **LOD 1–2:** *Cards* (tiras poligonais texturizadas geradas via *Hair Card Generator*, usando guias `Generated` ou `Guide-Based` com bake de `GroupID` e cor por ponto).
  - **LOD 3+:** *Solid Meshes* para fundo/distância.

### 1.3 Lengyel et al. (2001) — *Real-Time Fur over Arbitrary Surfaces* (Shells & Fins) `[DOCUMENTADO]`

- **Referência:** Lengyel, Praun, Finkelstein, Hoppe (2001).
- **Técnica:** Extrusão de **concentric shells** (camadas semitransparentes ao longo da normal com textura de volume pré-computada) combinada com **fins** (planos ortogonais à superfície em arestas de silhueta/direção de crescimento).
- **Parametrização:** Propôs *lapped textures* para aplicar patches sobre topologia arbitrária. Shading original baseado em Kajiya-Kay.
- **Limitações inerentes documentadas:**
  - **Silhueta em escada:** Sem *fins*, camadas discretas viram blocos concêntricos em perfil; junções *shell–fin* geram artefatos visíveis.
  - **Alto custo de memória** para texturas de volume 3D de alta resolução.
  - **Ordenação de transparência / sorting:** Interseção complexa impossibilita ordenação back-to-front globalmente correta, causando popping/bordas duras de alpha-test.
  - **Iluminação rígida:** Aproximação pobre de autossombra profunda e espalhamento múltiplo.
  - **Dinâmica limitada:** Volume estático pré-computado dificulta resposta física real a vento, inércia e colisão.

### 1.4 Far Cry 4 — NVIDIA HairWorks (Referência Histórica Real-Time) `[DOCUMENTADO]`

- **Contexto:** PC (2014), showcase inicial de pelo animal dinâmico em mundo aberto (tigres-de-bengala, ursos, leopardos, iaques, rinocerontes).
- **Arquitetura:**
  - **Tesselação DX11** em tempo real a partir de malha grossa + *guide hairs* autorados, afinando ponta a ponta (**~190.000 fios dinâmicos** em predadores grandes como tigres).
  - **Física GPU:** Raízes skinnadas ao esqueleto + simulação de inércia, vento, *rotor wash* e colisão.
  - **Shading:** Modelo tipo Marschner (R/TT/glints) combinado com autossombra, **HBAO+** e **PCSS**.
- **Lições/trade-offs históricos:**
  - Custo altíssimo de GPU/tessellation e VRAM quando múltiplos animais coexistem na tela.
  - Artefatos conhecidos de **aliasing/shimmering espacial** em pontas subpixel em movimento e *over-clumping*.

### 1.5 Baseline Já Existente no Bob `[BOB-EXISTENTE]`

A inspeção de [`tools/gpu/fur.h`](../../../tools/gpu/fur.h) confirma que o backend GPU/Metal do Bob **já possui** um protótipo ray-traced de fibras:
- Segmentos tratados como **ribbons voltados ao raio** (`strand_touch`) em uma BVH separada (`sc.geometry.strands`).
- Direção tangente empacotada em **octahedral 12-bit/eixo** (`strand_way`) e cor escura em **10-bit/canal** (`strand_dark`, `strand_bright`).
- BSDF `Fibre` usando **sino logístico** (`strand_bell(x, w) = e / (w * (1+e)^2)`) para os 3 lóbulos (`R`, `TT`, `TRT`) + 4º termo difuso cilíndrico (`p = 3`).
- **Lacunas atuais em `fur.h` para Aethera:** largura azimutal fixa (`0.12f`), `ior` fixo (`1.55f`), `cuticle_tilt` fixo (`0.105f * k - 0.07f`), sem mapeamento $\alpha \rightarrow \sigma_a$, sem dupla população (`underfur` vs `guard_hair`), sem parâmetro de medula/penugem e sem pipeline de rasterização/LOD/filtragem subpixel temporal.

---

## 2. Comparativo Técnico & Matriz de Decisão `[PROPOSTA AETHERA]`

| Técnica | Papel no Aethera | Custo GPU / Memória | Silhueta | Dinâmica | Principal Limitação | Veredito |
| --- | --- | --- | --- | --- | --- | --- |
| **Strand-based (curvas 3D / tube strips / ray-ribbons)** | LOD 0 (close-up), crina/cauda hero, bigodes | Alto (fillrate + overdraw) | Excelente | Total (via guias) | Aliasing subpixel severo sem filtragem | **Usar em LOD 0 + hero appendages** |
| **GPU-generated Ribbons & Cards** | LOD 1–2 (média distância), tufos de crina/cauda | Médio (baixo em cards) | Boa–Média | Via guias ou *generated guides* | Planos visíveis em ângulos rasos | **Usar em LOD 1–2 e cabelos/caudas** |
| **Guide Interpolation (clump, frizz, kink, curl)** | Camada de dados unificada para todos os LODs | Baixo (compute / vertex) | N/A (gera geometria) | Alta (simula só guias) | Exige boa densidade de guias em zonas de dobra | **Obrigatório (núcleo canônico)** |
| **Dual-Population (`underfur` + `guard_hair`)** | Realismo biológico de mamíferos/aves jovens | +30–60% vs camada única | Excelente (volume + halo) | Independente (stiffness distinta) | Exige orçamento separado por zona | **Obrigatório em `fox` e `chick` (variação `down`)** |
| **Shells & Fins** | Fallback de pelagem muito curta (LOD 2/3) ou macro-volume auxiliar | Baixo–Médio (textura + overdraw) | Fraca sem fins | Baixa (rígida) | Sorting, memória de volume, escada em perfil | **Restrito a pelagem ultra-curta distante (`horse` body / LOD 2)** |
| **Base Mesh + Anisotropic Normal/Sheen** | LOD 3+ (horizonte/fundo) | Mínimo | Da malha base | Nenhuma (além do skinning) | Sem volume em close-up | **Obrigatório para escalabilidade** |

### 2.1 Cobertura Procedural & Filtragem Subpixel (Anti-Shimmering) `[PROPOSTA AETHERA]`

Inspirado nas falhas históricas de HairWorks e nos requisitos de TAA/rasterização moderna:
1. **Clamping de largura mínima em espaço de tela:** $w_{\text{eff}} = \max(w_{\text{phys}}, k_{\min} \cdot d_{\text{pixel}})$, garantindo que nenhuma fibra desapareça entre pixels.
2. **Escala de cobertura conservadora de energia:** $\text{coverage} = \text{saturate}(w_{\text{phys}} / w_{\text{eff}}) \cdot \text{taper}(t)$, evitando que fios engrossados escureçam ou virem blocos sólidos.
3. **Alpha-to-Coverage / Stochastic Dither Estável por ID de Fio:** Ruído azul ou hash determinístico ancorado em `(strand_id, segment_id)` (nunca no pixel puro) para estabilizar TAA/reprojeção temporal.
4. **Alargamento de rugosidade (*Mip-Aware Specular AA*):** Quando o footprint do pixel supera o raio da fibra, ampliar $\beta_m$ e $\beta_n$ progressivamente (alinhado ao princípio de Specular AA já adotado no repositório) para suprimir *fireflies* e cintilação em movimento.
5. **Dual-Path Shading (Chiang 2016):**
   - **Path-tracer / Bob Offline (`tools/gpu/fur.h` evolutivo):** BSDF completo $R + TT + TRT + \text{MS}$, com $\beta_n$ por população e inversão $\alpha \rightarrow \sigma_a$.
   - **Real-Time Aethera (Slang -> MSL/SPIR-V/DXIL):** Aproximação analítica de Chiang 2016 sem loops caros: $R$ logístico + $TT$ (transmissão/backlight para *rim halo*) + $TRT$ reduzido + termo difuso cilíndrico ponderado por `medulla_ratio` + AO de raiz (*root-to-tip cavity darkening*).

### 2.2 Pipeline Unificado Proposto

```mermaid
flowchart LR
    A["Malha Base + UV/Flow Field (whorls)"] --> B["Guias Autoradas/Procedurais (baixo custo)"]
    B --> C["Simulacao / Skinning nas Guias"]
    C --> D["Interpolacao GPU (clump, frizz, kink, curl)"]
    D --> E1["LOD 0: Strands / Camera Ribbons (underfur + guard)"]
    D --> E2["LOD 1: GPU Ribbons / Cards"]
    D --> E3["LOD 2: Shells & Fins (apenas pelagem curta)"]
    A --> E4["LOD 3: Base Mesh + Anisotropic Normal/Sheen"]
    E1 --> F["Subpixel Width Clamp + Coverage + Specular AA"]
    E2 --> F
    E3 --> F
```

---

## 3. Receitas Paramétricas dos 3 Fixtures `[PROPOSTA AETHERA]`

Valores completos e estruturados em JSON residem em [`contracts/fur_down_spec.json`](../contracts/fur_down_spec.json). Abaixo, a síntese de design biológico e metas de orçamento (metas de *design* Gate G0, **não medidas em runtime**).

### 3.1 Pintinho (`chick`) — Penugem Ultramacia (*Down*)
- **Biologia visual:** Sem *guard hairs* rígidos dominantes; halo de penugem difuso de alta transmissão ($TT$) com `medulla_ratio` alto e $\beta_n \approx 0.72\text{–}0.82$.
- **Zonas:**
  - `body_down`: comprimento `8–14 mm`, raio `22 µm`, *curl* suave, *clumping* baixo em tufos fofos, alta abertura difusa/translucidez.
  - `crown_down`: `6–11 mm`, ligeiramente mais ereto (ângulo de saída maior em relação à normal).
  - `face_eye_beak_transition`: rampa suave (`length: 0.5–4 mm`) zerando densidade em anel periocular e base do bico (*zero clipping* sobre córnea/queratina).
  - `wing_buds`: penugem mais densa e ligeiramente direcional (`10–16 mm`) preparando transição futura para penas juvenis.
- **População:** 1 camada primária `down` (densa, frizz médio-alto) + micro-camada esparsa `halo_filaments` (`~10%` densidade, mais longa e fina) para leitura de silhueta em contraluz.

### 3.2 Raposa (`fox`) — Dupla População Completa + Cauda Espessa
- **Biologia visual:** Contraste forte entre **underfur** lanoso/isolante (`kink` e `frizz` altos, $\beta_n \approx 0.65$) e **guard hairs** brilhantes (`cuticle_tilt` visível, $\beta_m \approx 0.28$, `clumping` moderado), além de cauda volumosa com ponta branca.
- **Zonas:**
  - `body_coat`: underfur `18–26 mm` + guard `32–48 mm`, fluxo dorsal→ventral/caudal.
  - `fluffy_tail`: underfur `35–55 mm` + guard `65–110 mm` em alta densidade, *stiffness* média-baixa para física secundária, ponta clara de transição abrupta porém orgânica.
  - `ears_outer_inner`: pelagem externa muito curta (`4–8 mm`, ponta escura); pelos internos longos e esparsos (`18–30 mm`, *halo* contra luz).
  - `muzzle_paws`: transição curta (`2–6 mm`), sem oclusão das almofadas ou narinas/olhos.

### 3.3 Cavalo (`horse`) — Pelagem Curta Direcional (Whorls) + Crina/Cauda em Strands/Ribbons
- **Biologia visual:** Tronco coberto por **pelagem curta extremamente alinhada** guiada por um campo vetorial de fluxo muscular com **redemoinhos (*whorls*)** (ex.: testa, encontro do pescoço/peito, flanco), gerando brilho anisotrópico contínuo que acompanha a musculatura. Crina e cauda são apêndices independentes de fios longos.
- **Zonas:**
  - `body_short_coat`: camada única dominante `guard_short` (`6–14 mm`, raio `35 µm`, `curl: 0`, baixo `frizz`), `beta_m: 0.26`, `beta_n: 0.32` (brilho acetinado). **Ideal para transição agressiva Strands → Shells/Fins → Base Anisotropic Normal.**
  - `mane`: strands/ribbons longos (`220–450 mm`), agrupados em mechas (*clumping* alto `0.75`), simulação física por guias com inércia/gravidade.
  - `tail`: strands/ribbons muito longos (`550–900 mm`), densidade alta na raiz com *taper* fino, *clumping* progressivo, resistência a vento/colisão com patas traseiras.
  - `muzzle_lower_legs`: transição para pelos curtíssimos (`2–5 mm`) + tufos esparsos nos boletos (*fetlocks*).

---

## 4. Compatibilidade `Aethera Bioform` (Humanoides Futuros) `[PROPOSTA AETHERA]`

O **mesmo** contrato de guias, interpolação, filtragem subpixel e BSDF Chiang aproximado suporta os quatro subsistemas humanoides sem novo motor de geometria (**100% livre de SMPL/SMPL-X**):

| Subsistema Bioform | Mapeamento no Pipeline Worker C | Ajustes Chave |
| --- | --- | --- |
| **Cabelo do couro cabeludo (`scalp_hair`)** | Equivale ao `mane` do cavalo: guias + interpolação (clump/curl/frizz) → LOD 0 strands, LOD 1 ribbons/cards | `alpha -> sigma_a` por melanina/feomelanina; `ior = 1.55`; colisão com crânio/ombros |
| **Sobrancelhas (`eyebrows`)** | Equivale a `body_short_coat` com campo de fluxo (*whorl* medial→lateral) | Comprimento `4–12 mm`, ângulo raso (`10–20°`), ancoragem direta na malha facial |
| **Cílios (`eyelashes`)** | Mini-ribbons/strands curvados (`curl` determinístico em raiz→ponta) | `6–11 mm`, `clumping` em grupos de 3–5 fios, zero *shells/fins* |
| **Pelos corporais (`body_hair`)** | Equivale a `body_short_coat` esparso (sem underfur) | Densidade baixa modulada por mapa regional; LOD rápido para normal anisotrópico/sheen |

**Gaps que NÃO são resolvidos pelo Worker C (próximos gates):**
- Geração/binding automático de malha de colisão e solver XPBD/Verlet compartilhado (integração futura com física do engine).
- Transpiler/shader Slang em `tools/` (fora da Green Zone de pesquisa; apenas especificado aqui).
- Validação visual automatizada contra referências fotográficas/pathtracer (Gate G4 com métricas de *flicker* temporal e *frame time*).

---

## 5. Riscos & Próximos Passos (Gates G0 → G4)

1. **Risco de aliasing temporal (prioridade #1):** Estruturar *stress test* com câmera em órbita lenta no Gate G4 para calibrar `min_pixel_width` e `specular_aa_strength`.
2. **Risco de custo de overdraw em `fox.fluffy_tail`:** Avaliar orçamento de *tile/pixel overdraw* e transição precoce de `underfur` para ribbons/volume no LOD 1.
3. **Evolução incremental no Bob:** Reaproveitar `tools/gpu/fur.h` como *ground truth* path-traced para validar a aproximação Slang em tempo real após aprovação do Gate G0.
